from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch import Tensor, nn
from torch.nn import functional as F


class ScoredModel(Protocol):
    def fit(self, features: np.ndarray, labels: np.ndarray) -> object: ...

    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...


class DenseSurvivalHead(nn.Module):
    def __init__(self, input_width: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_width),
            nn.Linear(input_width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features).squeeze(-1)


class PathwayNetwork(nn.Module):
    def __init__(self, input_width: int, masks: tuple[Tensor, ...], dropout: float) -> None:
        super().__init__()
        widths = [input_width, *(mask.shape[1] for mask in masks)]
        self.weights = nn.ParameterList(
            nn.Parameter(torch.empty(widths[index + 1], widths[index]))
            for index in range(len(masks))
        )
        self.biases = nn.ParameterList(
            nn.Parameter(torch.zeros(widths[index + 1])) for index in range(len(masks))
        )
        for index, mask in enumerate(masks):
            self.register_buffer(f"mask_{index}", mask.t().contiguous())
            nn.init.xavier_uniform_(self.weights[index])
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(widths[-1], 1)

    def forward(self, features: Tensor) -> Tensor:
        state = features
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            mask = getattr(self, f"mask_{index}")
            state = self.dropout(F.tanh(F.linear(state, weight * mask, bias)))
        return self.output(state).squeeze(-1)


class ConceptBottleneck(nn.Module):
    def __init__(self, input_width: int, concepts: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_width),
            nn.Linear(input_width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, concepts),
        )
        self.predictor = nn.Linear(concepts, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        concepts = self.encoder(features)
        return self.predictor(concepts).squeeze(-1), concepts


class CollaborativeExperts(nn.Module):
    def __init__(self, widths: tuple[int, ...], hidden: int, dropout: float) -> None:
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
            )
            for width in widths
        )
        self.router = nn.Sequential(
            nn.Linear(hidden * len(widths), hidden),
            nn.GELU(),
            nn.Linear(hidden, len(widths)),
        )
        self.predictor = nn.Linear(hidden, 1)

    def forward(self, modalities: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        experts = torch.stack(
            [expert(value) for expert, value in zip(self.experts, modalities, strict=True)],
            dim=1,
        )
        routing = self.router(experts.flatten(1)).softmax(dim=1)
        state = torch.sum(experts * routing.unsqueeze(-1), dim=1)
        return self.predictor(state).squeeze(-1), routing


class BilinearFusion(nn.Module):
    def __init__(self, left: int, right: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.left = nn.Linear(left, hidden)
        self.right = nn.Linear(right, hidden)
        self.gate = nn.Sequential(
            nn.Linear(left + right, hidden),
            nn.Sigmoid(),
        )
        self.output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, left: Tensor, right: Tensor) -> Tensor:
        interaction = self.left(left) * self.right(right)
        gate = self.gate(torch.cat((left, right), dim=1))
        return self.output(interaction * gate).squeeze(-1)


class MaskedAutoencoderBaseline(nn.Module):
    def __init__(self, input_width: int, hidden: int, latent: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_width),
        )
        self.predictor = nn.Linear(latent, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        latent = self.encoder(features)
        reconstruction = self.decoder(latent)
        risk = self.predictor(latent).squeeze(-1)
        return risk, reconstruction, latent


@dataclass(frozen=True)
class ClassicalSpec:
    name: str
    seed: int
    regularization: float = 1.0
    estimators: int = 500
    depth: int = 6


def classical_model(spec: ClassicalSpec) -> ScoredModel:
    if spec.name == "logistic":
        return LogisticRegression(
            C=spec.regularization,
            max_iter=10000,
            random_state=spec.seed,
        )
    if spec.name == "random_forest":
        return RandomForestClassifier(
            n_estimators=spec.estimators,
            max_depth=spec.depth,
            random_state=spec.seed,
            n_jobs=-1,
            class_weight="balanced",
        )
    if spec.name == "xgboost":
        return GradientBoostingClassifier(
            n_estimators=spec.estimators,
            learning_rate=0.03,
            max_depth=spec.depth,
            random_state=spec.seed,
        )
    raise ValueError(f"Unknown classical baseline: {spec.name}")


def lasso_signature(features: Tensor, coefficients: Tensor, intercept: float) -> Tensor:
    if features.shape[1] != coefficients.numel():
        raise ValueError("Signature coefficient count does not match feature count")
    return features @ coefficients + intercept


def tnm_score(stage: Tensor) -> Tensor:
    mapping = torch.tensor([0.0, 0.0, 0.35, 0.7, 1.0], device=stage.device)
    return mapping[stage.long().clamp(0, 4)]


def biomarker_panel(egfr: Tensor, kras: Tensor, pdl1: Tensor) -> Tensor:
    return 0.31 * egfr.float() + 0.37 * kras.float() + 0.32 * pdl1.float()
