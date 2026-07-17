from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch import Tensor


def concordance_index(risk: Tensor, duration: Tensor, event: Tensor) -> float:
    risk_values = risk.detach().cpu().numpy()
    duration_values = duration.detach().cpu().numpy()
    event_values = event.detach().cpu().numpy()
    concordant = 0.0
    comparable = 0.0
    for left, right in combinations(range(len(risk_values)), 2):
        if duration_values[left] == duration_values[right]:
            continue
        early, late = (
            (left, right) if duration_values[left] < duration_values[right] else (right, left)
        )
        if event_values[early] == 0:
            continue
        comparable += 1.0
        if risk_values[early] > risk_values[late]:
            concordant += 1.0
        elif risk_values[early] == risk_values[late]:
            concordant += 0.5
    return float(concordant / comparable) if comparable else float("nan")


def binary_auc(scores: Tensor, labels: Tensor) -> float:
    return float(
        roc_auc_score(
            labels.detach().cpu().numpy(),
            scores.detach().cpu().numpy(),
        )
    )


def pathway_recall(indices: Tensor, expected: Tensor) -> float:
    predicted = set(indices.detach().cpu().flatten().tolist())
    target = set(expected.detach().cpu().flatten().tolist())
    if not target:
        raise ValueError("Expected pathway set cannot be empty")
    return len(predicted.intersection(target)) / len(target)


def false_discovery_rate(indices: Tensor, expected: Tensor) -> float:
    predicted = set(indices.detach().cpu().flatten().tolist())
    target = set(expected.detach().cpu().flatten().tolist())
    if not predicted:
        return 0.0
    return len(predicted.difference(target)) / len(predicted)


def cross_seed_spearman(rankings: list[Tensor]) -> float:
    if len(rankings) < 2:
        raise ValueError("At least two seed rankings are required")
    correlations: list[float] = []
    arrays = [ranking.detach().cpu().flatten().numpy() for ranking in rankings]
    for left, right in combinations(arrays, 2):
        coefficient = spearmanr(left, right).statistic
        correlations.append(float(coefficient))
    return float(np.mean(correlations))


def interaction_ratio(full: float, splicing: float, metabolic: float, null: float) -> float:
    denominator = (splicing - null) + (metabolic - null)
    if denominator == 0.0:
        raise ValueError("Interaction-ratio denominator is zero")
    return (full - null) / denominator


def bootstrap_interval(
    values: Tensor,
    statistic: str,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    if values.ndim != 1 or values.numel() < 2:
        raise ValueError("Bootstrap input requires at least two observations")
    generator = torch.Generator().manual_seed(seed)
    estimates = torch.empty(iterations, dtype=torch.float64)
    for iteration in range(iterations):
        sample = values[torch.randint(values.numel(), (values.numel(),), generator=generator)]
        if statistic == "mean":
            estimates[iteration] = sample.double().mean()
        elif statistic == "median":
            estimates[iteration] = sample.double().median()
        else:
            raise ValueError(f"Unsupported bootstrap statistic: {statistic}")
    alpha = (1.0 - confidence) / 2.0
    return (
        float(torch.quantile(estimates, alpha)),
        float(torch.quantile(estimates, 1.0 - alpha)),
    )


def cross_cohort_kappa(left: Tensor, right: Tensor) -> float:
    return float(
        cohen_kappa_score(
            left.detach().cpu().numpy(),
            right.detach().cpu().numpy(),
        )
    )


@dataclass(frozen=True)
class SurvivalReport:
    c_index: float
    auc: float
    recall: float
    false_discovery_rate: float


@dataclass(frozen=True)
class SeedSummary:
    mean: float
    standard_deviation: float
    lower: float
    upper: float


def summarize_seeds(values: list[float]) -> SeedSummary:
    tensor = torch.tensor(values, dtype=torch.float64)
    lower, upper = bootstrap_interval(tensor, "mean", iterations=1000)
    return SeedSummary(
        mean=float(tensor.mean()),
        standard_deviation=float(tensor.std(unbiased=True)),
        lower=lower,
        upper=upper,
    )
