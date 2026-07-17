from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from explainome_networks.baselines import ClassicalSpec, classical_model, lasso_signature
from explainome_networks.measures import binary_auc, concordance_index
from explainome_networks.records import FeatureBundle
from explainome_networks.statistics import correct_family, paired_seed_test


@dataclass(frozen=True)
class BaselineResult:
    name: str
    seed: int
    c_index: float
    auroc: float
    predictions: Tensor


def concatenate_modalities(bundle: FeatureBundle, names: tuple[str, ...]) -> Tensor:
    values = [getattr(bundle, name) for name in names]
    if not values:
        raise ValueError("At least one modality is required")
    return torch.cat(values, dim=1)


def survival_labels(duration: Tensor, event: Tensor, horizon: float = 1826.0) -> Tensor:
    return ((duration <= horizon) & (event > 0.5)).long()


def fit_classical_baseline(
    name: str,
    train: FeatureBundle,
    test: FeatureBundle,
    seed: int,
    modalities: tuple[str, ...] = ("expression", "splicing"),
) -> BaselineResult:
    train_features = concatenate_modalities(train, modalities).numpy()
    test_features = concatenate_modalities(test, modalities).numpy()
    train_labels = survival_labels(train.duration, train.event).numpy()
    test_labels = survival_labels(test.duration, test.event)
    model = classical_model(ClassicalSpec(name=name, seed=seed))
    model.fit(train_features, train_labels)
    probability = torch.from_numpy(model.predict_proba(test_features)[:, 1]).float()
    return BaselineResult(
        name=name,
        seed=seed,
        c_index=concordance_index(probability, test.duration, test.event),
        auroc=binary_auc(probability, test_labels),
        predictions=probability,
    )


def fit_lasso_baseline(
    coefficients: Tensor,
    intercept: float,
    train: FeatureBundle,
    test: FeatureBundle,
) -> BaselineResult:
    train_values = concatenate_modalities(train, ("expression", "splicing"))
    test_values = concatenate_modalities(test, ("expression", "splicing"))
    if train_values.shape[1] != coefficients.numel():
        raise ValueError("LASSO signature width differs from the feature bank")
    scores = lasso_signature(test_values, coefficients, intercept)
    return BaselineResult(
        name="astute",
        seed=0,
        c_index=concordance_index(scores, test.duration, test.event),
        auroc=binary_auc(scores, survival_labels(test.duration, test.event)),
        predictions=scores,
    )


def compare_baselines(results: list[BaselineResult], alpha: float = 0.01) -> dict[str, object]:
    if not results:
        raise ValueError("No baseline results were supplied")
    grouped: dict[str, list[BaselineResult]] = {}
    for result in results:
        grouped.setdefault(result.name, []).append(result)
    summaries: dict[str, dict[str, float]] = {}
    for name, values in grouped.items():
        c_indices = torch.tensor([value.c_index for value in values], dtype=torch.float64)
        aurocs = torch.tensor([value.auroc for value in values], dtype=torch.float64)
        summaries[name] = {
            "c_index_mean": float(c_indices.mean()),
            "c_index_std": float(c_indices.std(unbiased=True)) if len(values) > 1 else 0.0,
            "auroc_mean": float(aurocs.mean()),
            "auroc_std": float(aurocs.std(unbiased=True)) if len(values) > 1 else 0.0,
        }
    names = sorted(grouped)
    reference = grouped[names[-1]]
    p_values: list[float] = []
    comparisons: list[dict[str, object]] = []
    for name in names[:-1]:
        candidate = grouped[name]
        count = min(len(candidate), len(reference))
        p_value = paired_seed_test(
            [item.c_index for item in candidate[:count]],
            [item.c_index for item in reference[:count]],
        )
        p_values.append(p_value)
        comparisons.append({"method": name, "p_value": p_value})
    corrected = correct_family(p_values, alpha) if p_values else []
    for item, correction in zip(comparisons, corrected, strict=True):
        item["adjusted_p"] = correction.adjusted_p
        item["significant"] = float(correction.significant)
    return {"summaries": summaries, "comparisons": comparisons}


def feature_matrix(bundle: FeatureBundle, modality: str) -> np.ndarray:
    values = getattr(bundle, modality)
    if values.ndim != 2:
        raise ValueError("Feature tensors must be matrices")
    return values.detach().cpu().numpy()
