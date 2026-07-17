from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import chi2, norm, ttest_rel
from torch import Tensor


def holm_bonferroni(p_values: list[float], alpha: float = 0.01) -> tuple[list[float], list[bool]]:
    count = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(count, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist(), (adjusted <= alpha).tolist()


def paired_seed_test(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Paired seed test requires aligned replicates")
    return float(ttest_rel(left, right).pvalue)


def delong_auc_variance(labels: np.ndarray, predictions: np.ndarray) -> tuple[float, float]:
    positive = predictions[labels == 1]
    negative = predictions[labels == 0]
    if positive.size == 0 or negative.size == 0:
        raise ValueError("DeLong variance requires both classes")
    comparisons = np.where(
        positive[:, None] > negative[None, :],
        1.0,
        np.where(positive[:, None] == negative[None, :], 0.5, 0.0),
    )
    auc = float(comparisons.mean())
    positive_component = comparisons.mean(axis=1)
    negative_component = comparisons.mean(axis=0)
    variance = positive_component.var(ddof=1) / positive.size
    variance += negative_component.var(ddof=1) / negative.size
    return auc, float(variance)


def compare_aucs(
    labels: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[float, float]:
    first_auc, first_variance = delong_auc_variance(labels, first)
    second_auc, second_variance = delong_auc_variance(labels, second)
    difference = first_auc - second_auc
    standard_error = np.sqrt(max(first_variance + second_variance, 1e-12))
    p_value = 2.0 * norm.sf(abs(difference / standard_error))
    return float(difference), float(p_value)


def mcnemar(first: Tensor, second: Tensor, labels: Tensor) -> tuple[float, float]:
    first_correct = first == labels
    second_correct = second == labels
    discordant_first = int((first_correct & ~second_correct).sum())
    discordant_second = int((~first_correct & second_correct).sum())
    total = discordant_first + discordant_second
    if total == 0:
        return 0.0, 1.0
    statistic = (abs(discordant_first - discordant_second) - 1.0) ** 2 / total
    return statistic, float(chi2.sf(statistic, 1))


def permutation_test(
    first: Tensor,
    second: Tensor,
    iterations: int = 10000,
    seed: int = 0,
) -> float:
    if first.shape != second.shape:
        raise ValueError("Permutation test samples must align")
    observed = torch.abs((first - second).mean())
    difference = first - second
    generator = torch.Generator().manual_seed(seed)
    exceed = 1
    for _ in range(iterations):
        signs = torch.randint(0, 2, difference.shape, generator=generator) * 2 - 1
        statistic = torch.abs((difference * signs).mean())
        exceed += int(statistic >= observed)
    return exceed / (iterations + 1)


def bootstrap_difference(
    first: Tensor,
    second: Tensor,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    if first.shape != second.shape:
        raise ValueError("Bootstrap samples must align")
    generator = torch.Generator().manual_seed(seed)
    differences = torch.empty(iterations, dtype=torch.float64)
    for iteration in range(iterations):
        indices = torch.randint(first.numel(), (first.numel(),), generator=generator)
        differences[iteration] = (first[indices] - second[indices]).double().mean()
    alpha = (1.0 - confidence) / 2.0
    return (
        float(differences.mean()),
        float(torch.quantile(differences, alpha)),
        float(torch.quantile(differences, 1.0 - alpha)),
    )


@dataclass(frozen=True)
class MultipleComparison:
    raw_p: float
    adjusted_p: float
    significant: bool


def correct_family(p_values: list[float], alpha: float = 0.01) -> list[MultipleComparison]:
    adjusted, decisions = holm_bonferroni(p_values, alpha)
    return [
        MultipleComparison(raw, corrected, decision)
        for raw, corrected, decision in zip(p_values, adjusted, decisions, strict=True)
    ]
