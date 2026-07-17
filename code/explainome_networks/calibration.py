from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def aggregate_predictions(predictions: Tensor, method: str) -> Tensor:
    if predictions.ndim != 2:
        raise ValueError("Ensemble predictions require seed by sample shape")
    if method == "mean":
        return predictions.mean(dim=0)
    if method == "median":
        return predictions.median(dim=0).values
    if method == "trimmed_mean":
        if predictions.shape[0] < 5:
            raise ValueError("Trimmed mean requires at least five members")
        ordered = predictions.sort(dim=0).values
        trim = max(1, round(predictions.shape[0] * 0.1))
        return ordered[trim:-trim].mean(dim=0)
    if method == "rank_mean":
        ranks = torch.argsort(torch.argsort(predictions, dim=1), dim=1).float()
        return ranks.mean(dim=0) / max(predictions.shape[1] - 1, 1)
    raise ValueError(f"Unsupported ensemble method: {method}")


def ensemble_disagreement(predictions: Tensor) -> Tensor:
    return predictions.std(dim=0, unbiased=True)


def quantile(values: Tensor, level: float, finite_sample: bool = True) -> Tensor:
    if not 0.0 < level < 1.0:
        raise ValueError("Quantile level must lie in (0, 1)")
    adjusted = level
    if finite_sample:
        adjusted = min(
            1.0, torch.ceil(torch.tensor((values.numel() + 1) * level)).item() / values.numel()
        )
    return torch.quantile(values, adjusted, interpolation="higher")


@dataclass(frozen=True)
class ConformalSet:
    lower: Tensor
    upper: Tensor
    threshold: float


def split_conformal_regression(
    calibration_prediction: Tensor,
    calibration_target: Tensor,
    prediction: Tensor,
    coverage: float = 0.9,
) -> ConformalSet:
    if calibration_prediction.shape != calibration_target.shape:
        raise ValueError("Calibration predictions and targets must align")
    scores = torch.abs(calibration_prediction - calibration_target)
    threshold = quantile(scores, coverage)
    return ConformalSet(
        lower=prediction - threshold,
        upper=prediction + threshold,
        threshold=float(threshold),
    )


def aps_scores(probabilities: Tensor, labels: Tensor) -> Tensor:
    ordered_probabilities, order = probabilities.sort(dim=1, descending=True)
    cumulative = ordered_probabilities.cumsum(dim=1)
    inverse = torch.argsort(order, dim=1)
    positions = inverse.gather(1, labels.long().unsqueeze(1))
    return cumulative.gather(1, positions).squeeze(1)


def adaptive_prediction_sets(
    calibration_probabilities: Tensor,
    calibration_labels: Tensor,
    probabilities: Tensor,
    coverage: float = 0.9,
) -> Tensor:
    scores = aps_scores(calibration_probabilities, calibration_labels)
    threshold = quantile(scores, coverage)
    ordered_probabilities, order = probabilities.sort(dim=1, descending=True)
    included_ordered = ordered_probabilities.cumsum(dim=1) <= threshold
    included_ordered[:, 0] = True
    included = torch.zeros_like(included_ordered)
    included.scatter_(1, order, included_ordered)
    return included


def empirical_coverage(sets: Tensor, labels: Tensor) -> float:
    selected = sets.gather(1, labels.long().unsqueeze(1)).float()
    return float(selected.mean())


def expected_calibration_error(probabilities: Tensor, labels: Tensor, bins: int = 15) -> float:
    confidence, prediction = probabilities.max(dim=1)
    correctness = prediction == labels
    boundaries = torch.linspace(0.0, 1.0, bins + 1, device=probabilities.device)
    total = torch.zeros((), device=probabilities.device)
    for index in range(bins):
        selected = (confidence > boundaries[index]) & (confidence <= boundaries[index + 1])
        if selected.any():
            accuracy = correctness[selected].float().mean()
            average_confidence = confidence[selected].mean()
            total = total + selected.float().mean() * torch.abs(accuracy - average_confidence)
    return float(total)


def brier_score(probabilities: Tensor, labels: Tensor) -> float:
    targets = torch.nn.functional.one_hot(labels.long(), probabilities.shape[1]).float()
    return float(torch.mean(torch.sum((probabilities - targets) ** 2, dim=1)))


def temperature_scale(
    logits: Tensor, labels: Tensor, iterations: int = 100
) -> tuple[Tensor, float]:
    log_temperature = torch.zeros((), requires_grad=True, device=logits.device)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=iterations)

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = torch.nn.functional.cross_entropy(logits / temperature, labels.long())
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.detach().exp().clamp(0.05, 20.0))
    return logits / temperature, temperature
