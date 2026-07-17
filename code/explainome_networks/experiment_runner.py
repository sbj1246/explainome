from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from explainome_networks.calibration import (
    adaptive_prediction_sets,
    aggregate_predictions,
    empirical_coverage,
    expected_calibration_error,
)
from explainome_networks.experiment_catalog import ExperimentDefinition, definition
from explainome_networks.measures import (
    concordance_index,
    cross_seed_spearman,
    false_discovery_rate,
    interaction_ratio,
    pathway_recall,
)
from explainome_networks.perturbations import (
    gaussian_batch_shift,
    inject_label_noise,
    mask_features,
    quantile_platform_shift,
    retain_modalities,
)
from explainome_networks.records import AtlasDataset, FeatureBundle
from explainome_networks.runtime import move_record


@dataclass(frozen=True)
class PredictionSet:
    risk: Tensor
    pathways: Tensor
    duration: Tensor
    event: Tensor
    edge_attention: Tensor


@dataclass(frozen=True)
class ExperimentResult:
    identifier: str
    metrics: dict[str, float]
    per_seed: dict[str, list[float]]


def predict(
    model: nn.Module, bundle: FeatureBundle, batch_size: int, device: torch.device
) -> PredictionSet:
    loader = DataLoader(AtlasDataset(bundle), batch_size=batch_size, shuffle=False)
    risks: list[Tensor] = []
    pathways: list[Tensor] = []
    durations: list[Tensor] = []
    events: list[Tensor] = []
    attentions: list[Tensor] = []
    model.eval()
    with torch.no_grad():
        for record in loader:
            values = move_record(record, device)
            output = model(
                values["expression"],
                values["splicing"],
                values["methylation"],
                values["copy_number"],
                values["mutation"],
            )
            risks.append(output.risk.cpu())
            pathways.append(output.pathway_indices.cpu())
            durations.append(values["duration"].cpu())
            events.append(values["event"].cpu())
            attentions.append(output.edge_attention.cpu())
    return PredictionSet(
        risk=torch.cat(risks),
        pathways=torch.cat(pathways),
        duration=torch.cat(durations),
        event=torch.cat(events),
        edge_attention=torch.cat(attentions),
    )


def cohort_metrics(prediction: PredictionSet, expected: Tensor) -> dict[str, float]:
    return {
        "c_index": concordance_index(prediction.risk, prediction.duration, prediction.event),
        "pathway_recall": pathway_recall(prediction.pathways, expected),
        "false_discovery_rate": false_discovery_rate(prediction.pathways, expected),
    }


def seed_metrics(
    predictions: dict[int, PredictionSet],
    expected: Tensor,
) -> dict[str, list[float]]:
    values = {
        "c_index": [],
        "pathway_recall": [],
        "false_discovery_rate": [],
    }
    for seed in sorted(predictions):
        metrics = cohort_metrics(predictions[seed], expected)
        for name in values:
            values[name].append(metrics[name])
    return values


def ensemble_metrics(
    predictions: dict[int, PredictionSet],
    expected: Tensor,
    calibration_labels: Tensor | None = None,
    calibration_probabilities: Tensor | None = None,
) -> dict[str, float]:
    seeds = sorted(predictions)
    risk = aggregate_predictions(torch.stack([predictions[seed].risk for seed in seeds]), "mean")
    pathways = torch.cat([predictions[seed].pathways for seed in seeds], dim=0)
    duration = predictions[seeds[0]].duration
    event = predictions[seeds[0]].event
    report = {
        "c_index": concordance_index(risk, duration, event),
        "pathway_recall": pathway_recall(pathways, expected),
        "false_discovery_rate": false_discovery_rate(pathways, expected),
        "seed_pathway_spearman": cross_seed_spearman(
            [predictions[seed].pathways.float() for seed in seeds]
        ),
    }
    if calibration_labels is not None and calibration_probabilities is not None:
        probability = calibration_probabilities.mean(dim=0, keepdim=True).expand_as(
            calibration_probabilities
        )
        sets = adaptive_prediction_sets(
            calibration_probabilities,
            calibration_labels,
            probability,
            coverage=0.9,
        )
        report["coverage"] = empirical_coverage(sets, calibration_labels)
        report["ece"] = expected_calibration_error(probability, calibration_labels)
        report["set_size"] = float(sets.float().sum(dim=1).mean())
    return report


def robustness_variants(bundle: FeatureBundle, seed: int) -> dict[str, FeatureBundle]:
    return {
        "clean": bundle,
        "label_noise_05": inject_label_noise(bundle, 0.05, seed),
        "label_noise_10": inject_label_noise(bundle, 0.10, seed),
        "label_noise_20": inject_label_noise(bundle, 0.20, seed),
        "mask_10": mask_features(bundle, 0.10, seed),
        "mask_25": mask_features(bundle, 0.25, seed),
        "mask_50": mask_features(bundle, 0.50, seed),
        "platform_shift": quantile_platform_shift(bundle, 32),
        "batch_shift": gaussian_batch_shift(bundle, 0.05, seed),
    }


def missing_modality_variants(bundle: FeatureBundle) -> dict[str, FeatureBundle]:
    return {
        "mutation": retain_modalities(bundle, frozenset({"mutation"})),
        "copy_number": retain_modalities(bundle, frozenset({"copy_number"})),
        "methylation": retain_modalities(bundle, frozenset({"methylation"})),
        "expression": retain_modalities(bundle, frozenset({"expression"})),
        "splicing": retain_modalities(bundle, frozenset({"splicing"})),
        "expression_splicing": retain_modalities(bundle, frozenset({"expression", "splicing"})),
        "complete": bundle,
    }


def run_catalog(
    identifier: str,
    model_factory: Callable[[int], nn.Module],
    bundle: FeatureBundle,
    expected: Tensor,
    batch_size: int,
    device: torch.device,
    weights: Path | None = None,
) -> ExperimentResult:
    experiment: ExperimentDefinition = definition(identifier)
    if not experiment.seeds:
        return ExperimentResult(identifier, {"samples": float(len(bundle))}, {})
    predictions: dict[int, PredictionSet] = {}
    for seed in experiment.seeds:
        model = model_factory(seed).to(device)
        if weights is not None:
            payload = torch.load(
                weights / f"seed_{seed}" / "best.pt", map_location=device, weights_only=False
            )
            model.load_state_dict(payload["model"])
        predictions[seed] = predict(model, bundle, batch_size, device)
    per_seed = seed_metrics(predictions, expected)
    metrics = ensemble_metrics(predictions, expected)
    return ExperimentResult(identifier, metrics, per_seed)


def interaction_metric(full: float, splicing: float, metabolic: float, null: float) -> float:
    return interaction_ratio(full, splicing, metabolic, null)
