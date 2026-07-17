from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from explainome_networks.benchmarks import survival_labels
from explainome_networks.measures import binary_auc, concordance_index
from explainome_networks.perturbations import subsample_fraction
from explainome_networks.records import FeatureBundle, select_bundle


@dataclass(frozen=True)
class TransferSplit:
    source: str
    target: str
    source_indices: Tensor
    target_indices: Tensor


@dataclass(frozen=True)
class TransferResult:
    source: str
    target: str
    gain_c_index: float
    gain_auroc: float
    source_size: int
    target_size: int


def leave_cancer_out(cancers: Tensor) -> dict[int, TransferSplit]:
    splits: dict[int, TransferSplit] = {}
    for value in torch.unique(cancers).tolist():
        target = torch.nonzero(cancers == value, as_tuple=False).flatten()
        source = torch.nonzero(cancers != value, as_tuple=False).flatten()
        splits[int(value)] = TransferSplit(str(value), str(value), source, target)
    return splits


def source_fraction(bundle: FeatureBundle, fraction: float, seed: int) -> FeatureBundle:
    indices = subsample_fraction(len(bundle), fraction, seed)
    return select_bundle(bundle, indices)


def transfer_scores(
    transferred_risk: Tensor,
    baseline_risk: Tensor,
    target: FeatureBundle,
) -> tuple[float, float]:
    if transferred_risk.shape != baseline_risk.shape:
        raise ValueError("Transferred and baseline risk arrays must align")
    transferred_c = concordance_index(transferred_risk, target.duration, target.event)
    baseline_c = concordance_index(baseline_risk, target.duration, target.event)
    transferred_auc = binary_auc(transferred_risk, survival_labels(target.duration, target.event))
    baseline_auc = binary_auc(baseline_risk, survival_labels(target.duration, target.event))
    return transferred_c - baseline_c, transferred_auc - baseline_auc


def summarize_transfer(results: list[TransferResult]) -> dict[str, float]:
    if not results:
        raise ValueError("Transfer result list is empty")
    gains_c = torch.tensor([item.gain_c_index for item in results])
    gains_auc = torch.tensor([item.gain_auroc for item in results])
    return {
        "mean_c_index_gain": float(gains_c.mean()),
        "std_c_index_gain": float(gains_c.std(unbiased=True)) if len(results) > 1 else 0.0,
        "mean_auroc_gain": float(gains_auc.mean()),
        "std_auroc_gain": float(gains_auc.std(unbiased=True)) if len(results) > 1 else 0.0,
        "source_count": float(len(results)),
    }
