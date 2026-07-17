from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor


@dataclass(frozen=True)
class GraphPrior:
    pathway_mask: Tensor
    edge_index: Tensor
    edge_strength: Tensor
    splicing_names: tuple[str, ...]
    metabolic_names: tuple[str, ...]
    pathway_names: tuple[str, ...]

    def to(self, device: torch.device) -> GraphPrior:
        return GraphPrior(
            pathway_mask=self.pathway_mask.to(device),
            edge_index=self.edge_index.to(device),
            edge_strength=self.edge_strength.to(device),
            splicing_names=self.splicing_names,
            metabolic_names=self.metabolic_names,
            pathway_names=self.pathway_names,
        )


def ordered_unique(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def load_membership(path: Path) -> tuple[Tensor, tuple[str, ...], tuple[str, ...]]:
    frame = pd.read_csv(path, sep="\t")
    required = {"feature", "pathway"}
    if not required.issubset(frame.columns):
        raise ValueError("Membership table requires feature and pathway columns")
    features = ordered_unique(frame["feature"].astype(str).tolist())
    pathways = ordered_unique(frame["pathway"].astype(str).tolist())
    feature_index = {value: index for index, value in enumerate(features)}
    pathway_index = {value: index for index, value in enumerate(pathways)}
    mask = torch.zeros((len(features), len(pathways)), dtype=torch.float32)
    for row in frame.itertuples(index=False):
        mask[feature_index[str(row.feature)], pathway_index[str(row.pathway)]] = 1.0
    if torch.any(mask.sum(dim=0) == 0):
        raise ValueError("Every pathway must have at least one member")
    return mask, features, pathways


def load_cross_edges(
    path: Path,
    splicing_names: tuple[str, ...],
    metabolic_names: tuple[str, ...],
    minimum_peaks: int = 3,
) -> tuple[Tensor, Tensor]:
    frame = pd.read_csv(path, sep="\t")
    required = {"splicing", "metabolic", "reproducible_peaks", "splicinglore", "strength"}
    if not required.issubset(frame.columns):
        raise ValueError("Cross-edge table is missing required provenance columns")
    admitted = frame[(frame["reproducible_peaks"] >= minimum_peaks) & frame["splicinglore"]]
    splicing_index = {value: index for index, value in enumerate(splicing_names)}
    metabolic_index = {value: index for index, value in enumerate(metabolic_names)}
    sources: list[int] = []
    targets: list[int] = []
    strengths: list[float] = []
    for row in admitted.itertuples(index=False):
        source = str(row.splicing)
        target = str(row.metabolic)
        if source in splicing_index and target in metabolic_index:
            sources.append(splicing_index[source])
            targets.append(metabolic_index[target])
            strengths.append(float(row.strength))
    if not sources:
        raise ValueError("No RBP-to-enzyme edges passed the two-source gate")
    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    strength = torch.tensor(strengths, dtype=torch.float32)
    strength = strength / strength.sum().clamp_min(torch.finfo(strength.dtype).eps)
    return edge_index, strength


def build_prior(membership: Path, edges: Path, splicing: Path) -> GraphPrior:
    mask, metabolic_names, pathway_names = load_membership(membership)
    splicing_frame = pd.read_csv(splicing, sep="\t")
    if "event" not in splicing_frame.columns:
        raise ValueError("Splicing catalog requires an event column")
    splicing_names = ordered_unique(splicing_frame["event"].astype(str).tolist())
    edge_index, edge_strength = load_cross_edges(
        edges,
        splicing_names,
        metabolic_names,
    )
    return GraphPrior(
        pathway_mask=mask,
        edge_index=edge_index,
        edge_strength=edge_strength,
        splicing_names=splicing_names,
        metabolic_names=metabolic_names,
        pathway_names=pathway_names,
    )
