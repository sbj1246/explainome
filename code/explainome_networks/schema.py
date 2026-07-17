from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RunSpec:
    seeds: tuple[int, ...]
    output: Path


@dataclass(frozen=True)
class DataSpec:
    cohort: str
    modalities: tuple[str, ...]
    expression_transform: str
    psi_lower: float
    psi_upper: float
    psi_min_reads: int
    psi_min_coverage: float
    paired_concordance: float


@dataclass(frozen=True)
class ModelSpec:
    backbone: str
    backbone_width: int
    pathway_width: int
    splicing_nodes: int
    metabolic_nodes: int
    layers: int
    heads: int
    dropout: float
    top_k: int
    routing: str


@dataclass(frozen=True)
class TrainSpec:
    epochs: int
    batch_size: int
    accumulation: int
    backbone_lr: float
    head_lr: float
    minimum_lr: float
    warmup_fraction: float
    weight_decay: float
    gradient_clip: float
    precision: str
    optimizer: str
    scheduler: str


@dataclass(frozen=True)
class LossSpec:
    pathway: float
    rbp: float
    cib: float
    mmd: float
    beta_start: float
    beta_end: float
    beta_epochs: int


@dataclass(frozen=True)
class ExperimentSpec:
    run: RunSpec
    data: DataSpec
    model: ModelSpec
    train: TrainSpec
    loss: LossSpec
    source: Path = field(compare=False)

    @classmethod
    def load(cls, path: Path) -> ExperimentSpec:
        payload: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            run=RunSpec(tuple(payload["run"]["seeds"]), Path(payload["run"]["output"])),
            data=DataSpec(
                **{**payload["data"], "modalities": tuple(payload["data"]["modalities"])}
            ),
            model=ModelSpec(**payload["model"]),
            train=TrainSpec(**payload["train"]),
            loss=LossSpec(**payload["loss"]),
            source=path,
        )

    def validate(self) -> None:
        if len(self.run.seeds) != 10 or self.run.seeds != tuple(range(10)):
            raise ValueError("The reported protocol requires seeds 0 through 9")
        if self.model.top_k > self.model.pathway_width:
            raise ValueError("top_k exceeds the pathway dimension")
        if self.model.backbone_width % self.model.heads:
            raise ValueError("backbone width must be divisible by attention heads")
        if not 0.0 <= self.data.psi_lower < self.data.psi_upper <= 1.0:
            raise ValueError("PSI limits must define a subset of the unit interval")
        if self.train.epochs != 50:
            raise ValueError("The reported training schedule uses 50 epochs")
        if self.train.warmup_fraction != 0.05:
            raise ValueError("The reported warmup fraction is 0.05")
