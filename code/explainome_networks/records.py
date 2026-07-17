from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset


@dataclass(frozen=True)
class AtlasPaths:
    expression: Path
    splicing: Path
    methylation: Path
    copy_number: Path
    mutation: Path
    clinical: Path
    gsva: Path


@dataclass(frozen=True)
class FeatureBundle:
    expression: Tensor
    splicing: Tensor
    methylation: Tensor
    copy_number: Tensor
    mutation: Tensor
    gsva: Tensor
    duration: Tensor
    event: Tensor
    sample_ids: tuple[str, ...]

    def __len__(self) -> int:
        return self.expression.shape[0]


@dataclass(frozen=True)
class PatientRecord:
    expression: Tensor
    splicing: Tensor
    methylation: Tensor
    copy_number: Tensor
    mutation: Tensor
    gsva: Tensor
    duration: Tensor
    event: Tensor
    index: Tensor


class AtlasDataset(Dataset[PatientRecord]):
    def __init__(self, bundle: FeatureBundle) -> None:
        self.bundle = bundle

    def __len__(self) -> int:
        return len(self.bundle)

    def __getitem__(self, index: int) -> PatientRecord:
        return PatientRecord(
            expression=self.bundle.expression[index],
            splicing=self.bundle.splicing[index],
            methylation=self.bundle.methylation[index],
            copy_number=self.bundle.copy_number[index],
            mutation=self.bundle.mutation[index],
            gsva=self.bundle.gsva[index],
            duration=self.bundle.duration[index],
            event=self.bundle.event[index],
            index=torch.tensor(index, dtype=torch.long),
        )


def read_matrix(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix in {".tsv", ".txt"}:
        frame = pd.read_csv(path, sep="\t", index_col=0)
    elif path.suffix == ".csv":
        frame = pd.read_csv(path, index_col=0)
    else:
        raise ValueError(f"Unsupported matrix format: {path.suffix}")
    if frame.index.has_duplicates:
        raise ValueError(f"Duplicate sample identifiers in {path.name}")
    return frame


def aligned_frames(paths: AtlasPaths) -> dict[str, pd.DataFrame]:
    frames = {
        "expression": read_matrix(paths.expression),
        "splicing": read_matrix(paths.splicing),
        "methylation": read_matrix(paths.methylation),
        "copy_number": read_matrix(paths.copy_number),
        "mutation": read_matrix(paths.mutation),
        "clinical": read_matrix(paths.clinical),
        "gsva": read_matrix(paths.gsva),
    }
    common = set.intersection(*(set(frame.index) for frame in frames.values()))
    if not common:
        raise ValueError("No sample identifiers are shared across modalities")
    order = sorted(common)
    return {name: frame.loc[order] for name, frame in frames.items()}


def log2_tpm1(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64)
    if np.any(values < 0.0):
        raise ValueError("TPM input contains negative values")
    return pd.DataFrame(np.log2(values + 1.0), index=frame.index, columns=frame.columns)


def clip_psi(frame: pd.DataFrame, lower: float = 0.05, upper: float = 0.95) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64)
    observed = values[np.isfinite(values)]
    if observed.size and (observed.min() < 0.0 or observed.max() > 1.0):
        raise ValueError("PSI values must lie in the unit interval")
    medians = frame.median(axis=0)
    return frame.fillna(medians).clip(lower=lower, upper=upper)


def zscore(frame: pd.DataFrame) -> pd.DataFrame:
    means = frame.mean(axis=0)
    scales = frame.std(axis=0, ddof=0).replace(0.0, 1.0)
    return (frame - means) / scales


def tensorize(frame: pd.DataFrame) -> Tensor:
    values = frame.to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values remain after preprocessing")
    return torch.from_numpy(values)


def load_bundle(paths: AtlasPaths) -> FeatureBundle:
    frames = aligned_frames(paths)
    clinical = frames["clinical"]
    required = {"duration", "event"}
    if not required.issubset(clinical.columns):
        raise ValueError("Clinical matrix requires duration and event columns")
    return FeatureBundle(
        expression=tensorize(log2_tpm1(frames["expression"])),
        splicing=tensorize(clip_psi(frames["splicing"])),
        methylation=tensorize(frames["methylation"].clip(0.0, 1.0)),
        copy_number=tensorize(zscore(frames["copy_number"])),
        mutation=tensorize(frames["mutation"].clip(0.0, 1.0)),
        gsva=tensorize(frames["gsva"]),
        duration=torch.from_numpy(clinical["duration"].to_numpy(dtype=np.float32, copy=True)),
        event=torch.from_numpy(clinical["event"].to_numpy(dtype=np.float32, copy=True)),
        sample_ids=tuple(str(item) for item in clinical.index),
    )


def stratified_split(
    events: Tensor,
    fractions: tuple[float, float, float],
    seed: int,
) -> tuple[Tensor, Tensor, Tensor]:
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Split fractions must sum to one")
    generator = torch.Generator().manual_seed(seed)
    groups: list[list[Tensor]] = [[], [], []]
    for value in (0.0, 1.0):
        indices = torch.nonzero(events == value, as_tuple=False).flatten()
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        first = round(indices.numel() * fractions[0])
        second = first + round(indices.numel() * fractions[1])
        groups[0].append(indices[:first])
        groups[1].append(indices[first:second])
        groups[2].append(indices[second:])
    return tuple(torch.cat(group).sort().values for group in groups)  # type: ignore[return-value]


def select_bundle(bundle: FeatureBundle, indices: Tensor) -> FeatureBundle:
    positions = indices.tolist()
    return FeatureBundle(
        expression=bundle.expression[indices],
        splicing=bundle.splicing[indices],
        methylation=bundle.methylation[indices],
        copy_number=bundle.copy_number[indices],
        mutation=bundle.mutation[indices],
        gsva=bundle.gsva[indices],
        duration=bundle.duration[indices],
        event=bundle.event[indices],
        sample_ids=tuple(bundle.sample_ids[position] for position in positions),
    )
