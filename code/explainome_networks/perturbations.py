from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from explainome_networks.records import FeatureBundle


def clone_bundle(bundle: FeatureBundle, **changes: Tensor) -> FeatureBundle:
    return replace(bundle, **changes)


def retain_modalities(bundle: FeatureBundle, retained: frozenset[str]) -> FeatureBundle:
    names = ("expression", "splicing", "methylation", "copy_number", "mutation")
    changes = {
        name: getattr(bundle, name) if name in retained else torch.zeros_like(getattr(bundle, name))
        for name in names
    }
    return clone_bundle(bundle, **changes)


def mask_features(bundle: FeatureBundle, rate: float, seed: int) -> FeatureBundle:
    if not 0.0 <= rate <= 1.0:
        raise ValueError("Mask rate must be in the unit interval")
    generator = torch.Generator().manual_seed(seed)
    changes: dict[str, Tensor] = {}
    for name in ("expression", "splicing", "methylation", "copy_number", "mutation"):
        values = getattr(bundle, name)
        mask = torch.rand(values.shape, generator=generator) >= rate
        changes[name] = values * mask.to(values.dtype)
    return clone_bundle(bundle, **changes)


def inject_label_noise(bundle: FeatureBundle, rate: float, seed: int) -> FeatureBundle:
    if not 0.0 <= rate <= 1.0:
        raise ValueError("Noise rate must be in the unit interval")
    generator = torch.Generator().manual_seed(seed)
    flips = torch.rand(bundle.event.shape, generator=generator) < rate
    event = torch.where(flips, 1.0 - bundle.event, bundle.event)
    return clone_bundle(bundle, event=event)


def gaussian_batch_shift(bundle: FeatureBundle, scale: float, seed: int) -> FeatureBundle:
    generator = torch.Generator().manual_seed(seed)
    changes: dict[str, Tensor] = {}
    for name in ("expression", "splicing", "methylation", "copy_number"):
        values = getattr(bundle, name)
        offsets = torch.randn((1, values.shape[1]), generator=generator) * scale
        shifted = values + offsets
        if name in {"splicing", "methylation"}:
            shifted = shifted.clamp(0.0, 1.0)
        changes[name] = shifted
    return clone_bundle(bundle, **changes)


def quantile_platform_shift(bundle: FeatureBundle, bins: int) -> FeatureBundle:
    if bins < 2:
        raise ValueError("Platform bins must be at least two")
    expression = bundle.expression
    order = torch.argsort(expression, dim=1)
    ranks = torch.argsort(order, dim=1).float()
    discretized = torch.floor(ranks / max(expression.shape[1] - 1, 1) * (bins - 1))
    expression = discretized / (bins - 1)
    return clone_bundle(bundle, expression=expression)


def combat(
    values: Tensor,
    batches: Tensor,
    covariates: Tensor | None = None,
) -> Tensor:
    if values.ndim != 2 or batches.ndim != 1 or values.shape[0] != batches.shape[0]:
        raise ValueError("ComBat values and batch labels are not aligned")
    design_parts = [torch.ones(values.shape[0], 1, dtype=values.dtype), F_one_hot(batches)]
    if covariates is not None:
        if covariates.shape[0] != values.shape[0]:
            raise ValueError("ComBat covariates are not sample aligned")
        design_parts.append(covariates)
    design = torch.cat(design_parts, dim=1)
    coefficients = torch.linalg.pinv(design) @ values
    fitted = design @ coefficients
    residual = values - fitted
    pooled_variance = residual.var(dim=0, unbiased=True).clamp_min(1e-8)
    corrected = torch.empty_like(values)
    batch_count = int(batches.max().item()) + 1
    for batch in range(batch_count):
        selected = batches == batch
        batch_residual = residual[selected]
        mean = batch_residual.mean(dim=0)
        variance = batch_residual.var(dim=0, unbiased=False).clamp_min(1e-8)
        shrinkage = selected.sum() / (selected.sum() + 10.0)
        adjusted_mean = shrinkage * mean
        adjusted_variance = shrinkage * variance + (1.0 - shrinkage) * pooled_variance
        corrected[selected] = (batch_residual - adjusted_mean) / adjusted_variance.sqrt()
    biological = design[:, :1] @ coefficients[:1]
    if covariates is not None:
        biological = (
            biological + design[:, -covariates.shape[1] :] @ coefficients[-covariates.shape[1] :]
        )
    return corrected * pooled_variance.sqrt() + biological


def F_one_hot(labels: Tensor) -> Tensor:
    categories = int(labels.max().item()) + 1
    return torch.nn.functional.one_hot(labels.long(), categories).to(torch.float32)


def stratified_indices(metadata: dict[str, Tensor], field: str) -> dict[str, Tensor]:
    if field not in metadata:
        raise KeyError(field)
    values = metadata[field]
    groups: dict[str, Tensor] = {}
    for value in torch.unique(values):
        groups[str(value.item())] = torch.nonzero(values == value, as_tuple=False).flatten()
    return groups


def time_window(duration: Tensor, lower: float, upper: float) -> Tensor:
    if lower < 0.0 or upper <= lower:
        raise ValueError("Invalid follow-up window")
    return torch.nonzero((duration >= lower) & (duration <= upper), as_tuple=False).flatten()


def leave_one_group_out(groups: Tensor) -> dict[int, tuple[Tensor, Tensor]]:
    splits: dict[int, tuple[Tensor, Tensor]] = {}
    for group in torch.unique(groups).tolist():
        test = torch.nonzero(groups == group, as_tuple=False).flatten()
        train = torch.nonzero(groups != group, as_tuple=False).flatten()
        splits[int(group)] = (train, test)
    return splits


def subsample_fraction(size: int, fraction: float, seed: int) -> Tensor:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Subsample fraction must lie in (0, 1]")
    generator = torch.Generator().manual_seed(seed)
    count = max(1, round(size * fraction))
    return torch.randperm(size, generator=generator)[:count].sort().values
