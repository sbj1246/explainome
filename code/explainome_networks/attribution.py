from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn


def scalar_output(output: object) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0]
    risk = getattr(output, "risk", None)
    if isinstance(risk, Tensor):
        return risk
    raise TypeError("Model output does not expose a score tensor")


def vanilla_gradient(model: nn.Module, features: Tensor) -> Tensor:
    values = features.detach().clone().requires_grad_(True)
    score = scalar_output(model(values)).sum()
    gradient = torch.autograd.grad(score, values)[0]
    return gradient * values


def integrated_gradients(
    model: nn.Module,
    features: Tensor,
    baseline: Tensor | None = None,
    steps: int = 50,
) -> Tensor:
    if steps <= 0:
        raise ValueError("Integrated-gradient steps must be positive")
    reference = torch.zeros_like(features) if baseline is None else baseline
    if reference.shape != features.shape:
        raise ValueError("Integrated-gradient baseline must match the input")
    accumulated = torch.zeros_like(features)
    for alpha in torch.linspace(0.0, 1.0, steps, device=features.device):
        interpolated = (reference + alpha * (features - reference)).requires_grad_(True)
        score = scalar_output(model(interpolated)).sum()
        accumulated = accumulated + torch.autograd.grad(score, interpolated)[0]
    return (features - reference) * accumulated / steps


def deep_lift_rescale(
    model: nn.Module,
    features: Tensor,
    reference: Tensor | None = None,
) -> Tensor:
    baseline = torch.zeros_like(features) if reference is None else reference
    difference = features - baseline
    midpoint = (features + baseline) * 0.5
    midpoint = midpoint.detach().requires_grad_(True)
    score = scalar_output(model(midpoint)).sum()
    gradient = torch.autograd.grad(score, midpoint)[0]
    return difference * gradient


def expected_gradients(
    model: nn.Module,
    features: Tensor,
    background: Tensor,
    samples: int = 100,
    seed: int = 0,
) -> Tensor:
    generator = torch.Generator(device=features.device).manual_seed(seed)
    attribution = torch.zeros_like(features)
    for _ in range(samples):
        indices = torch.randint(
            background.shape[0],
            (features.shape[0],),
            generator=generator,
            device=features.device,
        )
        reference = background[indices]
        alpha = torch.rand(
            features.shape[0],
            1,
            generator=generator,
            device=features.device,
        )
        point = (reference + alpha * (features - reference)).requires_grad_(True)
        score = scalar_output(model(point)).sum()
        gradient = torch.autograd.grad(score, point)[0]
        attribution = attribution + gradient * (features - reference)
    return attribution / samples


def kernel_shap(
    predictor: Callable[[Tensor], Tensor],
    features: Tensor,
    background: Tensor,
    samples: int = 100,
    seed: int = 0,
) -> Tensor:
    if features.shape[0] != 1:
        raise ValueError("Kernel SHAP operates on one sample at a time")
    width = features.shape[1]
    generator = torch.Generator(device=features.device).manual_seed(seed)
    masks = torch.randint(
        0,
        2,
        (samples, width),
        generator=generator,
        device=features.device,
    ).float()
    masks[0] = 0.0
    masks[1] = 1.0
    reference = background.mean(dim=0, keepdim=True)
    perturbed = masks * features + (1.0 - masks) * reference
    outputs = predictor(perturbed).detach()
    cardinality = masks.sum(dim=1).clamp(1.0, width - 1.0)
    weights = (width - 1.0) / (cardinality * (width - cardinality))
    weights[0] = weights[1] = weights.max() * 1000.0
    design = torch.cat((torch.ones(samples, 1, device=features.device), masks), dim=1)
    weighted_design = design * weights.sqrt().unsqueeze(1)
    weighted_output = outputs * weights.sqrt()
    coefficients = torch.linalg.lstsq(weighted_design, weighted_output).solution
    return coefficients[1:].unsqueeze(0)


def layer_relevance(
    layers: list[nn.Linear],
    activations: list[Tensor],
    output_relevance: Tensor,
    epsilon: float = 1e-6,
) -> Tensor:
    if len(layers) != len(activations):
        raise ValueError("Layer and activation sequences must align")
    relevance = output_relevance
    for layer, activation in reversed(list(zip(layers, activations, strict=True))):
        contribution = activation.unsqueeze(2) * layer.weight.t().unsqueeze(0)
        denominator = contribution.sum(dim=1, keepdim=True)
        stabilizer = epsilon * torch.where(denominator >= 0.0, 1.0, -1.0)
        messages = contribution / (denominator + stabilizer) * relevance.unsqueeze(1)
        relevance = messages.sum(dim=2)
    return relevance


def pathway_aggregate(attribution: Tensor, membership: Tensor) -> Tensor:
    if attribution.shape[1] != membership.shape[0]:
        raise ValueError("Attributions and membership mask do not align")
    denominator = membership.sum(dim=0).clamp_min(1.0)
    return attribution.abs() @ membership / denominator


def top_features(attribution: Tensor, count: int) -> Tensor:
    return torch.topk(attribution.abs(), count, dim=1).indices


def ablate_features(features: Tensor, indices: Tensor, replacement: Tensor | None = None) -> Tensor:
    output = features.clone()
    values = torch.zeros_like(output) if replacement is None else replacement
    output.scatter_(1, indices, values.gather(1, indices))
    return output


def insertion_deletion_curve(
    predictor: Callable[[Tensor], Tensor],
    features: Tensor,
    attribution: Tensor,
    steps: int = 20,
) -> tuple[Tensor, Tensor]:
    order = torch.argsort(attribution.abs(), dim=1, descending=True)
    deletion = features.clone()
    insertion = torch.zeros_like(features)
    deletion_scores: list[Tensor] = [predictor(deletion)]
    insertion_scores: list[Tensor] = [predictor(insertion)]
    chunk = max(1, features.shape[1] // steps)
    for start in range(0, features.shape[1], chunk):
        selected = order[:, start : start + chunk]
        deletion.scatter_(1, selected, torch.zeros_like(selected, dtype=features.dtype))
        insertion.scatter_(1, selected, features.gather(1, selected))
        deletion_scores.append(predictor(deletion))
        insertion_scores.append(predictor(insertion))
    return torch.stack(deletion_scores), torch.stack(insertion_scores)
