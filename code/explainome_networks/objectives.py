from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from explainome_networks.components import NetworkOutput


def cox_partial_likelihood(risk: Tensor, duration: Tensor, event: Tensor) -> Tensor:
    if risk.ndim != 1 or duration.shape != risk.shape or event.shape != risk.shape:
        raise ValueError("Cox inputs must be aligned one-dimensional tensors")
    order = torch.argsort(duration, descending=True)
    ordered_risk = risk[order]
    ordered_event = event[order]
    log_cumulative_hazard = torch.logcumsumexp(ordered_risk, dim=0)
    contributions = ordered_risk - log_cumulative_hazard
    observed = ordered_event.sum()
    if observed <= 0:
        return ordered_risk.sum() * 0.0
    return -(contributions * ordered_event).sum() / observed


def pathway_preservation(pathways: Tensor, gsva: Tensor) -> Tensor:
    if pathways.shape != gsva.shape:
        raise ValueError("Pathway activations and GSVA targets must align")
    return F.mse_loss(pathways, gsva)


def edge_consistency(attention: Tensor, strengths: Tensor) -> Tensor:
    if attention.ndim != 2 or attention.shape[1] != strengths.numel():
        raise ValueError("Attention matrix and eCLIP strengths do not align")
    target = strengths / strengths.sum().clamp_min(torch.finfo(strengths.dtype).eps)
    target = target.unsqueeze(0).expand_as(attention)
    prediction = attention / attention.sum(dim=1, keepdim=True).clamp_min(
        torch.finfo(attention.dtype).eps
    )
    return F.mse_loss(prediction, target)


def pairwise_squared_distance(left: Tensor, right: Tensor) -> Tensor:
    return (
        left.square().sum(dim=1, keepdim=True)
        + right.square().sum(dim=1).unsqueeze(0)
        - 2.0 * left @ right.t()
    ).clamp_min(0.0)


def rbf_kernel(left: Tensor, right: Tensor, scales: tuple[float, ...]) -> Tensor:
    distance = pairwise_squared_distance(left, right)
    kernels = [torch.exp(-distance / (2.0 * scale * scale)) for scale in scales]
    return torch.stack(kernels).mean(dim=0)


def maximum_mean_discrepancy(
    source: Tensor,
    target: Tensor,
    scales: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> Tensor:
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("MMD inputs must be matrices with a shared feature width")
    source_kernel = rbf_kernel(source, source, scales)
    target_kernel = rbf_kernel(target, target, scales)
    cross_kernel = rbf_kernel(source, target, scales)
    return source_kernel.mean() + target_kernel.mean() - 2.0 * cross_kernel.mean()


def info_nce(anchor: Tensor, positive: Tensor, temperature: float = 0.1) -> Tensor:
    if anchor.shape != positive.shape or anchor.ndim != 2:
        raise ValueError("InfoNCE views must have equal matrix shapes")
    normalized_anchor = F.normalize(anchor, dim=1)
    normalized_positive = F.normalize(positive, dim=1)
    logits = normalized_anchor @ normalized_positive.t() / temperature
    labels = torch.arange(anchor.shape[0], device=anchor.device)
    return F.cross_entropy(logits, labels)


def causal_information_bottleneck(
    causal_latent: Tensor,
    backbone_latent: Tensor,
    causal_outcome: Tensor,
    event: Tensor,
    beta: float,
) -> Tensor:
    outcome_loss = F.binary_cross_entropy_with_logits(causal_outcome, event)
    dependence = -info_nce(causal_latent, backbone_latent)
    return outcome_loss + beta * dependence


@dataclass(frozen=True)
class LossWeights:
    pathway: float = 0.1
    rbp: float = 0.05
    cib: float = 0.01
    mmd: float = 0.02


@dataclass(frozen=True)
class LossBreakdown:
    total: Tensor
    prediction: Tensor
    pathway: Tensor
    rbp: Tensor
    cib: Tensor
    mmd: Tensor


def composite_objective(
    output: NetworkOutput,
    duration: Tensor,
    event: Tensor,
    gsva: Tensor,
    edge_strength: Tensor,
    weights: LossWeights,
    beta: float,
    target_embedding: Tensor | None = None,
) -> LossBreakdown:
    prediction = cox_partial_likelihood(output.risk, duration, event)
    pathway = pathway_preservation(output.pathways, gsva)
    rbp = edge_consistency(output.edge_attention, edge_strength)
    cib = causal_information_bottleneck(
        output.causal_latent,
        output.backbone_latent,
        output.causal_outcome,
        event,
        beta,
    )
    mmd = (
        maximum_mean_discrepancy(output.backbone_latent, target_embedding)
        if target_embedding is not None
        else output.risk.sum() * 0.0
    )
    total = (
        prediction
        + weights.pathway * pathway
        + weights.rbp * rbp
        + weights.cib * cib
        + weights.mmd * mmd
    )
    return LossBreakdown(total, prediction, pathway, rbp, cib, mmd)


def annealed_beta(epoch: int, start: float, end: float, annealing_epochs: int) -> float:
    if annealing_epochs <= 0:
        raise ValueError("annealing_epochs must be positive")
    progress = min(max(epoch, 0) / annealing_epochs, 1.0)
    return start + progress * (end - start)
