from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from explainome_networks.backbones import build_backbone
from explainome_networks.priors import GraphPrior


class MaskedLinear(nn.Module):
    def __init__(self, mask: Tensor) -> None:
        super().__init__()
        self.register_buffer("mask", mask.t().contiguous())
        self.weight = nn.Parameter(torch.empty(mask.shape[1], mask.shape[0]))
        self.bias = nn.Parameter(torch.zeros(mask.shape[1]))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, values: Tensor) -> Tensor:
        return F.linear(values, self.weight * self.mask, self.bias)


class ModalityProjector(nn.Module):
    def __init__(self, input_width: int, output_width: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(input_width),
            nn.Linear(input_width, output_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_width, output_width),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.layers(values)


class MultiOmicsFusion(nn.Module):
    def __init__(self, widths: tuple[int, ...], hidden: int, dropout: float) -> None:
        super().__init__()
        self.projectors = nn.ModuleList(
            ModalityProjector(width, hidden, dropout) for width in widths
        )
        self.gates = nn.ModuleList(nn.Linear(hidden, 1) for _ in widths)
        self.normalization = nn.LayerNorm(hidden)

    def forward(self, modalities: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        projected = torch.stack(
            [
                projector(value)
                for projector, value in zip(self.projectors, modalities, strict=True)
            ],
            dim=1,
        )
        logits = torch.cat(
            [gate(projected[:, index]) for index, gate in enumerate(self.gates)],
            dim=1,
        )
        weights = logits.softmax(dim=1)
        fused = torch.sum(projected * weights.unsqueeze(-1), dim=1)
        return self.normalization(fused), weights


class CrossEdgeAttention(nn.Module):
    def __init__(
        self,
        splicing_width: int,
        metabolic_width: int,
        pathways: int,
        hidden: int,
        heads: int,
        prior: GraphPrior,
    ) -> None:
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden dimension must be divisible by heads")
        self.heads = heads
        self.head_width = hidden // heads
        self.splicing_embedding = nn.Parameter(torch.empty(splicing_width, hidden))
        self.metabolic_embedding = nn.Parameter(torch.empty(metabolic_width, hidden))
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, pathways)
        self.register_buffer("edge_index", prior.edge_index)
        self.register_buffer("edge_strength", prior.edge_strength)
        nn.init.xavier_uniform_(self.splicing_embedding)
        nn.init.xavier_uniform_(self.metabolic_embedding)

    def forward(self, splicing: Tensor, metabolic: Tensor) -> tuple[Tensor, Tensor]:
        source, target = self.edge_index
        splicing_nodes = splicing.unsqueeze(-1) * self.splicing_embedding.unsqueeze(0)
        metabolic_nodes = metabolic.unsqueeze(-1) * self.metabolic_embedding.unsqueeze(0)
        query = self.query(splicing_nodes[:, source])
        key = self.key(metabolic_nodes[:, target])
        value = self.value(metabolic_nodes[:, target])
        batch, edges, _ = query.shape
        query = query.view(batch, edges, self.heads, self.head_width)
        key = key.view(batch, edges, self.heads, self.head_width)
        value = value.view(batch, edges, self.heads, self.head_width)
        logits = torch.sum(query * key, dim=-1) / self.head_width**0.5
        logits = logits + self.edge_strength.clamp_min(1e-12).log().view(1, edges, 1)
        weights = self.segment_softmax(logits, target)
        messages = (weights.unsqueeze(-1) * value).reshape(batch, edges, -1)
        pooled = torch.zeros(
            batch,
            self.metabolic_embedding.shape[0],
            messages.shape[-1],
            device=messages.device,
            dtype=messages.dtype,
        )
        pooled.index_add_(1, target, messages)
        return self.output(pooled.mean(dim=1)), weights.mean(dim=-1)

    @staticmethod
    def segment_softmax(logits: Tensor, targets: Tensor) -> Tensor:
        output = torch.zeros_like(logits)
        for target in torch.unique(targets):
            selection = targets == target
            output[:, selection] = logits[:, selection].softmax(dim=1)
        return output


class CausalEncoder(nn.Module):
    def __init__(self, pathways: int, backbone: int, latent: int) -> None:
        super().__init__()
        self.pathway_mean = nn.Linear(pathways, latent)
        self.pathway_scale = nn.Linear(pathways, latent)
        self.backbone_mean = nn.Linear(backbone, latent)
        self.outcome = nn.Linear(latent, 1)

    def forward(self, pathways: Tensor, backbone: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean = self.pathway_mean(pathways)
        scale = F.softplus(self.pathway_scale(pathways)) + 1e-5
        latent = mean + torch.randn_like(mean) * scale if self.training else mean
        context = self.backbone_mean(backbone)
        outcome = self.outcome(latent).squeeze(-1)
        return latent, context, outcome


@dataclass(frozen=True)
class NetworkOutput:
    risk: Tensor
    pathways: Tensor
    pathway_indices: Tensor
    edge_attention: Tensor
    modality_weights: Tensor
    causal_latent: Tensor
    backbone_latent: Tensor
    causal_outcome: Tensor


class ExplainOMENetwork(nn.Module):
    def __init__(
        self,
        modality_widths: tuple[int, int, int, int, int],
        hidden: int,
        metabolic_width: int,
        pathway_width: int,
        heads: int,
        dropout: float,
        top_k: int,
        prior: GraphPrior,
        backbone_name: str = "cellfm",
    ) -> None:
        super().__init__()
        if prior.pathway_mask.shape != (metabolic_width, pathway_width):
            raise ValueError("Pathway mask dimensions do not match model dimensions")
        self.top_k = top_k
        self.backbone = build_backbone(backbone_name, modality_widths[0], dropout)
        backbone_width = int(getattr(self.backbone, "width"))
        self.backbone_bridge = nn.Linear(backbone_width, hidden)
        self.auxiliary_fusion = MultiOmicsFusion(modality_widths[1:], hidden, dropout)
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.Sigmoid(),
        )
        self.metabolic_projection = nn.Linear(hidden, metabolic_width)
        self.pathway_head = MaskedLinear(prior.pathway_mask)
        self.pathway_norm = nn.LayerNorm(pathway_width)
        self.cross_attention = CrossEdgeAttention(
            modality_widths[1], metabolic_width, pathway_width, hidden, heads, prior
        )
        self.causal = CausalEncoder(pathway_width, hidden, hidden // 2)
        self.risk_head = nn.Sequential(
            nn.LayerNorm(pathway_width),
            nn.Dropout(dropout),
            nn.Linear(pathway_width, 1),
        )

    def forward(
        self,
        expression: Tensor,
        splicing: Tensor,
        methylation: Tensor,
        copy_number: Tensor,
        mutation: Tensor,
    ) -> NetworkOutput:
        expression_state = self.backbone_bridge(self.backbone(expression))
        auxiliary_state, auxiliary_weights = self.auxiliary_fusion(
            (splicing, methylation, copy_number, mutation)
        )
        gate = self.fusion_gate(torch.cat((expression_state, auxiliary_state), dim=1))
        backbone = gate * expression_state + (1.0 - gate) * auxiliary_state
        modality_weights = torch.cat(
            (
                gate.mean(dim=1, keepdim=True),
                (1.0 - gate.mean(dim=1, keepdim=True)) * auxiliary_weights,
            ),
            dim=1,
        )
        metabolic = self.metabolic_projection(backbone)
        pathways = F.gelu(self.pathway_norm(self.pathway_head(metabolic)))
        cross, attention = self.cross_attention(splicing, metabolic)
        pathways = pathways + cross
        causal_latent, backbone_latent, causal_outcome = self.causal(pathways, backbone)
        risk = self.risk_head(pathways).squeeze(-1)
        indices = torch.topk(pathways, self.top_k, dim=-1).indices
        return NetworkOutput(
            risk=risk,
            pathways=pathways,
            pathway_indices=indices,
            edge_attention=attention,
            modality_weights=modality_weights,
            causal_latent=causal_latent,
            backbone_latent=backbone_latent,
            causal_outcome=causal_outcome,
        )
