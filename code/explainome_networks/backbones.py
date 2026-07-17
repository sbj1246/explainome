from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn


class TokenBackbone(Protocol):
    width: int

    def encode(self, expression: Tensor) -> Tensor: ...

    def parameters(self, recurse: bool = True) -> object: ...


@dataclass(frozen=True)
class BackboneDescriptor:
    name: str
    width: int
    layers: int
    heads: int
    vocabulary: int
    batch_size: int


BACKBONES = {
    "geneformer": BackboneDescriptor("geneformer", 512, 12, 8, 25426, 32),
    "scgpt": BackboneDescriptor("scgpt", 512, 12, 8, 60697, 32),
    "scfoundation": BackboneDescriptor("scfoundation", 768, 12, 12, 19264, 24),
    "cellfm": BackboneDescriptor("cellfm", 800, 24, 16, 24000, 16),
}


class RankValueTokenizer(nn.Module):
    def __init__(self, genes: int, vocabulary: int, width: int, maximum_tokens: int) -> None:
        super().__init__()
        self.maximum_tokens = maximum_tokens
        self.gene_embedding = nn.Embedding(genes + 1, width, padding_idx=0)
        self.rank_embedding = nn.Embedding(vocabulary, width)
        self.value_projection = nn.Sequential(
            nn.Linear(1, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    def forward(self, expression: Tensor) -> tuple[Tensor, Tensor]:
        count = min(expression.shape[1], self.maximum_tokens)
        values, indices = torch.topk(expression, count, dim=1, sorted=True)
        gene_tokens = self.gene_embedding(indices + 1)
        ranks = torch.arange(count, device=expression.device).unsqueeze(0)
        rank_tokens = self.rank_embedding(ranks).expand(expression.shape[0], -1, -1)
        value_tokens = self.value_projection(values.unsqueeze(-1))
        return gene_tokens + rank_tokens + value_tokens, values > 0


class ContinuousValueTokenizer(nn.Module):
    def __init__(self, genes: int, width: int, bins: int, maximum_tokens: int) -> None:
        super().__init__()
        self.maximum_tokens = maximum_tokens
        self.gene_embedding = nn.Embedding(genes + 1, width, padding_idx=0)
        self.value_embedding = nn.Embedding(bins + 1, width, padding_idx=0)
        self.bins = bins

    def forward(self, expression: Tensor) -> tuple[Tensor, Tensor]:
        count = min(expression.shape[1], self.maximum_tokens)
        values, indices = torch.topk(expression, count, dim=1, sorted=False)
        maximum = values.amax(dim=1, keepdim=True).clamp_min(1e-8)
        discretized = torch.ceil(values / maximum * self.bins).long().clamp(0, self.bins)
        tokens = self.gene_embedding(indices + 1) + self.value_embedding(discretized)
        return tokens, values > 0


class TransformerAtlasBackbone(nn.Module):
    def __init__(
        self,
        genes: int,
        descriptor: BackboneDescriptor,
        maximum_tokens: int,
        tokenizer: str,
        dropout: float,
    ) -> None:
        super().__init__()
        self.width = descriptor.width
        if tokenizer == "rank":
            self.tokenizer = RankValueTokenizer(
                genes,
                descriptor.vocabulary,
                descriptor.width,
                maximum_tokens,
            )
        elif tokenizer == "continuous":
            self.tokenizer = ContinuousValueTokenizer(
                genes,
                descriptor.width,
                51,
                maximum_tokens,
            )
        else:
            raise ValueError(f"Unknown tokenizer: {tokenizer}")
        layer = nn.TransformerEncoderLayer(
            d_model=descriptor.width,
            nhead=descriptor.heads,
            dim_feedforward=descriptor.width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=descriptor.layers,
            norm=nn.LayerNorm(descriptor.width),
            enable_nested_tensor=False,
        )
        self.pool_query = nn.Parameter(torch.empty(descriptor.width))
        nn.init.normal_(self.pool_query, std=descriptor.width**-0.5)

    def encode(self, expression: Tensor) -> Tensor:
        tokens, observed = self.tokenizer(expression)
        encoded = self.encoder(tokens, src_key_padding_mask=~observed)
        logits = encoded @ self.pool_query
        logits = logits.masked_fill(~observed, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=1)
        return torch.sum(encoded * weights.unsqueeze(-1), dim=1)

    def forward(self, expression: Tensor) -> Tensor:
        return self.encode(expression)


class ScFoundationBackbone(nn.Module):
    def __init__(self, genes: int, descriptor: BackboneDescriptor, dropout: float) -> None:
        super().__init__()
        self.width = descriptor.width
        self.input = nn.Sequential(
            nn.LayerNorm(genes),
            nn.Linear(genes, descriptor.width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(descriptor.width * 2, descriptor.width),
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(descriptor.width),
                nn.Linear(descriptor.width, descriptor.width * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(descriptor.width * 4, descriptor.width),
            )
            for _ in range(descriptor.layers)
        )
        self.output = nn.LayerNorm(descriptor.width)

    def encode(self, expression: Tensor) -> Tensor:
        state = self.input(expression)
        for block in self.blocks:
            state = state + block(state)
        return self.output(state)

    def forward(self, expression: Tensor) -> Tensor:
        return self.encode(expression)


class CellFMBackbone(nn.Module):
    def __init__(self, genes: int, descriptor: BackboneDescriptor, dropout: float) -> None:
        super().__init__()
        self.width = descriptor.width
        self.gene_vectors = nn.Parameter(torch.empty(genes, descriptor.width))
        self.value_gate = nn.Sequential(
            nn.Linear(1, descriptor.width),
            nn.Sigmoid(),
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(descriptor.width),
                nn.Linear(descriptor.width, descriptor.width * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(descriptor.width * 2, descriptor.width),
            )
            for _ in range(descriptor.layers)
        )
        self.normalization = nn.LayerNorm(descriptor.width)
        nn.init.normal_(self.gene_vectors, std=descriptor.width**-0.5)

    def encode(self, expression: Tensor) -> Tensor:
        normalized = expression / expression.sum(dim=1, keepdim=True).clamp_min(1e-8)
        state = normalized @ self.gene_vectors
        scale = self.value_gate(expression.mean(dim=1, keepdim=True))
        state = state * scale
        for block in self.blocks:
            state = state + block(state)
        return self.normalization(state)

    def forward(self, expression: Tensor) -> Tensor:
        return self.encode(expression)


def build_backbone(name: str, genes: int, dropout: float) -> nn.Module:
    if name not in BACKBONES:
        raise ValueError(f"Unsupported backbone: {name}")
    descriptor = BACKBONES[name]
    if name == "geneformer":
        return TransformerAtlasBackbone(genes, descriptor, 2048, "rank", dropout)
    if name == "scgpt":
        return TransformerAtlasBackbone(genes, descriptor, 2048, "continuous", dropout)
    if name == "scfoundation":
        return ScFoundationBackbone(genes, descriptor, dropout)
    return CellFMBackbone(genes, descriptor, dropout)


def load_pretrained(module: nn.Module, path: Path, strict: bool = True) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if not isinstance(state, dict):
        raise TypeError("Pretrained weight file does not contain a state dictionary")
    module.load_state_dict(state, strict=strict)


def freeze_layers(module: nn.Module, fraction: float) -> None:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("Freeze fraction must be in the unit interval")
    parameters = list(module.parameters())
    boundary = round(len(parameters) * fraction)
    for index, parameter in enumerate(parameters):
        parameter.requires_grad = index >= boundary
