from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from explainome_networks.components import ExplainOMENetwork
from explainome_networks.measures import concordance_index
from explainome_networks.objectives import LossWeights, annealed_beta, composite_objective
from explainome_networks.records import PatientRecord
from explainome_networks.runtime import CheckpointState, move_record, save_checkpoint
from explainome_networks.schema import ExperimentSpec

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpochResult:
    loss: float
    prediction: float
    pathway: float
    rbp: float
    cib: float
    mmd: float
    c_index: float
    examples: int


@dataclass
class RunningLoss:
    total: float = 0.0
    prediction: float = 0.0
    pathway: float = 0.0
    rbp: float = 0.0
    cib: float = 0.0
    mmd: float = 0.0
    examples: int = 0

    def update(
        self, batch: int, values: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
    ) -> None:
        total, prediction, pathway, rbp, cib, mmd = values
        self.total += float(total.detach()) * batch
        self.prediction += float(prediction.detach()) * batch
        self.pathway += float(pathway.detach()) * batch
        self.rbp += float(rbp.detach()) * batch
        self.cib += float(cib.detach()) * batch
        self.mmd += float(mmd.detach()) * batch
        self.examples += batch

    def averages(self) -> tuple[float, float, float, float, float, float]:
        denominator = max(self.examples, 1)
        return (
            self.total / denominator,
            self.prediction / denominator,
            self.pathway / denominator,
            self.rbp / denominator,
            self.cib / denominator,
            self.mmd / denominator,
        )


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def cosine_schedule(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def rate(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def optimizer_for(model: ExplainOMENetwork, spec: ExperimentSpec) -> torch.optim.Adam:
    backbone_parameters = list(model.backbone.parameters())
    backbone_ids = {id(parameter) for parameter in backbone_parameters}
    head_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in backbone_ids
    ]
    return torch.optim.Adam(
        [
            {"params": backbone_parameters, "lr": spec.train.backbone_lr},
            {"params": head_parameters, "lr": spec.train.head_lr},
        ],
        weight_decay=spec.train.weight_decay,
    )


class Trainer:
    def __init__(
        self,
        model: ExplainOMENetwork,
        spec: ExperimentSpec,
        train_loader: DataLoader[PatientRecord],
        validation_loader: DataLoader[PatientRecord],
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.spec = spec
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.device = device
        self.optimizer = optimizer_for(model, spec)
        total_steps = len(train_loader) * spec.train.epochs // spec.train.accumulation
        warmup = round(total_steps * spec.train.warmup_fraction)
        minimum_ratio = spec.train.minimum_lr / spec.train.head_lr
        self.scheduler = cosine_schedule(self.optimizer, total_steps, warmup, minimum_ratio)
        enabled = device.type == "cuda" and spec.train.precision == "fp16"
        self.scaler = torch.cuda.amp.GradScaler(enabled=enabled)
        self.weights = LossWeights(
            pathway=spec.loss.pathway,
            rbp=spec.loss.rbp,
            cib=spec.loss.cib,
            mmd=spec.loss.mmd,
        )
        self.global_step = 0

    def forward_record(self, values: dict[str, Tensor]) -> object:
        return self.model(
            values["expression"],
            values["splicing"],
            values["methylation"],
            values["copy_number"],
            values["mutation"],
        )

    def train_epoch(self, epoch: int) -> EpochResult:
        self.model.train()
        accumulator = RunningLoss()
        risks: list[Tensor] = []
        durations: list[Tensor] = []
        events: list[Tensor] = []
        self.optimizer.zero_grad(set_to_none=True)
        beta = annealed_beta(
            epoch,
            self.spec.loss.beta_start,
            self.spec.loss.beta_end,
            self.spec.loss.beta_epochs,
        )
        for batch_index, record in enumerate(self.train_loader):
            values = move_record(record, self.device)
            autocast_enabled = self.scaler.is_enabled()
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=autocast_enabled,
            ):
                output = self.forward_record(values)
                losses = composite_objective(
                    output,
                    values["duration"],
                    values["event"],
                    values["gsva"],
                    unwrap(self.model).cross_attention.edge_strength,
                    self.weights,
                    beta,
                )
                scaled_loss = losses.total / self.spec.train.accumulation
            self.scaler.scale(scaled_loss).backward()
            boundary = (batch_index + 1) % self.spec.train.accumulation == 0
            final_batch = batch_index + 1 == len(self.train_loader)
            if boundary or final_batch:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.spec.train.gradient_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_step += 1
            batch_size = values["event"].shape[0]
            accumulator.update(
                batch_size,
                (
                    losses.total,
                    losses.prediction,
                    losses.pathway,
                    losses.rbp,
                    losses.cib,
                    losses.mmd,
                ),
            )
            risks.append(output.risk.detach().cpu())
            durations.append(values["duration"].detach().cpu())
            events.append(values["event"].detach().cpu())
        averages = accumulator.averages()
        c_index = concordance_index(torch.cat(risks), torch.cat(durations), torch.cat(events))
        return EpochResult(*averages, c_index, accumulator.examples)

    @torch.no_grad()
    def validate(self) -> EpochResult:
        self.model.eval()
        accumulator = RunningLoss()
        risks: list[Tensor] = []
        durations: list[Tensor] = []
        events: list[Tensor] = []
        for record in self.validation_loader:
            values = move_record(record, self.device)
            output = self.forward_record(values)
            losses = composite_objective(
                output,
                values["duration"],
                values["event"],
                values["gsva"],
                unwrap(self.model).cross_attention.edge_strength,
                self.weights,
                self.spec.loss.beta_end,
            )
            batch_size = values["event"].shape[0]
            accumulator.update(
                batch_size,
                (
                    losses.total,
                    losses.prediction,
                    losses.pathway,
                    losses.rbp,
                    losses.cib,
                    losses.mmd,
                ),
            )
            risks.append(output.risk.cpu())
            durations.append(values["duration"].cpu())
            events.append(values["event"].cpu())
        averages = accumulator.averages()
        c_index = concordance_index(torch.cat(risks), torch.cat(durations), torch.cat(events))
        return EpochResult(*averages, c_index, accumulator.examples)

    def fit(self, seed: int, destination: Path) -> list[tuple[EpochResult, EpochResult]]:
        history: list[tuple[EpochResult, EpochResult]] = []
        best = float("-inf")
        for epoch in range(self.spec.train.epochs):
            training = self.train_epoch(epoch)
            validation = self.validate()
            history.append((training, validation))
            LOGGER.info(
                "seed=%d epoch=%d train_loss=%.6f val_loss=%.6f val_c_index=%.6f",
                seed,
                epoch,
                training.loss,
                validation.loss,
                validation.c_index,
            )
            if validation.c_index > best:
                best = validation.c_index
                save_checkpoint(
                    destination,
                    unwrap(self.model),
                    self.optimizer,
                    self.scheduler,
                    self.scaler,
                    CheckpointState(epoch, self.global_step, seed, best),
                )
        return history
