from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from explainome_networks.components import ExplainOMENetwork
from explainome_networks.engine import Trainer
from explainome_networks.priors import build_prior
from explainome_networks.records import (
    AtlasDataset,
    AtlasPaths,
    load_bundle,
    select_bundle,
    stratified_split,
)
from explainome_networks.runtime import seed_worker, set_seed
from explainome_networks.schema import ExperimentSpec


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="explainome-train")
    parser.add_argument("--settings", type=Path, default=Path("settings/main.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--splicing-catalog", type=Path, required=True)
    return parser.parse_args()


def atlas_paths(root: Path) -> AtlasPaths:
    return AtlasPaths(
        expression=root / "expression.parquet",
        splicing=root / "splicing.parquet",
        methylation=root / "methylation.parquet",
        copy_number=root / "copy_number.parquet",
        mutation=root / "mutation.parquet",
        clinical=root / "clinical.parquet",
        gsva=root / "gsva.parquet",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = arguments()
    spec = ExperimentSpec.load(args.settings)
    spec.validate()
    prior = build_prior(args.membership, args.edges, args.splicing_catalog)
    bundle = load_bundle(atlas_paths(args.data))
    train_indices, validation_indices, _ = stratified_split(
        bundle.event,
        (0.7, 0.15, 0.15),
        0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in spec.run.seeds:
        set_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        train_dataset = AtlasDataset(select_bundle(bundle, train_indices))
        validation_dataset = AtlasDataset(select_bundle(bundle, validation_indices))
        train_loader = DataLoader(
            train_dataset,
            batch_size=spec.train.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=generator,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=spec.train.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=generator,
        )
        widths = (
            bundle.expression.shape[1],
            bundle.splicing.shape[1],
            bundle.methylation.shape[1],
            bundle.copy_number.shape[1],
            bundle.mutation.shape[1],
        )
        model = ExplainOMENetwork(
            modality_widths=widths,
            hidden=spec.model.backbone_width,
            metabolic_width=spec.model.metabolic_nodes,
            pathway_width=spec.model.pathway_width,
            heads=spec.model.heads,
            dropout=spec.model.dropout,
            top_k=spec.model.top_k,
            prior=prior,
            backbone_name=spec.model.backbone,
        )
        trainer = Trainer(model, spec, train_loader, validation_loader, device)
        destination = spec.run.output / f"seed_{seed}" / "best.pt"
        trainer.fit(seed, destination)


if __name__ == "__main__":
    main()
