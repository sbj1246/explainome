from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from explainome_networks.components import ExplainOMENetwork
from explainome_networks.experiment_runner import (
    ExperimentResult,
    missing_modality_variants,
    robustness_variants,
    run_catalog,
)
from explainome_networks.priors import build_prior
from explainome_networks.records import AtlasPaths, load_bundle
from explainome_networks.schema import ExperimentSpec


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="explainome-run-experiment")
    parser.add_argument("--identifier", required=True)
    parser.add_argument("--settings", type=Path, default=Path("settings/main.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--splicing-catalog", type=Path, required=True)
    parser.add_argument("--expected-pathways", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", default="clean")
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
    args = arguments()
    spec = ExperimentSpec.load(args.settings)
    prior = build_prior(args.membership, args.edges, args.splicing_catalog)
    bundle = load_bundle(atlas_paths(args.data))
    if args.variant in missing_modality_variants(bundle):
        bundle = missing_modality_variants(bundle)[args.variant]
    elif args.variant in robustness_variants(bundle, 0):
        bundle = robustness_variants(bundle, 0)[args.variant]
    expected_names = [
        line.strip() for line in args.expected_pathways.read_text().splitlines() if line.strip()
    ]
    expected_index = {name: index for index, name in enumerate(prior.pathway_names)}
    expected = torch.tensor([expected_index[name] for name in expected_names], dtype=torch.long)
    widths = (
        bundle.expression.shape[1],
        bundle.splicing.shape[1],
        bundle.methylation.shape[1],
        bundle.copy_number.shape[1],
        bundle.mutation.shape[1],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def factory(_: int) -> ExplainOMENetwork:
        return ExplainOMENetwork(
            widths,
            spec.model.backbone_width,
            spec.model.metabolic_nodes,
            spec.model.pathway_width,
            spec.model.heads,
            spec.model.dropout,
            spec.model.top_k,
            prior,
            spec.model.backbone,
        )

    result: ExperimentResult = run_catalog(
        args.identifier,
        factory,
        bundle,
        expected,
        spec.train.batch_size,
        device,
        args.weights,
    )
    payload = {
        "identifier": result.identifier,
        "metrics": result.metrics,
        "per_seed": result.per_seed,
        "variant": args.variant,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
