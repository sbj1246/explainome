from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from explainome_networks.commands.train import atlas_paths
from explainome_networks.components import ExplainOMENetwork
from explainome_networks.measures import (
    binary_auc,
    concordance_index,
    false_discovery_rate,
    pathway_recall,
)
from explainome_networks.priors import build_prior
from explainome_networks.records import AtlasDataset, load_bundle
from explainome_networks.runtime import move_record
from explainome_networks.schema import ExperimentSpec


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="explainome-evaluate")
    parser.add_argument("--settings", type=Path, default=Path("settings/main.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--splicing-catalog", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--expected-pathways", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    spec = ExperimentSpec.load(args.settings)
    prior = build_prior(args.membership, args.edges, args.splicing_catalog)
    bundle = load_bundle(atlas_paths(args.data))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    widths = (
        bundle.expression.shape[1],
        bundle.splicing.shape[1],
        bundle.methylation.shape[1],
        bundle.copy_number.shape[1],
        bundle.mutation.shape[1],
    )
    model = ExplainOMENetwork(
        widths,
        spec.model.backbone_width,
        spec.model.metabolic_nodes,
        spec.model.pathway_width,
        spec.model.heads,
        spec.model.dropout,
        spec.model.top_k,
        prior,
        spec.model.backbone,
    ).to(device)
    payload = torch.load(args.weights, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    loader = DataLoader(AtlasDataset(bundle), batch_size=spec.train.batch_size, shuffle=False)
    risks: list[torch.Tensor] = []
    durations: list[torch.Tensor] = []
    events: list[torch.Tensor] = []
    rankings: list[torch.Tensor] = []
    with torch.no_grad():
        for record in loader:
            values = move_record(record, device)
            output = model(
                values["expression"],
                values["splicing"],
                values["methylation"],
                values["copy_number"],
                values["mutation"],
            )
            risks.append(output.risk.cpu())
            durations.append(values["duration"].cpu())
            events.append(values["event"].cpu())
            rankings.append(output.pathway_indices.cpu())
    risk = torch.cat(risks)
    duration = torch.cat(durations)
    event = torch.cat(events)
    ranking = torch.cat(rankings)
    expected_names = [
        line.strip() for line in args.expected_pathways.read_text().splitlines() if line.strip()
    ]
    path_index = {name: index for index, name in enumerate(prior.pathway_names)}
    expected = torch.tensor([path_index[name] for name in expected_names], dtype=torch.long)
    labels = ((duration <= 1826.0) & (event == 1.0)).float()
    report = {
        "c_index": concordance_index(risk, duration, event),
        "five_year_auc": binary_auc(risk, labels),
        "pathway_recall": pathway_recall(ranking, expected),
        "false_discovery_rate": false_discovery_rate(ranking, expected),
        "samples": len(bundle),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
