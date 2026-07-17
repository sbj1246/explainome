from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from explainome_networks.records import AtlasPaths, aligned_frames, clip_psi, log2_tpm1, zscore


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="explainome-prepare")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def source_paths(root: Path) -> AtlasPaths:
    return AtlasPaths(
        expression=root / "expression.tsv",
        splicing=root / "splicing.tsv",
        methylation=root / "methylation.tsv",
        copy_number=root / "copy_number.tsv",
        mutation=root / "mutation.tsv",
        clinical=root / "clinical.tsv",
        gsva=root / "gsva.tsv",
    )


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    args = arguments()
    frames = aligned_frames(source_paths(args.input))
    frames["expression"] = log2_tpm1(frames["expression"])
    frames["splicing"] = clip_psi(frames["splicing"])
    frames["methylation"] = frames["methylation"].clip(0.0, 1.0)
    frames["copy_number"] = zscore(frames["copy_number"])
    frames["mutation"] = frames["mutation"].clip(0.0, 1.0)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, object]] = {}
    for name, frame in frames.items():
        destination = args.output / f"{name}.parquet"
        frame.to_parquet(destination)
        manifest[name] = {
            "file": destination.name,
            "sha256": digest(destination),
            "rows": len(frame),
            "columns": len(frame.columns),
        }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
