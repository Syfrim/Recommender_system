"""Train the Week 4 BPR baseline on A and save its reproducible artifacts.

Run explicitly from the project root: python -m scripts.train_bpr
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from retrieval.matrix_factorization import train_bpr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/splits.json")
    parser.add_argument("--baselines-config", default="configs/baselines.json")
    args = parser.parse_args()

    from retrieval.common import load_week4_data

    data = load_week4_data(args.config, args.baselines_config)
    checkpoint, training_log = train_bpr(
        data["events"], data["catalog"],
        history_start=data["history_start"],
        train_start=data["train_start"],
        train_end=data["train_end"],
        settings=data["baselines"]["bpr"],
    )
    checkpoint["provenance"] = data["provenance"]
    output_dir = Path(data["artifact_dir"]) / "bpr"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    training_log.to_csv(output_dir / "training_log.csv", index=False)

    def write_json(filename, value):
        (output_dir / filename).write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8",
        )

    write_json("config.json", {"splits": data["config"], "bpr": checkpoint["settings"]})
    write_json("user_mapping.json", {
        user: index for index, user in enumerate(checkpoint["user_ids"])
    })
    write_json("item_mapping.json", {
        item: index for index, item in enumerate(checkpoint["item_ids"])
    })
    with checkpoint_path.open("rb") as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    write_json("training_manifest.json", {
        "schema_version": checkpoint["schema_version"],
        "model_type": checkpoint["model_type"],
        "settings": checkpoint["settings"],
        "cutoffs": checkpoint["cutoffs"],
        "training_counts": checkpoint["training_counts"],
        "data_semantics": checkpoint["data_semantics"],
        "torch_version": checkpoint["torch_version"],
        "provenance": data["provenance"],
        "checkpoint_sha256": checkpoint_sha256,
        "training_seconds": float(training_log["runtime_seconds"].sum()),
        "artifacts": [
            "checkpoint.pt", "config.json", "user_mapping.json", "item_mapping.json",
            "training_log.csv", "training_manifest.json",
        ],
    })
    print(training_log.to_string(index=False))
    print(json.dumps(checkpoint["training_counts"], indent=2))
    print(f"Saved BPR checkpoint: {checkpoint_path.resolve()}")


if __name__ == "__main__":
    main()
