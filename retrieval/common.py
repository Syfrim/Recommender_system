"""Load and validate the frozen Week 4 data without training or evaluating.

Model fitting must use [train_start, train_end). The returned events also
contain later records so request-time aggregates can use strictly prior
history. A model must never fit its parameters on that entire table.
"""

import hashlib
import json
from math import isfinite
from pathlib import Path

import pandas as pd

from scripts.build_benchmark import validate_split_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_fingerprint(path):
    path = Path(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def _positive_int(value, name, *, allow_zero=False):
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} integer.")


def validate_baseline_settings(settings):
    """Reject settings that would silently change or break an experiment."""
    try:
        _positive_int(settings["seed"], "seed", allow_zero=True)
        windows = settings["popularity_windows"]
        if not isinstance(windows, list) or not windows or len(windows) != len(set(windows)):
            raise ValueError("popularity_windows must be a nonempty list of unique day counts.")
        for window in windows:
            _positive_int(window, "popularity window")
        _positive_int(settings["fallback_window_days"], "fallback_window_days")
        _positive_int(settings["category_window_days"], "category_window_days")
        _positive_int(settings["cooccurrence"]["neighbors_per_item"], "neighbors_per_item")
        bpr = settings["bpr"]
        for key in ["embedding_dim", "batch_size", "epochs", "num_threads"]:
            _positive_int(bpr[key], f"bpr.{key}")
        _positive_int(bpr["seed"], "bpr.seed", allow_zero=True)
        if bpr["seed"] >= 2**63:
            raise ValueError("bpr.seed must be in [0, 2**63).")
        for key, allow_zero in [("learning_rate", False), ("l2", True)]:
            value = bpr[key]
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not isfinite(value) or value < 0 or (not allow_zero and value == 0)
            ):
                raise ValueError(f"bpr.{key} must be a finite {'nonnegative' if allow_zero else 'positive'} number.")
        if bpr["device"] != "cpu":
            raise ValueError("The Week 4 BPR implementation is CPU-only; bpr.device must be cpu.")
        for key in ["successes", "failures"]:
            _positive_int(settings["error_analysis"][key], f"error_analysis.{key}")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Incomplete or invalid baseline settings: {error}") from error
    return settings


def _ids(frame, column, name):
    if column not in frame:
        raise ValueError(f"{name} is missing {column}.")
    values = frame[column]
    if values.isna().any() or not values.map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"{name}.{column} must contain nonnull string IDs.")
    values = values.astype("string")
    if values.str.strip().eq("").any():
        raise ValueError(f"{name}.{column} contains blank IDs.")
    return values


def _dates(frame, column, name):
    if column not in frame:
        raise ValueError(f"{name} is missing {column}.")
    values = pd.to_datetime(frame[column], errors="raise")
    if (
        values.isna().any() or values.dt.tz is not None
        or not values.eq(values.dt.normalize()).all()
    ):
        raise ValueError(f"{name}.{column} must contain timezone-naive calendar dates.")
    return values


def load_week4_data(config_path="configs/splits.json", baselines_path="configs/baselines.json"):
    """Load prepared events, metadata and catalog after checking provenance.

    No output directories are created. Candidate budget and model settings
    are excluded from provenance so they can vary without relabeling data.
    """
    config_path = PROJECT_ROOT / config_path
    baselines_path = PROJECT_ROOT / baselines_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    baselines = validate_baseline_settings(json.loads(baselines_path.read_text(encoding="utf-8")))
    bounds = validate_split_config(config)
    _positive_int(config.get("candidate_count"), "candidate_count")
    if config.get("recommendation_count") != 10:
        raise ValueError("The current evaluator uses a top10 recommendation list.")
    _positive_int(config.get("sampling_seed"), "sampling_seed", allow_zero=True)

    data_dir = PROJECT_ROOT / config["data_dir"]
    benchmark_dir = PROJECT_ROOT / config["benchmark_dir"]
    preparation_path = data_dir / "manifest.json"
    evaluation_path = benchmark_dir / "evaluation_manifest.json"
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    manifest = json.loads(evaluation_path.read_text(encoding="utf-8"))
    dataset_keys = [
        "data_dir", "benchmark_dir", "history_start", "retrieval_train_start",
        "retrieval_train_end_exclusive", "ranker_train_end_exclusive",
        "validation_end_exclusive", "test_end_exclusive", "target_days", "sampling_seed",
    ]
    if any(config.get(key) != manifest["config"].get(key) for key in dataset_keys):
        raise ValueError("Benchmark settings changed; regenerate the benchmark.")
    if config["sampling_seed"] != preparation["sampling_seed"]:
        raise ValueError("Sampling seed differs from the prepared cohort.")
    run = preparation["run"]
    if run not in {"debug", "main"}:
        raise ValueError("Prepared run must be debug or main.")
    dates = preparation["dates"]
    observation_start = pd.Timestamp(dates["observation_start"])
    observation_end = pd.Timestamp(dates["observation_end_exclusive"])
    if (
        bounds["history_start"] < observation_start
        or bounds["test_end_exclusive"] > observation_end
        or bounds["retrieval_train_start"] != pd.Timestamp(dates["A_start"])
        or bounds["retrieval_train_end_exclusive"] != pd.Timestamp(dates["A_end_exclusive"])
    ):
        raise ValueError("Split intervals disagree with prepared observation/cohort boundaries.")

    paths = {
        "prepared_manifest": preparation_path,
        "events": data_dir / "events.parquet",
        "cohort": data_dir / f"{run}_users.parquet",
        "catalog": benchmark_dir / "catalog.parquet",
    }
    fingerprints = {name: file_fingerprint(path) for name, path in paths.items()}
    expected = manifest.get("input_fingerprints", {})
    for name, fingerprint in fingerprints.items():
        if fingerprint != expected.get(name):
            raise ValueError(f"{name} fingerprint differs from the frozen benchmark; regenerate it.")

    events = pd.read_parquet(paths["events"])
    cohort = pd.read_parquet(paths["cohort"], columns=["user_id"])
    catalog = pd.read_parquet(paths["catalog"])
    items = pd.read_parquet(data_dir / "items.parquet")
    events["user_id"] = _ids(events, "user_id", "events")
    events["item_id"] = _ids(events, "item_id", "events")
    events["event_date"] = _dates(events, "event_date", "events")
    cohort["user_id"] = _ids(cohort, "user_id", "cohort")
    catalog["item_id"] = _ids(catalog, "item_id", "catalog")
    catalog["first_seen_date"] = _dates(catalog, "first_seen_date", "catalog")
    items["item_id"] = _ids(items, "item_id", "items")
    for name, frame, column in [
        ("cohort", cohort, "user_id"), ("catalog", catalog, "item_id"), ("items", items, "item_id"),
    ]:
        if frame.empty or frame[column].duplicated().any():
            raise ValueError(f"{name} IDs must be nonempty and unique.")
    counts = preparation["counts"]
    if (
        len(cohort) != counts["selected_users"] or len(events) != counts["transaction_rows"]
        or len(items) != counts["metadata_items"]
        or not events["user_id"].isin(cohort["user_id"]).all()
    ):
        raise ValueError("Prepared table counts or cohort membership disagree with the manifest.")
    train_start = bounds["retrieval_train_start"]
    train_end = bounds["retrieval_train_end_exclusive"]
    if not events["event_date"].between(observation_start, observation_end, inclusive="left").all():
        raise ValueError("Prepared events lie outside the recorded observation interval.")
    training_users = set(events.loc[
        events["event_date"].ge(train_start) & events["event_date"].lt(train_end), "user_id",
    ])
    if training_users != set(cohort["user_id"]):
        raise ValueError("The cohort must be selected using purchases in A.")
    if catalog["first_seen_date"].ge(train_end).any():
        raise ValueError("Catalog contains products first observed on/after the A cutoff.")
    if len(catalog) != manifest["counts"]["catalog_items"]:
        raise ValueError("Catalog size disagrees with the benchmark manifest.")
    if not catalog["item_id"].isin(items["item_id"]).all():
        raise ValueError("Some catalog items have no metadata row.")
    if "category" not in items:
        raise ValueError("Item metadata must contain category for the category baseline.")

    provenance = {
        "schema_version": 1,
        "run": run,
        "sampling_seed": config["sampling_seed"],
        "history_start": bounds["history_start"].date().isoformat(),
        "train_start": train_start.date().isoformat(),
        "train_end_exclusive": train_end.date().isoformat(),
        "fingerprints": fingerprints,
    }
    return {
        "config": config, "baselines": baselines, "events": events,
        "catalog": catalog, "items": items, "manifest": manifest,
        "preparation_manifest": preparation, "cohort": cohort,
        "data_dir": data_dir, "benchmark_dir": benchmark_dir,
        "artifact_dir": PROJECT_ROOT / "artifacts" / run,
        "report_dir": PROJECT_ROOT / "reports" / run,
        "history_start": bounds["history_start"],
        "train_start": train_start, "train_end": train_end,
        "provenance": provenance,
        "benchmark_manifest_fingerprint": file_fingerprint(evaluation_path),
    }
