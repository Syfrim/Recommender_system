"""Compare every Week 4 baseline on C and prepare a manual error review.

Run after training BPR:
    python -m scripts.evaluate_baselines

This command evaluates C only. Each model uses the frozen catalog and the
same requests, labels and metrics. The source of popularity statistics is
the prepared cohort; historical aggregates may update before each request.
"""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from evaluation.runner import evaluate_recommender, save_results
from retrieval.common import file_fingerprint, load_week4_data
from retrieval.cooccurrence import CooccurrenceRetriever
from retrieval.matrix_factorization import MatrixFactorizationRetriever
from retrieval.popularity import (
    CategoryPopularityRetriever, PopularityRetriever, RandomRetriever,
)


REVIEW_COLUMNS = [
    "model", "outcome", "request_id", "user_id", "week_start",
    "history_purchase_records", "history_unique_items", "target_count",
    "eligible_target_count", "recall_at_100", "ndcg_at_10", "mrr_at_10",
    "suggested_category", "history_records_json", "target_items_json",
    "top10_items_json", "failure_category", "explanation", "review_notes",
]


def build_baselines(data):
    """Construct fresh model instances and measure their setup/load time."""
    settings = data["baselines"]
    checkpoint = data["artifact_dir"] / "bpr" / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing {checkpoint}. Run python -m scripts.train_bpr first."
        )

    def fallback():
        return PopularityRetriever(
            data["events"], data["catalog"], data["history_start"],
            window_days=settings["fallback_window_days"],
        )

    models, setup = {}, {}

    def add(name, factory):
        started = perf_counter()
        models[name] = factory()
        setup[name] = perf_counter() - started

    add("random", lambda: RandomRetriever(data["catalog"], seed=settings["seed"]))
    add("global_popularity", lambda: PopularityRetriever(
        data["events"], data["catalog"], data["history_start"],
    ))
    for days in settings["popularity_windows"]:
        add(f"recent_popularity_{days}d", lambda days=days: PopularityRetriever(
            data["events"], data["catalog"], data["history_start"], window_days=days,
        ))
    add("category_popularity", lambda: CategoryPopularityRetriever(
        data["events"], data["catalog"], data["items"], data["history_start"],
        window_days=settings["category_window_days"], fallback=fallback(),
    ))
    add("item_cooccurrence", lambda: CooccurrenceRetriever(
        data["events"], data["catalog"], train_start=data["train_start"],
        train_end=data["train_end"], fallback=fallback(),
        neighbors_per_item=settings["cooccurrence"]["neighbors_per_item"],
    ))
    add("bpr", lambda: MatrixFactorizationRetriever.from_checkpoint(
        checkpoint, data["catalog"], fallback(),
        expected_provenance=data["provenance"], expected_settings=settings["bpr"],
    ))
    return models, setup


def comparison_row(name, result, setup_seconds=0.0):
    report = result.aggregate
    return {
        "model": name,
        "split": "C",
        "catalog_size": report["counts"]["catalog_items"],
        "candidate_budget": report["candidate_count"],
        "requests": report["counts"]["requests"],
        "eligible_requests": report["counts"]["requests_with_eligible_target"],
        **report["metrics"],
        **report["coverage"],
        "setup_seconds": setup_seconds,
        **{key: value for key, value in report["runtime"].items() if key != "timing_scope"},
    }


def model_order(row):
    """Choose on C NDCG, then Recall, then model name; never consult D."""
    if row["ndcg_at_10"] is None:
        return (float("inf"), float("inf"), row["model"])
    return (-row["ndcg_at_10"], -row["recall_at_100"], row["model"])


def _metadata(items):
    return items.set_index("item_id").to_dict(orient="index")


def _describe_item(item_id, metadata):
    row = metadata.get(item_id, {})
    return {
        "item_id": item_id,
        **{
            key: None if pd.isna(row.get(key)) else str(row[key])
            for key in ["product_name", "description", "category", "image_path"]
        },
    }


def create_error_review(result, targets, events, items, catalog, *, history_start,
                        seed=42, successes=10, failures=10):
    """Select reproducible review examples; leave human judgments blank.

    A success has a relevant top10 item. A failure has eligible positives
    but none in the top10. Up to the requested count is selected per group.
    Historical snippets show the last20 raw records before each request.
    """
    if result is None:
        return pd.DataFrame(columns=REVIEW_COLUMNS)
    metadata = _metadata(items)
    catalog_ids = set(catalog["item_id"])
    history_start = pd.Timestamp(history_start)
    eligible = result.per_request.loc[result.per_request["eligible_target_count"].gt(0)]
    chosen = []
    for outcome, mask, count in [
        ("success", eligible["ndcg_at_10"].gt(0), successes),
        ("failure", eligible["ndcg_at_10"].eq(0), failures),
    ]:
        group = eligible.loc[mask].copy()
        group["selection_hash"] = group["request_id"].map(
            lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()
        )
        for row in group.sort_values(["selection_hash", "request_id"]).head(count).itertuples():
            chosen.append((outcome, row))

    selected_ids = {row.request_id for _, row in chosen}
    selected_recommendations = result.recommendations.loc[
        result.recommendations["request_id"].isin(selected_ids)
    ]
    recommendations_by_request = {
        request_id: group.sort_values("rank")
        for request_id, group in selected_recommendations.groupby("request_id")
    }
    targets_by_request = {
        request_id: sorted(group["item_id"])
        for request_id, group in targets.loc[
            targets["request_id"].isin(selected_ids)
        ].groupby("request_id")
    }
    rows = []
    for outcome, row in chosen:
        predictions = recommendations_by_request.get(
            row.request_id, result.recommendations.iloc[:0],
        )
        ranks = dict(zip(predictions["item_id"], predictions["rank"]))
        history = events.loc[
            events["user_id"].eq(row.user_id)
            & events["event_date"].ge(history_start)
            & events["event_date"].lt(row.week_start)
        ].sort_values(["event_date", "item_id"], ascending=[False, True]).head(20)
        history_payload = []
        for purchase in history.itertuples(index=False):
            entry = {
                **_describe_item(purchase.item_id, metadata),
                "event_date": purchase.event_date.date().isoformat(),
            }
            if hasattr(purchase, "source_record_number"):
                entry["source_record_number"] = int(purchase.source_record_number)
            if hasattr(purchase, "source_file"):
                entry["source_file"] = str(purchase.source_file)
            history_payload.append(entry)
        target_payload = [{
            **_describe_item(item_id, metadata),
            "is_catalog_eligible": item_id in catalog_ids,
            "candidate_rank": int(ranks[item_id]) if item_id in ranks else None,
        } for item_id in targets_by_request.get(row.request_id, [])]
        prediction_payload = [{
            **_describe_item(prediction.item_id, metadata),
            "rank": int(prediction.rank), "score": float(prediction.score),
        } for prediction in predictions.head(10).itertuples(index=False)]
        suggested = "hit_in_top10" if outcome == "success" else (
            "missing_candidate" if row.retrieved_target_count_at_100 == 0
            else "relevant_below_top10"
        )
        rows.append({
            "model": result.aggregate["model_name"], "outcome": outcome,
            "request_id": row.request_id, "user_id": row.user_id,
            "week_start": row.week_start.date().isoformat(),
            "history_purchase_records": row.history_purchase_records,
            "history_unique_items": row.history_unique_items,
            "target_count": row.target_count,
            "eligible_target_count": row.eligible_target_count,
            "recall_at_100": row.recall_at_100,
            "ndcg_at_10": row.ndcg_at_10,
            "mrr_at_10": row.mrr_at_10,
            "suggested_category": suggested,
            "history_records_json": json.dumps(history_payload),
            "target_items_json": json.dumps(target_payload),
            "top10_items_json": json.dumps(prediction_payload),
            "failure_category": "", "explanation": "", "review_notes": "",
        })
    return pd.DataFrame(rows, columns=REVIEW_COLUMNS)


def run_evaluation(data, *, models=None, setup_seconds=None):
    """Run the validation comparison and write bounded-memory model artifacts."""
    if models is None:
        models, setup_seconds = build_baselines(data)
    if not models:
        raise ValueError("At least one baseline is required.")
    setup_seconds = setup_seconds or {}
    requests = pd.read_parquet(data["benchmark_dir"] / "requests.parquet")
    targets = pd.read_parquet(data["benchmark_dir"] / "targets.parquet")
    output_dir = data["artifact_dir"] / "baselines" / "C"
    output_dir.mkdir(parents=True, exist_ok=True)
    data["report_dir"].mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "baseline_candidates.parquet"
    schema = pa.schema([
        ("model", pa.string()), ("request_id", pa.string()), ("item_id", pa.string()),
        ("rank", pa.int64()), ("score", pa.float64()), ("source", pa.string()),
    ])
    rows, best_row, best_result = [], None, None
    # Stream candidates instead of retaining all models' large outputs in RAM.
    with pq.ParquetWriter(combined_path, schema) as writer:
        for name, model in models.items():
            print(f"Evaluating {name} on C...", flush=True)
            result = evaluate_recommender(
                model, requests, targets, data["events"], data["catalog"],
                history_start=data["history_start"], model_name=name, split="C",
                candidate_count=data["config"]["candidate_count"],
            )
            result.aggregate["benchmark"] = {
                "provenance": data["provenance"], "config": data["config"],
                "baselines_config": data["baselines"],
                "manifest_fingerprint": data.get("benchmark_manifest_fingerprint"),
            }
            result.aggregate["model"] = {
                "class": type(model).__name__,
                "training_stats": getattr(model, "training_stats", None),
            }
            save_results(result, output_dir / name)
            candidates = result.recommendations.copy()
            candidates.insert(0, "model", name)
            writer.write_table(pa.Table.from_pandas(candidates, schema=schema, preserve_index=False))
            row = comparison_row(name, result, setup_seconds.get(name, 0.0))
            rows.append(row)
            if row["ndcg_at_10"] is not None and (
                best_row is None or model_order(row) < model_order(best_row)
            ):
                best_row, best_result = row, result

    table = pd.DataFrame(sorted(rows, key=model_order))
    table_path = data["report_dir"] / "week4_baselines.csv"
    table.to_csv(table_path, index=False)
    review_settings = data["baselines"]["error_analysis"]
    review = create_error_review(
        best_result, targets, data["events"], data["items"], data["catalog"],
        history_start=data["history_start"], seed=data["baselines"]["seed"],
        **review_settings,
    )
    review_path = data["report_dir"] / "week4_errors.csv"
    previous_review_backup = None
    if review_path.is_file():
        previous = review_path.read_bytes()
        if previous != review.to_csv(index=False).encode("utf-8"):
            digest = hashlib.sha256(previous).hexdigest()[:12]
            previous_review_backup = review_path.with_name(f"week4_errors.previous_{digest}.csv")
            if not previous_review_backup.exists():
                previous_review_backup.write_bytes(previous)
    review.to_csv(review_path, index=False)
    report = {
        "split": "C", "model_count": len(models),
        "provenance": data["provenance"],
        "benchmark_manifest_fingerprint": data.get("benchmark_manifest_fingerprint"),
        "settings": data["baselines"],
        "best_model": best_row["model"] if best_row is not None else None,
        "selection_rule": "Highest C NDCG@10, then Recall@100, then ascending model name",
        "popularity_scope": "Prepared cohort events strictly before each request",
        "cooccurrence_fit": "A only; fixed similarities with request-time histories",
        "fallback_policy": "Recent popularity; repeats remain eligible",
        "error_review": {
            "requested": review_settings,
            "selected": {key: int(value) for key, value in review["outcome"].value_counts().items()},
            "history_snippet": "Last20 raw purchase records within the configured historical interval",
            "manual_columns": ["failure_category", "explanation", "review_notes"],
            "previous_review_backup": str(previous_review_backup) if previous_review_backup else None,
        },
        "hardware": {
            "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(), "torch_num_threads": torch.get_num_threads(),
        },
        "runtime_scope": "Setup is model construction/checkpoint loading; runner timings exclude setup, training and result file writes",
        "comparison_csv": str(table_path), "manual_review_csv": str(review_path),
        "candidate_file": str(combined_path),
    }
    checkpoint = data["artifact_dir"] / "bpr" / "checkpoint.pt"
    if checkpoint.is_file():
        report["bpr_checkpoint_fingerprint"] = file_fingerprint(checkpoint)
    (output_dir / "comparison_manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8",
    )
    print(table[["model", "recall_at_100", "ndcg_at_10", "mrr_at_10"]].to_string(index=False))
    print(f"Saved comparison: {table_path}")
    print(f"Saved manual review queue: {review_path}")
    return table, review, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/splits.json")
    parser.add_argument("--baselines-config", default="configs/baselines.json")
    args = parser.parse_args()
    data = load_week4_data(args.config, args.baselines_config)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(data["baselines"]["bpr"]["num_threads"])
        run_evaluation(data)
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    main()
