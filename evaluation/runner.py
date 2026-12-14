"""Evaluate product retrievers using the frozen weekly benchmark.

A retriever implements ``retrieve(user_context, cutoff, k)`` and returns at
most k (string item_id, finite score) pairs. A callable with that signature
also works. Returned pairs are ordered by descending score, then item ID.
The runner rejects invalid candidates; it never adds targets or fallbacks.

Use evaluate_from_config() with an already fitted retriever. Its weights
must obey the training cutoff: filtering contexts cannot verify model fit
dates. Default evaluation uses C; D is evaluated only if explicitly selected.

Each user_context contains request_id, user_id, history (a DataFrame),
history_purchase_records, history_unique_items and history_active_days.
The returned EvaluationResult exposes per_request, recommendations and
aggregate. For example, after fitting a model on A:

    result = evaluate_from_config(
        fitted_model, model_name="my_model", split="C",
        output_dir="artifacts/debug/evaluation/my_model/C",
    )
    print(result.aggregate["metrics"])

An untrained catalog-order diagnostic is available to check the plumbing:
    python -m evaluation.runner --smoke-test
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import pandas as pd

from evaluation.metrics import ranking_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRIC_COLUMNS = ["recall_at_100", "ndcg_at_10", "mrr_at_10"]
REQUEST_COLUMNS = ["request_id", "user_id", "week_start", "split"]
HISTORY_COLUMNS = [
    "user_id", "item_id", "event_date", "event_type", "price", "sales_channel_id",
]


@dataclass
class EvaluationResult:
    per_request: pd.DataFrame
    recommendations: pd.DataFrame
    aggregate: dict


def _ids(frame, column, name):
    if column not in frame:
        raise ValueError(f"{name} is missing {column}.")
    values = frame[column].astype("string")
    if values.isna().any() or values.str.strip().eq("").any():
        raise ValueError(f"{name}.{column} contains missing or blank IDs.")
    return values


def _dates(frame, column, name):
    if column not in frame:
        raise ValueError(f"{name} is missing {column}.")
    values = pd.to_datetime(frame[column], errors="raise")
    if (
        values.isna().any()
        or values.dt.tz is not None
        or not values.eq(values.dt.normalize()).all()
    ):
        raise ValueError(f"{name}.{column} must contain timezone-naive calendar dates.")
    return values


def _rank_candidates(raw, catalog_ids, k):
    if raw is None:
        raise ValueError("retrieve() must return item/score pairs; use [] for no results.")
    raw = list(raw)
    if len(raw) > k:
        raise ValueError(f"retrieve() returned {len(raw)} candidates, exceeding k={k}.")
    ranked, seen = [], set()
    for pair in raw:
        try:
            item_id, score = pair
        except (TypeError, ValueError) as error:
            raise ValueError("Each candidate must be an (item_id, score) pair.") from error
        if not isinstance(item_id, str) or item_id not in catalog_ids:
            raise ValueError(f"Candidate {item_id!r} is not a string ID in the frozen catalog.")
        if item_id in seen:
            raise ValueError(f"Recommendations contain duplicate item {item_id!r}.")
        try:
            if isinstance(score, (str, bytes, bool)):
                raise ValueError
            score = float(score)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Candidate {item_id!r} must have a numeric score.") from error
        if not isfinite(score):
            raise ValueError(f"Candidate {item_id!r} has a nonfinite score.")
        seen.add(item_id)
        ranked.append((item_id, score))
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))


def evaluate_recommender(
    recommender, requests, targets, events, catalog, *, history_start,
    model_name="recommender", split="C", candidate_count=100,
):
    """Evaluate every request in one split, without training the retriever.

    Main metrics are macro averages over requests with eligible positives.
    Requests without eligible positives have null metrics and remain in
    per_request. Empty candidate lists score zero when positives exist.
    Coverage against all targets includes purchases outside the catalog.

    Contexts contain request/user IDs, a copy of that user's past history,
    and history counts. Neither target sets nor target-derived counts are
    passed to the retriever. Historical purchases are not catalog-filtered.
    """
    started = perf_counter()
    if split not in {"B", "C", "D"}:
        raise ValueError("split must be B, C or D.")
    if type(candidate_count) is not int or candidate_count <= 0:
        raise ValueError("candidate_count must be a positive integer.")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a nonempty string.")
    retrieve = getattr(recommender, "retrieve", recommender)
    if not callable(retrieve):
        raise ValueError("Supply a retriever with retrieve(context, cutoff, k).")

    requests = requests.copy()
    for column in ["request_id", "user_id", "split"]:
        requests[column] = _ids(requests, column, "requests")
    requests["week_start"] = _dates(requests, "week_start", "requests")
    if requests["request_id"].duplicated().any() or requests.duplicated(
        ["user_id", "week_start"]
    ).any():
        raise ValueError("Requests must have unique IDs and unique user/week pairs.")
    if not requests["split"].isin(["B", "C", "D"]).all():
        raise ValueError("Requests contain an unknown split.")
    selected = requests.loc[requests["split"].eq(split), REQUEST_COLUMNS].sort_values(
        ["week_start", "user_id"], ignore_index=True,
    )
    if selected.empty:
        raise ValueError(f"There are no requests in split {split}.")

    catalog_values = _ids(catalog, "item_id", "catalog")
    if catalog_values.empty or catalog_values.duplicated().any():
        raise ValueError("Catalog item IDs must be nonempty and unique.")
    catalog_ids = set(catalog_values)
    if "first_seen_date" in catalog:
        first_seen = _dates(catalog, "first_seen_date", "catalog")
        if first_seen.ge(requests["week_start"].min()).any():
            raise ValueError("The catalog includes items first observed on/after a request.")

    targets = targets.copy()
    for column in ["request_id", "item_id"]:
        targets[column] = _ids(targets, column, "targets")
    if targets.duplicated(["request_id", "item_id"]).any():
        raise ValueError("Targets must contain unique request/item pairs.")
    if not targets["request_id"].isin(requests["request_id"]).all():
        raise ValueError("Targets reference unknown request IDs.")
    eligibility = targets["item_id"].isin(catalog_ids)
    if "is_catalog_eligible" in targets and (
        targets["is_catalog_eligible"].isna().any()
        or not targets["is_catalog_eligible"].eq(eligibility).all()
    ):
        raise ValueError("Target eligibility flags disagree with the frozen catalog.")
    target_sets = {
        request_id: set(group["item_id"])
        for request_id, group in targets.loc[
            targets["request_id"].isin(selected["request_id"])
        ].groupby("request_id")
    }

    events = events.copy()
    for column in ["user_id", "item_id"]:
        events[column] = _ids(events, column, "events")
    events["event_date"] = _dates(events, "event_date", "events")
    events = events[[column for column in HISTORY_COLUMNS if column in events]]
    history_start = pd.Timestamp(history_start)
    if (
        pd.isna(history_start) or history_start.tz is not None
        or history_start != history_start.normalize()
        or history_start > selected["week_start"].min()
    ):
        raise ValueError("history_start must be a calendar date on/before the requests.")
    events = events.loc[
        events["event_date"].ge(history_start)
        & events["user_id"].isin(selected["user_id"])
    ].sort_values(["event_date", "item_id"], kind="stable")
    empty_history = events.iloc[:0].reset_index(drop=True)
    rows, recommendation_rows = [], []

    for cutoff, weekly_requests in selected.groupby("week_start", sort=True):
        histories = {
            user_id: group.reset_index(drop=True)
            for user_id, group in events.loc[
                events["event_date"].lt(cutoff)
            ].groupby("user_id", sort=False)
        }
        for request in weekly_requests.itertuples(index=False):
            history = histories.get(request.user_id, empty_history)
            history_counts = {
                "history_purchase_records": len(history),
                "history_unique_items": int(history["item_id"].nunique()),
                "history_active_days": int(history["event_date"].nunique()),
            }
            context = {
                "request_id": request.request_id,
                "user_id": request.user_id,
                "history": history.copy(deep=True),
                **history_counts,
            }
            retrieval_started = perf_counter()
            raw = retrieve(context, cutoff, candidate_count)
            raw = list(raw) if raw is not None else None
            retrieval_ms = (perf_counter() - retrieval_started) * 1000
            ranked = _rank_candidates(raw, catalog_ids, candidate_count)
            ranked_ids = [item_id for item_id, _ in ranked]

            all_targets = target_sets.get(request.request_id, set())
            eligible_targets = all_targets & catalog_ids
            hits = len(set(ranked_ids[:100]) & all_targets)
            metrics = ranking_metrics(ranked_ids, eligible_targets)
            rows.append({
                "request_id": request.request_id,
                "user_id": request.user_id,
                "week_start": cutoff,
                "split": split,
                **history_counts,
                "target_count": len(all_targets),
                "eligible_target_count": len(eligible_targets),
                "retrieved_target_count_at_100": hits,
                "returned_candidates": len(ranked),
                **(metrics or dict.fromkeys(METRIC_COLUMNS)),
                "all_target_recall_at_100": hits / len(all_targets) if all_targets else None,
                "retrieval_ms": retrieval_ms,
            })
            recommendation_rows.extend({
                "request_id": request.request_id, "item_id": item_id,
                "rank": rank, "score": score, "source": model_name,
            } for rank, (item_id, score) in enumerate(ranked, start=1))

    per_request = pd.DataFrame(rows)
    per_request[METRIC_COLUMNS + ["all_target_recall_at_100"]] = per_request[
        METRIC_COLUMNS + ["all_target_recall_at_100"]
    ].astype("float64")
    recommendations = pd.DataFrame(recommendation_rows, columns=[
        "request_id", "item_id", "rank", "score", "source",
    ])
    eligible_rows = per_request["eligible_target_count"].gt(0)
    positive_rows = per_request["target_count"].gt(0)
    target_count = int(per_request["target_count"].sum())
    eligible_count = int(per_request["eligible_target_count"].sum())
    hit_count = int(per_request["retrieved_target_count_at_100"].sum())
    covered_items = recommendations.loc[recommendations["rank"].le(100), "item_id"]
    aggregate = {
        "model_name": model_name,
        "split": split,
        "candidate_count": candidate_count,
        "counts": {
            "requests": len(per_request),
            "users": int(per_request["user_id"].nunique()),
            "catalog_items": len(catalog_ids),
            "requests_with_eligible_target": int(eligible_rows.sum()),
            "requests_without_future_purchase": int((~positive_rows).sum()),
            "requests_with_only_ineligible_targets": int((positive_rows & ~eligible_rows).sum()),
            "requests_with_empty_recommendations": int(per_request["returned_candidates"].eq(0).sum()),
            "all_target_pairs": target_count,
            "eligible_target_pairs": eligible_count,
            "retrieved_target_pairs_at_100": hit_count,
        },
        "metrics": {
            name: float(per_request.loc[eligible_rows, name].mean())
            if eligible_rows.any() else None
            for name in METRIC_COLUMNS
        },
        "coverage": {
            "catalog_target_coverage": eligible_count / target_count if target_count else None,
            "all_target_recall_at_100_micro": hit_count / target_count if target_count else None,
            "all_target_recall_at_100_macro": float(
                per_request.loc[positive_rows, "all_target_recall_at_100"].mean()
            ) if positive_rows.any() else None,
            "catalog_coverage_at_100": int(covered_items.nunique()) / len(catalog_ids),
            "requests_without_future_purchase_fraction": float((~positive_rows).mean()),
        },
        "metric_definitions": {
            "primary_average": "Equal weight per request with at least one eligible target; zero-hit and empty-output requests count as zero",
            "no_eligible_targets": "Ranking metrics are null; requests remain in counts and per-request output",
            "catalog_target_coverage": "Eligible target pairs / all target pairs",
            "all_target_recall_at_100_micro": "Retrieved target pairs in the first100 / all target pairs, including out-of-catalog purchases",
            "all_target_recall_at_100_macro": "Mean per-request recall over every request with any future purchase",
            "catalog_coverage_at_100": "Distinct items recommended in first100 / full eligible catalog size",
            "ordering": "Descending score, then ascending string item ID",
        },
        "runtime": {
            "evaluation_seconds": perf_counter() - started,
            "retrieval_seconds": float(per_request["retrieval_ms"].sum() / 1000),
            "retrieval_mean_ms": float(per_request["retrieval_ms"].mean()),
            "retrieval_p50_ms": float(per_request["retrieval_ms"].quantile(0.5)),
            "retrieval_p95_ms": float(per_request["retrieval_ms"].quantile(0.95)),
            "timing_scope": "Serial retrieve calls including materializing outputs; context building and validation excluded from retrieval time; file I/O excluded from evaluation time",
        },
    }
    return EvaluationResult(per_request, recommendations, aggregate)


def save_results(result, output_dir):
    """Save model-specific evaluation artifacts without changing the benchmark."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.per_request.to_parquet(output_dir / "per_request.parquet", index=False)
    result.recommendations.to_parquet(output_dir / "recommendations.parquet", index=False)
    (output_dir / "aggregate.json").write_text(
        json.dumps(result.aggregate, indent=2, allow_nan=False), encoding="utf-8",
    )


def evaluate_from_config(
    recommender, *, config_path="configs/splits.json", model_name="recommender",
    split="C", output_dir=None,
):
    """Load prepared artifacts, evaluate one split, and optionally save results."""
    config_path = PROJECT_ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("target_days", 7) != 7 or config.get("recommendation_count", 10) != 10:
        raise ValueError("Current metrics require seven-day targets and a top10 final list.")
    benchmark_dir = PROJECT_ROOT / config["benchmark_dir"]
    manifest_path = benchmark_dir / "evaluation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    date_keys = [
        "data_dir", "benchmark_dir", "history_start", "retrieval_train_start",
        "retrieval_train_end_exclusive", "ranker_train_end_exclusive",
        "validation_end_exclusive", "test_end_exclusive", "target_days", "sampling_seed",
    ]
    if any(config.get(key) != manifest["config"].get(key) for key in date_keys):
        raise ValueError("Benchmark settings changed; rebuild the benchmark before evaluation.")
    preparation = json.loads((
        PROJECT_ROOT / config["data_dir"] / "manifest.json"
    ).read_text(encoding="utf-8"))
    if config.get("sampling_seed") != preparation.get("sampling_seed"):
        raise ValueError("Sampling seed differs from the prepared cohort; regenerate its data and benchmark.")
    catalog = pd.read_parquet(benchmark_dir / "catalog.parquet")
    if catalog["first_seen_date"].ge(pd.Timestamp(
        config["retrieval_train_end_exclusive"]
    )).any():
        raise ValueError("The catalog includes products observed after the training cutoff.")
    result = evaluate_recommender(
        recommender,
        pd.read_parquet(benchmark_dir / "requests.parquet"),
        pd.read_parquet(benchmark_dir / "targets.parquet"),
        pd.read_parquet(PROJECT_ROOT / config["data_dir"] / "events.parquet"),
        catalog,
        history_start=config["history_start"], model_name=model_name, split=split,
        candidate_count=config.get("candidate_count", 100),
    )
    result.aggregate["benchmark"] = {
        "config": config,
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    if output_dir is not None:
        save_results(result, PROJECT_ROOT / output_dir)
    return result


class CatalogOrderDiagnostic:
    """Untrained, alphabetical catalog retrieval for a pipeline smoke test."""

    def __init__(self, item_ids):
        self.item_ids = sorted(item_ids)

    def retrieve(self, user_context, cutoff, k):
        return [(item_id, float(-rank)) for rank, item_id in enumerate(self.item_ids[:k])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/splits.json")
    parser.add_argument("--split", choices=["B", "C", "D"], default="C")
    parser.add_argument("--output-dir")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not args.smoke_test:
        parser.error("Use --smoke-test, or call evaluate_from_config() with your fitted model.")
    config = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    catalog = pd.read_parquet(PROJECT_ROOT / config["benchmark_dir"] / "catalog.parquet")
    diagnostic = CatalogOrderDiagnostic(catalog["item_id"])
    output_dir = args.output_dir or str(
        Path("artifacts") / Path(config["data_dir"]).name
        / "evaluation" / "catalog_order_smoke" / args.split
    )
    print("Smoke test: alphabetical catalog order; no recommendation model is trained.")
    result = evaluate_from_config(
        diagnostic, config_path=args.config, model_name="catalog_order_smoke",
        split=args.split, output_dir=output_dir,
    )
    print(json.dumps({
        "counts": result.aggregate["counts"], "metrics": result.aggregate["metrics"],
    }, indent=2))
    print(f"Saved evaluation results: {(PROJECT_ROOT / output_dir).resolve()}")


if __name__ == "__main__":
    main()
