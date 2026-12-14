"""Evaluate frozen CLIP retrieval variants and matched baselines on C only.

Run after extracting and verifying the full cache:
    python -m scripts.evaluate_content

No model is fitted here. Every variant uses the same frozen catalog,
weekly requests, seven-day targets and candidate budget. The hypothesis
is recorded before measuring results. Saved Week 4 results are reused only
after their provenance, population and per-request metrics are checked.
"""

import argparse
import gc
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from evaluation.runner import METRIC_COLUMNS, evaluate_recommender, save_results
from retrieval import common
from retrieval.content import ClipFeatures, ContentRetriever
from retrieval.popularity import PopularityRetriever


CONTENT_KEYS = {
    "schema_version", "modalities", "history_weightings", "half_life_days",
    "image_weight", "fallback_window_days", "sparse_history_max_items", "hypothesis",
}


def validate_content_settings(settings):
    if not isinstance(settings, dict) or set(settings) != CONTENT_KEYS:
        raise ValueError(f"Content settings must contain exactly: {sorted(CONTENT_KEYS)}")
    if type(settings["schema_version"]) is not int or settings["schema_version"] != 1:
        raise ValueError("Content schema_version must be 1.")
    for key, allowed in [
        ("modalities", {"image", "text", "combined"}),
        ("history_weightings", {"uniform", "recency"}),
    ]:
        values = settings[key]
        if (
            not isinstance(values, list) or not values
            or not all(isinstance(value, str) and value in allowed for value in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"{key} must be a nonempty list of unique values in {sorted(allowed)}.")
    for key in ["fallback_window_days", "sparse_history_max_items"]:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ["half_life_days", "image_weight"]:
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{key} must be a finite number.")
    if settings["half_life_days"] <= 0:
        raise ValueError("half_life_days must be positive.")
    if not 0 < settings["image_weight"] < 1:
        raise ValueError("image_weight must lie strictly between 0 and 1.")
    if not isinstance(settings["hypothesis"], str) or not settings["hypothesis"].strip():
        raise ValueError("Record a nonblank hypothesis before evaluating content features.")
    return settings


def history_slice_rows(per_request, model, *, sparse_max_items=5, source="current_run"):
    """Keep all slice requests; average metrics only over eligible positives."""
    rows = []
    lengths = per_request["history_unique_items"]
    for name, mask in [
        ("zero_history", lengths.eq(0)),
        (f"1_to{sparse_max_items}", lengths.between(1, sparse_max_items)),
        (f"{sparse_max_items + 1}_plus", lengths.gt(sparse_max_items)),
    ]:
        group = per_request.loc[mask]
        eligible = group["eligible_target_count"].gt(0)
        rows.append({
            "model": model, "source": source, "history_slice": name,
            "requests": len(group), "eligible_requests": int(eligible.sum()),
            "requests_without_future_purchase": int(group["target_count"].eq(0).sum()),
            **{
                metric: float(group.loc[eligible, metric].mean()) if eligible.any() else None
                for metric in METRIC_COLUMNS
            },
        })
    return rows


def _comparison_row(name, report, *, family, source, setup_seconds=None, model=None):
    coverage = dict(getattr(model, "catalog_coverage", {}))
    stats = dict(getattr(model, "retrieval_stats", {}))
    requests = report["counts"]["requests"]
    return {
        "model": name, "family": family, "source": source, "split": "C",
        "candidate_budget": report["candidate_count"],
        "catalog_size": report["counts"]["catalog_items"],
        "requests": requests,
        "eligible_requests": report["counts"]["requests_with_eligible_target"],
        **report["metrics"], **report["coverage"],
        "usable_content_items": coverage.get("usable_content_items"),
        "usable_content_fraction": coverage.get("usable_content_fraction"),
        "fallback_requests": stats.get("fallback_requests"),
        "fallback_request_fraction": stats.get("fallback_requests", 0) / requests if model is not None else None,
        "profile_fallback_requests": stats.get("profile_fallback_requests"),
        "catalog_fill_requests": stats.get("catalog_fill_requests"),
        "setup_seconds": setup_seconds,
        **{key: value for key, value in report["runtime"].items() if key != "timing_scope"},
        "timing_origin": "saved_week4_run" if source == "imported_week4" else "current_run",
    }


def _expected_requests(data, requests, targets):
    expected = requests.loc[requests["split"].eq("C"), [
        "request_id", "user_id", "week_start", "split",
    ]].copy()
    if expected.empty or expected["request_id"].duplicated().any():
        raise ValueError("The benchmark must have unique C requests.")
    if targets.duplicated(["request_id", "item_id"]).any():
        raise ValueError("Benchmark targets must contain unique request/item pairs.")
    selected = targets.loc[targets["request_id"].isin(expected["request_id"])].copy()
    selected["eligible"] = selected["item_id"].isin(set(data["catalog"]["item_id"]))
    counts = selected.groupby("request_id").agg(
        target_count=("item_id", "size"), eligible_target_count=("eligible", "sum"),
    )
    expected = expected.merge(counts, on="request_id", how="left", validate="one_to_one")
    expected[["target_count", "eligible_target_count"]] = expected[[
        "target_count", "eligible_target_count",
    ]].fillna(0).astype("int64")
    histories = []
    for cutoff, group in expected.groupby("week_start"):
        prior = data["events"].loc[
            data["events"]["event_date"].ge(data["history_start"])
            & data["events"]["event_date"].lt(cutoff)
        ]
        history = prior.groupby("user_id").agg(
            history_unique_items=("item_id", "nunique"),
        )
        histories.append(group.merge(history, on="user_id", how="left", validate="many_to_one"))
    expected = pd.concat(histories, ignore_index=True)
    expected["history_unique_items"] = expected["history_unique_items"].fillna(0).astype("int64")
    return expected.sort_values("request_id").reset_index(drop=True)


def _checked_saved_requests(frame, expected, aggregate):
    required = set(expected) | set(METRIC_COLUMNS) | {
        "retrieved_target_count_at_100", "returned_candidates",
    }
    if not required.issubset(frame) or frame["request_id"].duplicated().any():
        raise ValueError("Saved per-request schema/IDs are invalid.")
    frame = frame.sort_values("request_id").reset_index(drop=True)
    if len(frame) != len(expected):
        raise ValueError("Saved request population differs.")
    for column in expected:
        actual, wanted = frame[column], expected[column]
        if column == "week_start":
            actual, wanted = pd.to_datetime(actual), pd.to_datetime(wanted)
        if not actual.eq(wanted).all():
            raise ValueError(f"Saved {column} differs from this benchmark.")
    eligible = frame["eligible_target_count"].gt(0)
    if not frame.loc[~eligible, METRIC_COLUMNS].isna().all().all():
        raise ValueError("Saved no-positive requests have nonnull ranking metrics.")
    values = frame.loc[eligible, METRIC_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Saved ranking metrics are invalid.")
    hits = frame["retrieved_target_count_at_100"]
    if hits.isna().any() or not hits.between(0, frame["eligible_target_count"]).all():
        raise ValueError("Saved hit counts are invalid.")
    returned = frame["returned_candidates"]
    if (
        returned.isna().any() or not returned.between(0, aggregate["candidate_count"]).all()
        or not returned.eq(np.floor(returned)).all() or not hits.eq(np.floor(hits)).all()
        or not hits.le(returned.clip(upper=100)).all()
    ):
        raise ValueError("Saved candidate/hit counts are invalid.")
    if eligible.any() and not np.allclose(
        frame.loc[eligible, "recall_at_100"],
        hits.loc[eligible] / frame.loc[eligible, "eligible_target_count"], rtol=0, atol=1e-12,
    ):
        raise ValueError("Saved Recall@100 disagrees with saved hit counts.")
    for metric in METRIC_COLUMNS:
        average = float(frame.loc[eligible, metric].mean()) if eligible.any() else None
        saved = aggregate["metrics"][metric]
        if (average is None) != (saved is None) or (
            average is not None and not np.isclose(average, saved, rtol=0, atol=1e-12)
        ):
            raise ValueError("Saved aggregate metrics disagree with per-request values.")
    expected_counts = {
        "requests": len(expected), "requests_with_eligible_target": int(eligible.sum()),
        "all_target_pairs": int(expected["target_count"].sum()),
        "eligible_target_pairs": int(expected["eligible_target_count"].sum()),
        "retrieved_target_pairs_at_100": int(hits.sum()),
    }
    if any(aggregate["counts"].get(key) != value for key, value in expected_counts.items()):
        raise ValueError("Saved aggregate denominators differ.")
    return frame


def import_week4_baselines(data, expected, *, sparse_max_items):
    """Reuse checked per-model artifacts, never values copied from an old CSV."""
    directory = data["artifact_dir"] / "baselines" / "C"
    path = directory / "comparison_manifest.json"
    rows, slices, sources, notes = [], [], [], []
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            manifest.get("split") != "C" or manifest.get("provenance") != data["provenance"]
            or manifest.get("benchmark_manifest_fingerprint") != data["benchmark_manifest_fingerprint"]
            or manifest.get("settings") != data["baselines"]
        ):
            raise ValueError("Week 4 comparison provenance/settings differ.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return rows, slices, sources, [{"scope": "week4", "reason": str(error)}]

    names = ["random", "global_popularity"] + [
        f"recent_popularity_{days}d" for days in data["baselines"]["popularity_windows"]
    ] + ["category_popularity", "item_cooccurrence", "bpr"]
    for name in names:
        folder = directory / name
        try:
            aggregate = json.loads((folder / "aggregate.json").read_text(encoding="utf-8"))
            benchmark = aggregate["benchmark"]
            if (
                aggregate["model_name"] != name or aggregate["split"] != "C"
                or aggregate["candidate_count"] != data["config"]["candidate_count"]
                or aggregate["counts"]["catalog_items"] != len(data["catalog"])
                or benchmark["provenance"] != data["provenance"]
                or benchmark["config"] != data["config"]
                or benchmark["baselines_config"] != data["baselines"]
                or benchmark["manifest_fingerprint"] != data["benchmark_manifest_fingerprint"]
            ):
                raise ValueError("Saved model scope/configuration differs.")
            if name == "bpr" and common.file_fingerprint(
                data["artifact_dir"] / "bpr" / "checkpoint.pt"
            ) != manifest.get("bpr_checkpoint_fingerprint"):
                raise ValueError("Saved BPR checkpoint fingerprint differs.")
            frame = _checked_saved_requests(
                pd.read_parquet(folder / "per_request.parquet"), expected, aggregate,
            )
            rows.append(_comparison_row(name, aggregate, family="baseline", source="imported_week4"))
            slices.extend(history_slice_rows(
                frame, name, sparse_max_items=sparse_max_items, source="imported_week4",
            ))
            sources.append({
                "model": name, "source": "imported_week4", "result_dir": str(folder),
                "aggregate_fingerprint": common.file_fingerprint(folder / "aggregate.json"),
                "per_request_fingerprint": common.file_fingerprint(folder / "per_request.parquet"),
                "comparison_manifest_fingerprint": common.file_fingerprint(path),
            })
        except (OSError, ValueError, KeyError, TypeError) as error:
            notes.append({"scope": name, "reason": str(error)})
    return rows, slices, sources, notes


def _reference(rows, metric):
    usable = [row for row in rows if row[metric] is not None]
    return min(usable, key=lambda row: (-row[metric], row["model"])) if usable else None


def _delta(value, reference):
    return value - reference if value is not None and reference is not None else None


def _ensure_recent_references(data, settings, requests, targets, output_dir,
                              baseline_rows, slice_rows, baseline_sources):
    for days in [7, 28]:
        name = f"recent_popularity_{days}d"
        if any(row["model"] == name for row in baseline_rows):
            continue
        started = perf_counter()
        model = PopularityRetriever(data["events"], data["catalog"], data["history_start"], window_days=days)
        setup = perf_counter() - started
        result = evaluate_recommender(
            model, requests, targets, data["events"], data["catalog"],
            history_start=data["history_start"], model_name=name, split="C",
            candidate_count=data["config"]["candidate_count"],
        )
        result.aggregate["benchmark"] = {"provenance": data["provenance"], "config": data["config"]}
        save_results(result, output_dir / name)
        baseline_rows.append(_comparison_row(name, result.aggregate, family="baseline", source="fresh_baseline", setup_seconds=setup))
        slice_rows.extend(history_slice_rows(
            result.per_request, name, sparse_max_items=settings["sparse_history_max_items"], source="fresh_baseline",
        ))
        baseline_sources.append({"model": name, "source": "fresh_baseline", "result_dir": str(output_dir / name)})
        del model, result


def run_evaluation(data, settings, *, cache_dir=None, output_dir=None):
    settings = validate_content_settings(settings)
    cache_dir = Path(cache_dir) if cache_dir is not None else data["artifact_dir"] / "clip"
    output_dir = Path(output_dir) if output_dir is not None else data["artifact_dir"] / "content" / "C"
    requests = pd.read_parquet(data["benchmark_dir"] / "requests.parquet")
    targets = pd.read_parquet(data["benchmark_dir"] / "targets.parquet")
    expected = _expected_requests(data, requests, targets)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    report = {
        "schema_version": 1, "complete": False, "split": "C",
        "hypothesis": settings["hypothesis"], "settings": settings,
        "benchmark_provenance": data["provenance"],
        "benchmark_manifest_fingerprint": data["benchmark_manifest_fingerprint"],
        "candidate_budget": data["config"]["candidate_count"],
        "catalog_items": len(data["catalog"]), "requests": len(expected),
        "eligible_requests": int(expected["eligible_target_count"].gt(0).sum()),
        "metric_denominator": "Per model/slice, equal weight per request with at least one eligible target; zero-hit requests remain zero",
        "history_slice_definition": "Overall distinct previously purchased items, independent of modality availability",
        "history_weighting_unit": "Unique user/item/date purchases; same-day repeats contribute once and no within-day ordering is inferred",
        "fallback_policy": f"Distinct-buyer popularity in the previous {settings['fallback_window_days']} days, bounded by history_start",
        "timing_comparison": "Imported Week 4 timings are historical; current content timings include their own implementation/hardware effects",
        "models": [],
    }
    manifest_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    baseline_rows, slice_rows, baseline_sources, notes = import_week4_baselines(
        data, expected, sparse_max_items=settings["sparse_history_max_items"],
    )
    content_rows = []
    source_sha = data["preparation_manifest"]["source_files"]["articles.csv"]["sha256"]
    cache_started = perf_counter()
    with ClipFeatures.from_cache(
        cache_dir, expected_articles_sha256=source_sha,
        expected_item_ids=data["items"]["item_id"], catalog_item_ids=data["catalog"]["item_id"],
    ) as features:
        report["cache_validation_seconds"] = perf_counter() - cache_started
        report["cache"] = features.validation_summary
        report["cache_manifest_fingerprint"] = common.file_fingerprint(cache_dir / "feature_manifest.json")
        # Validate the full cache before executing any requests. Ensure both
        # recent-popularity references exist even if saved Week 4 runs cannot
        # be reused. These references use the same current C benchmark.
        _ensure_recent_references(
            data, settings, requests, targets, output_dir,
            baseline_rows, slice_rows, baseline_sources,
        )
        for modality in settings["modalities"]:
            for weighting in settings["history_weightings"]:
                name = f"clip_{modality}_{weighting}"
                print(f"Evaluating {name} on C...", flush=True)
                started = perf_counter()
                fallback = PopularityRetriever(
                    data["events"], data["catalog"], data["history_start"],
                    window_days=settings["fallback_window_days"],
                )
                model = ContentRetriever(
                    features, data["catalog"], history_start=data["history_start"],
                    modality=modality, history_weighting=weighting,
                    half_life_days=settings["half_life_days"], image_weight=settings["image_weight"],
                    fallback=fallback,
                )
                setup = perf_counter() - started
                try:
                    result = evaluate_recommender(
                        model, requests, targets, data["events"], data["catalog"],
                        history_start=data["history_start"], model_name=name, split="C",
                        candidate_count=data["config"]["candidate_count"],
                    )
                    result.aggregate["benchmark"] = {"provenance": data["provenance"], "config": data["config"]}
                    result.aggregate["content"] = {
                        "modality": modality, "history_weighting": weighting,
                        "settings": settings, "catalog_coverage": dict(model.catalog_coverage),
                        "retrieval_stats": dict(model.retrieval_stats),
                        "cache_manifest_fingerprint": report["cache_manifest_fingerprint"],
                    }
                    save_results(result, output_dir / name)
                    row = _comparison_row(name, result.aggregate, family="content", source="current_run", setup_seconds=setup, model=model)
                    row.update({"modality": modality, "history_weighting": weighting})
                    content_rows.append(row)
                    slice_rows.extend(history_slice_rows(
                        result.per_request, name, sparse_max_items=settings["sparse_history_max_items"],
                    ))
                    report["models"].append({
                        "name": name, "catalog_coverage": dict(model.catalog_coverage),
                        "retrieval_stats": dict(model.retrieval_stats), "result_dir": str(output_dir / name),
                    })
                    del result
                finally:
                    model.close()
                    del model, fallback
                    gc.collect()

    ndcg_reference = _reference(baseline_rows, "ndcg_at_10")
    recall_reference = _reference(baseline_rows, "recall_at_100")
    for row in content_rows:
        row["ndcg_reference_model"] = ndcg_reference["model"] if ndcg_reference else None
        row["recall_reference_model"] = recall_reference["model"] if recall_reference else None
        row["delta_ndcg_at_10_vs_best_baseline"] = _delta(row["ndcg_at_10"], ndcg_reference["ndcg_at_10"] if ndcg_reference else None)
        row["delta_recall_at_100_vs_best_baseline"] = _delta(row["recall_at_100"], recall_reference["recall_at_100"] if recall_reference else None)
        text = next((other for other in content_rows if other["modality"] == "text" and other["history_weighting"] == row["history_weighting"]), None)
        row["delta_ndcg_at_10_vs_text_same_pool"] = _delta(row["ndcg_at_10"], text["ndcg_at_10"]) if row["modality"] == "combined" and text else None
        row["delta_recall_at_100_vs_text_same_pool"] = _delta(row["recall_at_100"], text["recall_at_100"]) if row["modality"] == "combined" and text else None
    content = pd.DataFrame(content_rows)
    comparison = pd.DataFrame(baseline_rows + content_rows)
    slices = pd.DataFrame(slice_rows)
    data["report_dir"].mkdir(parents=True, exist_ok=True)
    for filename, table in [
        ("week5_content.csv", content), ("week5_comparison.csv", comparison),
        ("week5_history_slices.csv", slices),
    ]:
        table.to_csv(data["report_dir"] / filename, index=False)
    report.update({
        "complete": True, "baseline_sources": baseline_sources,
        "unavailable_baseline_notes": notes,
        "references": {
            "ndcg_at_10": ndcg_reference["model"] if ndcg_reference else None,
            "recall_at_100": recall_reference["model"] if recall_reference else None,
            "image_contribution": "Compare each combined variant with text under the same history weighting and fallback policy",
        },
        "report_files": {name: str(data["report_dir"] / name) for name in [
            "week5_content.csv", "week5_comparison.csv", "week5_history_slices.csv",
        ]},
    })
    manifest_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(content[["model", *METRIC_COLUMNS]].to_string(index=False))
    print(f"Saved Week 5 reports: {data['report_dir']}")
    return content, comparison, slices, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/splits.json")
    parser.add_argument("--baselines-config", default="configs/baselines.json")
    parser.add_argument("--content-config", default="configs/content.json")
    parser.add_argument("--cache-dir")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    settings = validate_content_settings(json.loads((
        common.PROJECT_ROOT / args.content_config
    ).read_text(encoding="utf-8")))
    data = common.load_week4_data(args.config, args.baselines_config)
    run_evaluation(
        data, settings,
        cache_dir=common.PROJECT_ROOT / args.cache_dir if args.cache_dir else None,
        output_dir=common.PROJECT_ROOT / args.output_dir if args.output_dir else None,
    )


if __name__ == "__main__":
    main()
