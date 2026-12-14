"""Test Week 5 orchestration with synthetic caches and temporary benchmarks."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluation.runner import METRIC_COLUMNS, evaluate_recommender, save_results
from retrieval import common
from retrieval.content import ClipFeatures, ContentRetriever
from retrieval.popularity import PopularityRetriever
from scripts.build_benchmark import build_weekly_tables
from scripts import evaluate_content


class ContentEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        root_patch = patch("retrieval.common.PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.data_dir = self.root / "data/processed/debug"
        self.benchmark = self.data_dir / "benchmark"
        self.cache = self.root / "artifacts/debug/clip"
        self.benchmark.mkdir(parents=True)
        self.cache.mkdir(parents=True)
        (self.root / "configs").mkdir()
        self.config = {
            "data_dir": "data/processed/debug", "benchmark_dir": "data/processed/debug/benchmark",
            "history_start": "2020-01-06", "retrieval_train_start": "2020-01-13",
            "retrieval_train_end_exclusive": "2020-01-27", "ranker_train_end_exclusive": "2020-02-10",
            "validation_end_exclusive": "2020-02-17", "test_end_exclusive": "2020-02-24",
            "target_days": 7, "candidate_count": 100, "recommendation_count": 10,
            "repeat_purchases_allowed": True, "sampling_seed": 42,
        }
        self.baselines = {
            "seed": 42, "popularity_windows": [7, 28], "fallback_window_days": 28,
            "category_window_days": 28, "cooccurrence": {"neighbors_per_item": 2},
            "bpr": {"embedding_dim": 4, "batch_size": 4, "epochs": 2, "learning_rate": 0.01,
                    "l2": 0.0001, "seed": 42, "device": "cpu", "num_threads": 1},
            "error_analysis": {"successes": 10, "failures": 10},
        }
        self.settings = {
            "schema_version": 1, "modalities": ["image", "text", "combined"],
            "history_weightings": ["uniform", "recency"], "half_life_days": 14.0,
            "image_weight": 0.5, "fallback_window_days": 28,
            "sparse_history_max_items": 5,
            "hypothesis": "Images may help sparse users; this must be measured on C.",
        }
        records = [("dense", item, f"2020-01-{13 + i:02d}") for i, item in enumerate("ABCDEF")]
        records += [
            ("sparse", "A", "2020-01-19"), ("other", "G", "2020-01-20"),
            ("dense", "B", "2020-01-27"), ("sparse", "A", "2020-02-03"),
            ("dense", "G", "2020-02-10"), ("dense", "X", "2020-02-11"),
            ("sparse", "A", "2020-02-12"), ("other", "G", "2020-02-17"),
        ]
        self.events = pd.DataFrame(records, columns=["user_id", "item_id", "event_date"])
        self.events["event_date"] = pd.to_datetime(self.events["event_date"])
        self.users = pd.DataFrame({"user_id": ["dense", "sparse", "other"]})
        self.catalog = pd.DataFrame({
            "item_id": list("ABCDEFG"), "first_seen_date": pd.to_datetime(["2020-01-01"] * 7),
        })
        self.items = pd.DataFrame({
            "item_id": list("ABCDEFGX"), "category": ["shirts"] * 8,
        })
        self.source_sha = "a" * 64
        preparation = {
            "run": "debug", "sampling_seed": 42,
            "source_files": {"articles.csv": {"sha256": self.source_sha}},
            "dates": {"observation_start": "2020-01-06", "observation_end_exclusive": "2020-02-24",
                      "A_start": "2020-01-13", "A_end_exclusive": "2020-01-27"},
            "counts": {"selected_users": 3, "transaction_rows": len(self.events), "metadata_items": 8},
        }
        self.write_json(self.root / "configs/splits.json", self.config)
        self.write_json(self.root / "configs/baselines.json", self.baselines)
        self.write_json(self.root / "configs/content.json", self.settings)
        self.write_json(self.data_dir / "manifest.json", preparation)
        self.events.to_parquet(self.data_dir / "events.parquet", index=False)
        self.users.to_parquet(self.data_dir / "debug_users.parquet", index=False)
        self.catalog.to_parquet(self.benchmark / "catalog.parquet", index=False)
        self.items.to_parquet(self.data_dir / "items.parquet", index=False)
        self.requests, self.targets, summary = build_weekly_tables(
            self.events, self.users, self.catalog, self.config,
        )
        for name, frame in [("requests", self.requests), ("targets", self.targets), ("request_summary", summary)]:
            frame.to_parquet(self.benchmark / f"{name}.parquet", index=False)
        self.write_json(self.benchmark / "evaluation_manifest.json", {
            "config": self.config, "counts": {"catalog_items": 7},
            "input_fingerprints": {
                "prepared_manifest": common.file_fingerprint(self.data_dir / "manifest.json"),
                "events": common.file_fingerprint(self.data_dir / "events.parquet"),
                "cohort": common.file_fingerprint(self.data_dir / "debug_users.parquet"),
                "catalog": common.file_fingerprint(self.benchmark / "catalog.parquet"),
            },
        })
        self.write_cache()
        self.data = common.load_week4_data()

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def write_cache(self):
        vectors = np.array([
            [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0],
            [0, 1, 1], [1, 0, 1], [1, 0, 0], [0, 1, 0],
        ], dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        image = vectors.copy()
        image[6] = 0  # Catalog G has text but no image.
        arrays = {
            "item_ids.npy": np.array(list("ABCDEFGX")),
            "image_embeddings.npy": image,
            "text_embeddings.npy": np.roll(vectors, 1, axis=1).copy(),
            "image_available.npy": np.array([True] * 6 + [False, True]),
            "text_available.npy": np.ones(8, dtype=bool),
            "image_status.npy": np.array(["ok"] * 6 + ["missing", "ok"]),
        }
        for name, array in arrays.items():
            np.save(self.cache / name, array)
        self.cache_manifest = {
            "schema_version": 1, "complete": True, "mode": "full", "n_items": 8, "embedding_dim": 3,
            "source_articles_sha256": self.source_sha,
            "item_order_sha256": hashlib.sha256("\n".join("ABCDEFGX").encode()).hexdigest(),
            "encoder": {"model_name": "synthetic", "pretrained": "fixture"},
            "packages": {"numpy": np.__version__},
            "counts": {"image_available": 7, "text_available": 8, "missing_images": 1, "unreadable_images": 0},
            "files": {name: common.file_fingerprint(self.cache / name) for name in arrays},
        }
        self.write_json(self.cache / "feature_manifest.json", self.cache_manifest)

    def run_content(self, settings=None):
        with redirect_stdout(io.StringIO()):
            return evaluate_content.run_evaluation(
                self.data, self.settings if settings is None else settings, cache_dir=self.cache,
            )

    def save_week4_reference(self):
        name = "recent_popularity_7d"
        result = evaluate_recommender(
            PopularityRetriever(self.events, self.catalog, self.data["history_start"], window_days=7),
            self.requests, self.targets, self.events, self.catalog,
            history_start=self.data["history_start"], model_name=name,
        )
        result.aggregate["benchmark"] = {
            "provenance": self.data["provenance"], "config": self.config,
            "baselines_config": self.baselines,
            "manifest_fingerprint": self.data["benchmark_manifest_fingerprint"],
        }
        folder = self.data["artifact_dir"] / "baselines/C" / name
        save_results(result, folder)
        manifest = {
            "split": "C", "model_count": 1, "provenance": self.data["provenance"],
            "benchmark_manifest_fingerprint": self.data["benchmark_manifest_fingerprint"],
            "settings": self.baselines,
        }
        self.write_json(folder.parent / "comparison_manifest.json", manifest)
        return result, folder, manifest

    def test_default_cli_writes_six_variants_references_and_consistent_slices(self):
        output = self.data["artifact_dir"] / "content/C"
        calls = []
        real_evaluate = evaluate_content.evaluate_recommender

        def check_hypothesis(*args, **kwargs):
            initial = json.loads((output / "run_manifest.json").read_text())
            self.assertEqual(initial["hypothesis"], self.settings["hypothesis"])
            self.assertFalse(initial["complete"])
            calls.append(kwargs["split"])
            return real_evaluate(*args, **kwargs)

        with patch("sys.argv", ["evaluate_content"]), patch.object(
            evaluate_content, "evaluate_recommender", side_effect=check_hypothesis,
        ), redirect_stdout(io.StringIO()):
            evaluate_content.main()
        report_dir = self.data["report_dir"]
        content = pd.read_csv(report_dir / "week5_content.csv")
        comparison = pd.read_csv(report_dir / "week5_comparison.csv")
        slices = pd.read_csv(report_dir / "week5_history_slices.csv")
        manifest = json.loads((output / "run_manifest.json").read_text())
        names = {f"clip_{modality}_{weight}" for modality in ["image", "text", "combined"] for weight in ["uniform", "recency"]}
        self.assertEqual(set(content["model"]), names)
        self.assertEqual(len(content), 6)
        self.assertEqual(len(comparison), 8)
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["hypothesis"], self.settings["hypothesis"])
        self.assertEqual(set(calls), {"C"})
        self.assertEqual(len(calls), 8)
        self.assertTrue(content["requests"].eq(3).all())
        self.assertTrue(content["eligible_requests"].eq(2).all())
        self.assertTrue(content["catalog_size"].eq(7).all())
        self.assertTrue(content["candidate_budget"].eq(100).all())
        self.assertTrue(content.loc[content["modality"].eq("image"), "usable_content_items"].eq(6).all())
        self.assertTrue(content.loc[content["modality"].isin(["text", "combined"]), "usable_content_items"].eq(7).all())
        self.assertTrue(content.loc[content["modality"].eq("image"), "profile_fallback_requests"].ge(1).all())
        self.assertEqual(manifest["cache"]["n_items"], 8)
        self.assertEqual(manifest["cache"]["catalog_items"], 7)
        expected_c = set(self.requests.loc[self.requests["split"].eq("C"), "request_id"])
        for name in names:
            with self.subTest(model=name):
                per_request = pd.read_parquet(output / name / "per_request.parquet")
                aggregate = json.loads((output / name / "aggregate.json").read_text())
                self.assertEqual(set(per_request["request_id"]), expected_c)
                self.assertTrue(per_request["split"].eq("C").all())
                self.assertEqual(aggregate["content"]["retrieval_stats"]["requests"], 3)
                self.assertEqual(aggregate["counts"]["requests_with_eligible_target"], 2)
                self.assertEqual(aggregate["counts"]["all_target_pairs"], 3)
                self.assertAlmostEqual(aggregate["coverage"]["catalog_target_coverage"], 2 / 3)
        for name, group in slices.groupby("model"):
            with self.subTest(slice_model=name):
                indexed = group.set_index("history_slice")
                self.assertEqual(indexed["requests"].sum(), 3)
                self.assertEqual(indexed.loc["zero_history", "requests"], 0)
                self.assertTrue(pd.isna(indexed.loc["zero_history", "ndcg_at_10"]))
                self.assertEqual(indexed.loc["1_to5", "requests"], 2)
                self.assertEqual(indexed.loc["1_to5", "eligible_requests"], 1)
                self.assertEqual(indexed.loc["6_plus", "eligible_requests"], 1)
        indexed = content.set_index(["modality", "history_weighting"])
        for weight in ["uniform", "recency"]:
            row = indexed.loc[("combined", weight)]
            self.assertAlmostEqual(row["delta_ndcg_at_10_vs_text_same_pool"], row["ndcg_at_10"] - indexed.loc[("text", weight), "ndcg_at_10"])

    def test_valid_saved_baseline_is_recomputed_from_per_request_not_old_csv(self):
        result, folder, _ = self.save_week4_reference()
        self.data["report_dir"].mkdir(parents=True)
        (self.data["report_dir"] / "week4_baselines.csv").write_text(
            "model,ndcg_at_10\nrecent_popularity_7d,123.0\n", encoding="utf-8",
        )
        expected = evaluate_content._expected_requests(self.data, self.requests, self.targets)
        rows, slices, sources, _ = evaluate_content.import_week4_baselines(self.data, expected, sparse_max_items=5)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "imported_week4")
        self.assertAlmostEqual(rows[0]["ndcg_at_10"], result.aggregate["metrics"]["ndcg_at_10"])
        self.assertEqual(rows[0]["timing_origin"], "saved_week4_run")
        self.assertEqual(len(slices), 3)
        self.assertEqual(sources[0]["per_request_fingerprint"], common.file_fingerprint(folder / "per_request.parquet"))

    def test_stale_saved_results_are_omitted_and_fresh_references_are_used(self):
        _, folder, _ = self.save_week4_reference()
        frame = pd.read_parquet(folder / "per_request.parquet")
        frame.loc[0, "eligible_target_count"] += 1
        frame.to_parquet(folder / "per_request.parquet", index=False)
        settings = {**self.settings, "modalities": ["text"], "history_weightings": ["uniform"]}
        content, comparison, _, manifest = self.run_content(settings)
        self.assertEqual(len(content), 1)
        baselines = comparison.loc[comparison["family"].eq("baseline")]
        self.assertEqual(set(baselines["source"]), {"fresh_baseline"})
        self.assertEqual(set(baselines["model"]), {"recent_popularity_7d", "recent_popularity_28d"})
        self.assertTrue(any(note["scope"] == "recent_popularity_7d" for note in manifest["unavailable_baseline_notes"]))

    def test_saved_scope_candidate_budget_and_aggregate_values_must_match(self):
        _, folder, manifest = self.save_week4_reference()
        expected = evaluate_content._expected_requests(self.data, self.requests, self.targets)
        aggregate_path = folder / "aggregate.json"
        original = json.loads(aggregate_path.read_text())
        for mutation in ["provenance", "candidate_count", "aggregate_metric"]:
            with self.subTest(mutation=mutation):
                changed = deepcopy(original)
                if mutation == "provenance":
                    changed["benchmark"]["provenance"]["sampling_seed"] = 99
                elif mutation == "candidate_count":
                    changed["candidate_count"] = 50
                else:
                    changed["metrics"]["ndcg_at_10"] += 0.01
                self.write_json(aggregate_path, changed)
                rows, _, _, notes = evaluate_content.import_week4_baselines(self.data, expected, sparse_max_items=5)
                self.assertEqual(rows, [])
                self.assertTrue(any(note["scope"] == "recent_popularity_7d" for note in notes))
        self.write_json(aggregate_path, original)
        manifest["settings"]["fallback_window_days"] = 7
        self.write_json(folder.parent / "comparison_manifest.json", manifest)
        self.assertEqual(evaluate_content.import_week4_baselines(self.data, expected, sparse_max_items=5)[0], [])

    def test_invalid_settings_and_test_split_are_rejected_before_loading_data(self):
        for key, value in [
            ("schema_version", True), ("modalities", ["audio"]),
            ("modalities", ["image", "image"]), ("history_weightings", []),
            ("image_weight", 0), ("image_weight", 1), ("half_life_days", 0),
            ("fallback_window_days", False), ("sparse_history_max_items", 0),
            ("hypothesis", " "),
        ]:
            with self.subTest(key=key, value=value):
                settings = {**self.settings, key: value}
                with self.assertRaises(ValueError):
                    evaluate_content.validate_content_settings(settings)
        self.write_json(self.root / "configs/content.json", {**self.settings, "image_weight": 1})
        with patch("sys.argv", ["evaluate_content"]), patch.object(common, "load_week4_data") as load:
            with self.assertRaises(ValueError):
                evaluate_content.main()
            load.assert_not_called()
        with patch("sys.argv", ["evaluate_content", "--split", "D"]), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                evaluate_content.main()
        self.assertEqual(error.exception.code, 2)

    def test_invalid_cache_is_rejected_before_executing_requests(self):
        self.write_json(self.cache / "feature_manifest.json", {**self.cache_manifest, "complete": False})
        with patch.object(evaluate_content, "evaluate_recommender") as evaluate:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.run_content()
            evaluate.assert_not_called()
        manifest = json.loads((self.data["artifact_dir"] / "content/C/run_manifest.json").read_text())
        self.assertFalse(manifest["complete"])
        self.assertEqual(manifest["hypothesis"], self.settings["hypothesis"])

    def test_slice_metrics_retain_zero_hits_and_explicit_empty_groups(self):
        frame = pd.DataFrame({
            "history_unique_items": [0, 1, 5, 6], "target_count": [1, 1, 0, 1],
            "eligible_target_count": [1, 1, 0, 1],
            "recall_at_100": [0.0, 1.0, np.nan, 0.0],
            "ndcg_at_10": [0.0, 0.5, np.nan, 0.0],
            "mrr_at_10": [0.0, 1 / 3, np.nan, 0.0],
        })
        rows = pd.DataFrame(evaluate_content.history_slice_rows(frame, "fixture")).set_index("history_slice")
        self.assertEqual(rows.loc["zero_history", "eligible_requests"], 1)
        self.assertEqual(rows.loc["zero_history", "recall_at_100"], 0.0)
        self.assertEqual(rows.loc["1_to5", "requests"], 2)
        self.assertEqual(rows.loc["1_to5", "eligible_requests"], 1)
        self.assertEqual(rows.loc["1_to5", "recall_at_100"], 1.0)
        empty = evaluate_content.history_slice_rows(frame.iloc[:0], "empty")
        self.assertTrue(all(row["requests"] == row["eligible_requests"] == 0 for row in empty))
        self.assertTrue(all(row["ndcg_at_10"] is None for row in empty))

    def test_each_content_model_closes_before_next_and_shared_store_closes(self):
        live = {"active": 0, "max": 0}
        stores = []
        real_from_cache = ClipFeatures.from_cache

        class TrackedRetriever(ContentRetriever):
            def __init__(self, *args, **kwargs):
                if live["active"]:
                    raise AssertionError("Multiple content retrievers were retained")
                super().__init__(*args, **kwargs)
                live["active"] += 1
                live["max"] = max(live["max"], live["active"])

            def close(self):
                was_open = not getattr(self, "_closed", True)
                super().close()
                if was_open:
                    live["active"] -= 1

        def record_store(*args, **kwargs):
            store = real_from_cache(*args, **kwargs)
            stores.append(store)
            return store

        with patch.object(evaluate_content, "ContentRetriever", TrackedRetriever), patch.object(
            ClipFeatures, "from_cache", side_effect=record_store,
        ):
            self.run_content()
        self.assertEqual(live, {"active": 0, "max": 1})
        self.assertEqual(len(stores), 1)
        self.assertTrue(stores[0]._closed)


if __name__ == "__main__":
    unittest.main()
