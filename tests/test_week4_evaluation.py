"""Exercise Week 4 orchestration only on tiny synthetic temporary datasets.

These tests call CLI main functions under a patched project root. They never
run the user's reserved commands against the H&M data or real model outputs.
"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from evaluation.runner import EvaluationResult, evaluate_recommender
import retrieval.common as common
from scripts.build_benchmark import build_weekly_tables
from scripts import evaluate_baselines, train_bpr


class ReviewFixtureRetriever:
    def retrieve(self, context, cutoff, k):
        # Fixed synthetic predictions: successes have B at rank1; failures
        # have no candidates. No target data is read from the context.
        return [("B", 1.0), ("A", 0.0)][:k] if context["user_id"].startswith("s") else []


class Week4EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.real_bpr = common.PROJECT_ROOT / "artifacts/debug/bpr"
        self.real_before = self.snapshot(self.real_bpr)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.root_patch = patch("retrieval.common.PROJECT_ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.addCleanup(self.assert_real_artifacts_untouched)
        self.data = self.root / "data/processed/debug"
        self.benchmark = self.data / "benchmark"
        self.benchmark.mkdir(parents=True)
        (self.root / "configs").mkdir()
        self.config = {
            "data_dir": "data/processed/debug",
            "benchmark_dir": "data/processed/debug/benchmark",
            "history_start": "2020-01-06",
            "retrieval_train_start": "2020-01-13",
            "retrieval_train_end_exclusive": "2020-01-27",
            "ranker_train_end_exclusive": "2020-02-10",
            "validation_end_exclusive": "2020-02-17",
            "test_end_exclusive": "2020-02-24",
            "target_days": 7, "candidate_count": 100,
            "recommendation_count": 10, "repeat_purchases_allowed": True,
            "sampling_seed": 42,
        }
        self.settings = {
            "seed": 42, "popularity_windows": [7, 28],
            "fallback_window_days": 28, "category_window_days": 28,
            "cooccurrence": {"neighbors_per_item": 2},
            "bpr": {
                "embedding_dim": 4, "batch_size": 4, "epochs": 2,
                "learning_rate": 0.01, "l2": 0.0001,
                "seed": 42, "device": "cpu", "num_threads": 1,
            },
            "error_analysis": {"successes": 10, "failures": 10},
        }
        self.events = pd.DataFrame([
            ("u1", "A", "2020-01-06"),
            ("u2", "C", "2020-01-07"),
            ("u3", "D", "2020-01-08"),
            ("u1", "A", "2020-01-13"),
            ("u1", "B", "2020-01-14"),
            ("u2", "A", "2020-01-13"),
            ("u2", "C", "2020-01-15"),
            ("u3", "D", "2020-01-16"),
            ("u3", "E", "2020-01-17"),
            ("u1", "B", "2020-01-27"),
            ("u2", "C", "2020-02-03"),
            ("u1", "B", "2020-02-10"),
            ("u1", "X", "2020-02-11"),
            ("u2", "C", "2020-02-12"),
            ("u3", "E", "2020-02-17"),
        ], columns=["user_id", "item_id", "event_date"])
        self.events["event_date"] = pd.to_datetime(self.events["event_date"])
        self.events["source_record_number"] = range(1, len(self.events) + 1)
        self.events["source_file"] = "synthetic_transactions.csv"
        self.users = pd.DataFrame({"user_id": ["u1", "u2", "u3"]})
        self.catalog = pd.DataFrame({
            "item_id": list("ABCDE"),
            "first_seen_date": pd.to_datetime(["2020-01-01"] * 5),
        })
        self.items = pd.DataFrame({
            "item_id": list("ABCDEX"),
            "category": ["shirts", "shirts", "shirts", "shoes", "shoes", "shirts"],
            "product_name": [f"Synthetic product {item}" for item in "ABCDEX"],
            "image_path": [f"images/{item}.jpg" for item in "ABCDEX"],
        })
        self.config_path = self.root / "configs/splits.json"
        self.baselines_path = self.root / "configs/baselines.json"
        self.write_json(self.config_path, self.config)
        self.write_json(self.baselines_path, self.settings)
        self.write_json(self.data / "manifest.json", {
            "run": "debug", "sampling_seed": 42,
            "dates": {
                "observation_start": "2020-01-06",
                "observation_end_exclusive": "2020-02-24",
                "A_start": "2020-01-13", "A_end_exclusive": "2020-01-27",
            },
            "counts": {
                "selected_users": 3, "transaction_rows": len(self.events),
                "metadata_items": len(self.items),
            },
        })
        self.events.to_parquet(self.data / "events.parquet", index=False)
        self.users.to_parquet(self.data / "debug_users.parquet", index=False)
        self.items.to_parquet(self.data / "items.parquet", index=False)
        self.catalog.to_parquet(self.benchmark / "catalog.parquet", index=False)
        self.requests, self.targets, summary = build_weekly_tables(
            self.events, self.users, self.catalog, self.config,
        )
        for name, frame in [
            ("requests", self.requests), ("targets", self.targets), ("request_summary", summary),
        ]:
            frame.to_parquet(self.benchmark / f"{name}.parquet", index=False)
        self.write_json(self.benchmark / "evaluation_manifest.json", {
            "config": self.config,
            "counts": {"catalog_items": len(self.catalog)},
            "input_fingerprints": {
                "prepared_manifest": common.file_fingerprint(self.data / "manifest.json"),
                "events": common.file_fingerprint(self.data / "events.parquet"),
                "cohort": common.file_fingerprint(self.data / "debug_users.parquet"),
                "catalog": common.file_fingerprint(self.benchmark / "catalog.parquet"),
            },
        })

    @staticmethod
    def snapshot(directory):
        if not directory.exists():
            return None
        return {
            str(path.relative_to(directory)): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in directory.rglob("*") if path.is_file()
        }

    def assert_real_artifacts_untouched(self):
        self.assertEqual(self.snapshot(self.real_bpr), self.real_before)

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def call_main(self, module):
        arguments = [
            module.__name__, "--config", str(self.config_path),
            "--baselines-config", str(self.baselines_path),
        ]
        with patch("sys.argv", arguments), redirect_stdout(io.StringIO()) as output:
            module.main()
        return output.getvalue()

    def test_both_cli_mains_write_synthetic_training_and_c_only_comparison(self):
        self.call_main(train_bpr)
        trained = self.root / "artifacts/debug/bpr"
        self.assertEqual({path.name for path in trained.iterdir()}, {
            "checkpoint.pt", "config.json", "user_mapping.json", "item_mapping.json",
            "training_log.csv", "training_manifest.json",
        })
        training_manifest = json.loads((trained / "training_manifest.json").read_text())
        self.assertEqual(training_manifest["cutoffs"]["train_end_exclusive"], "2020-01-27")
        self.assertEqual(training_manifest["training_counts"]["raw_A_purchase_records"], 6)
        log = pd.read_csv(trained / "training_log.csv")
        self.assertEqual(log["epoch"].tolist(), [1, 2])
        self.assertTrue(log["mean_loss"].gt(0).all())

        self.call_main(evaluate_baselines)
        output = self.root / "artifacts/debug/baselines/C"
        table = pd.read_csv(self.root / "reports/debug/week4_baselines.csv")
        review = pd.read_csv(
            self.root / "reports/debug/week4_errors.csv", keep_default_na=False,
        )
        report = json.loads((output / "comparison_manifest.json").read_text())
        model_names = {
            "random", "global_popularity", "recent_popularity_7d", "recent_popularity_28d",
            "category_popularity", "item_cooccurrence", "bpr",
        }
        self.assertEqual(set(table["model"]), model_names)
        self.assertEqual(report["model_count"], 7)
        self.assertEqual(report["split"], "C")
        self.assertTrue(table["requests"].eq(3).all())
        self.assertTrue(table["eligible_requests"].eq(2).all())
        self.assertTrue(table["recall_at_100"].eq(1).all())
        self.assertTrue(table["catalog_size"].eq(5).all())
        self.assertTrue(table["candidate_budget"].eq(100).all())
        expected_best = sorted(table.to_dict("records"), key=lambda row: (
            -row["ndcg_at_10"], -row["recall_at_100"], row["model"],
        ))[0]["model"]
        self.assertEqual(report["best_model"], expected_best)

        expected_requests = set(self.requests.loc[self.requests["split"].eq("C"), "request_id"])
        candidates = pd.read_parquet(output / "baseline_candidates.parquet")
        self.assertEqual(len(candidates), 7 * 3 * 5)
        self.assertEqual(set(candidates["model"]), model_names)
        self.assertEqual(set(candidates["request_id"]), expected_requests)
        self.assertFalse(candidates.duplicated(["model", "request_id", "item_id"]).any())
        for name in model_names:
            with self.subTest(model=name):
                per_request = pd.read_parquet(output / name / "per_request.parquet")
                aggregate = json.loads((output / name / "aggregate.json").read_text())
                self.assertEqual(set(per_request["request_id"]), expected_requests)
                self.assertTrue(per_request["split"].eq("C").all())
                self.assertEqual(aggregate["counts"]["requests_with_eligible_target"], 2)
                self.assertEqual(aggregate["counts"]["requests_without_future_purchase"], 1)
                self.assertEqual(aggregate["counts"]["all_target_pairs"], 3)
                self.assertAlmostEqual(aggregate["coverage"]["catalog_target_coverage"], 2 / 3)
                self.assertTrue(per_request.loc[
                    per_request["eligible_target_count"].eq(0), "ndcg_at_10",
                ].isna().all())

        self.assertEqual(len(review), 2)
        self.assertEqual(set(review["outcome"]), {"success"})
        self.assertTrue(review["model"].eq(expected_best).all())
        self.check_review_payloads(review)

    def test_missing_checkpoint_prevents_silently_skipping_bpr(self):
        data = common.load_week4_data(self.config_path, self.baselines_path)
        with self.assertRaisesRegex(FileNotFoundError, "train_bpr"):
            evaluate_baselines.build_baselines(data)
        self.assertFalse((self.root / "artifacts/debug/bpr").exists())

    def test_rerun_archives_manual_notes_and_leaves_unchanged_reviews_alone(self):
        data = common.load_week4_data(self.config_path, self.baselines_path)

        def run_toy():
            with redirect_stdout(io.StringIO()):
                return evaluate_baselines.run_evaluation(
                    data, models={"toy": ReviewFixtureRetriever()},
                )

        run_toy()
        path = data["report_dir"] / "week4_errors.csv"
        edited = pd.read_csv(path, keep_default_na=False)
        self.assertEqual(len(edited), 2)
        edited.loc[0, "review_notes"] = "Manual finding that must survive a rerun"
        edited.loc[0, "failure_category"] = "sparse_history"
        edited.to_csv(path, index=False)
        previous = path.read_bytes()

        _, _, report = run_toy()
        backup_path = Path(report["error_review"]["previous_review_backup"])
        self.assertEqual(backup_path.read_bytes(), previous)
        archived = pd.read_csv(backup_path, keep_default_na=False)
        self.assertEqual(archived.loc[0, "review_notes"], edited.loc[0, "review_notes"])
        self.assertEqual(archived.loc[0, "failure_category"], "sparse_history")
        regenerated = pd.read_csv(path, keep_default_na=False)
        self.assertTrue(regenerated["review_notes"].eq("").all())

        backups = set(data["report_dir"].glob("week4_errors.previous_*.csv"))
        _, _, unchanged = run_toy()
        self.assertIsNone(unchanged["error_review"]["previous_review_backup"])
        self.assertEqual(set(data["report_dir"].glob("week4_errors.previous_*.csv")), backups)

    def review_fixture(self, successes=12, failures=12, *, only_ineligible=False):
        users = [f"s{i:02d}" for i in range(successes)] + [f"f{i:02d}" for i in range(failures)]
        requests = pd.DataFrame({
            "request_id": [f"{user}:2020-02-10" for user in users],
            "user_id": users, "week_start": pd.Timestamp("2020-02-10"), "split": "C",
        })
        targets = pd.DataFrame({
            "request_id": requests["request_id"],
            "item_id": "X" if only_ineligible else "B",
            "is_catalog_eligible": not only_ineligible,
        })
        events = pd.DataFrame({
            "user_id": users, "item_id": "A", "event_date": pd.Timestamp("2020-01-20"),
        })
        result = evaluate_recommender(
            ReviewFixtureRetriever(), requests, targets, events, self.catalog,
            history_start=self.config["history_start"], model_name="review_fixture",
        )
        return result, targets, events

    def make_review(self, result, targets, events):
        return evaluate_baselines.create_error_review(
            result, targets, events, self.items, self.catalog,
            history_start=self.config["history_start"], seed=42, successes=10, failures=10,
        )

    def check_review_payloads(self, review):
        for column in ["failure_category", "explanation", "review_notes"]:
            self.assertTrue(review[column].eq("").all())
        for row in review.itertuples(index=False):
            history = json.loads(row.history_records_json)
            targets = json.loads(row.target_items_json)
            predictions = json.loads(row.top10_items_json)
            self.assertTrue(all(
                pd.Timestamp(self.config["history_start"]) <= pd.Timestamp(item["event_date"])
                < pd.Timestamp(row.week_start) for item in history
            ))
            self.assertTrue(all("product_name" in item and "is_catalog_eligible" in item for item in targets))
            self.assertTrue(all(item["item_id"] in set(self.catalog["item_id"]) for item in predictions))
            self.assertEqual([item["rank"] for item in predictions], list(range(1, len(predictions) + 1)))

    def test_review_queue_selects_ten_successes_and_ten_failures_without_human_judgments(self):
        result, targets, events = self.review_fixture()
        review = self.make_review(result, targets, events)
        self.assertEqual(review["outcome"].value_counts().to_dict(), {"success": 10, "failure": 10})
        self.assertEqual(len(review), 20)
        self.assertTrue(review.loc[review["outcome"].eq("failure"), "suggested_category"].eq("missing_candidate").all())
        self.check_review_payloads(review)

    def test_review_selection_is_stable_after_input_row_shuffling(self):
        result, targets, events = self.review_fixture()
        expected = self.make_review(result, targets, events)
        shuffled = EvaluationResult(
            result.per_request.sample(frac=1, random_state=1),
            result.recommendations.sample(frac=1, random_state=2), result.aggregate,
        )
        actual = self.make_review(
            shuffled, targets.sample(frac=1, random_state=3),
            events.sample(frac=1, random_state=4),
        )
        pd.testing.assert_frame_equal(expected, actual)

    def test_review_smaller_groups_and_no_eligible_targets_preserve_schema(self):
        result, targets, events = self.review_fixture(successes=2, failures=3)
        review = self.make_review(result, targets, events)
        self.assertEqual(review["outcome"].value_counts().to_dict(), {"failure": 3, "success": 2})
        result, targets, events = self.review_fixture(successes=2, failures=3, only_ineligible=True)
        empty = self.make_review(result, targets, events)
        self.assertTrue(empty.empty)
        self.assertEqual(empty.columns.tolist(), evaluate_baselines.REVIEW_COLUMNS)
        self.assertEqual(self.make_review(None, targets, events).columns.tolist(), evaluate_baselines.REVIEW_COLUMNS)


if __name__ == "__main__":
    unittest.main()
