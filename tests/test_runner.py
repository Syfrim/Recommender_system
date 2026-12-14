"""Exercise the offline evaluator with small, hand-checkable recommenders."""

from copy import deepcopy
import json
from math import log2
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from evaluation.runner import evaluate_from_config, evaluate_recommender, save_results


class RecordingRecommender:
    """Return predetermined candidates and record only what the runner supplies."""

    def __init__(self, predictions):
        self.predictions = predictions
        self.calls = []

    def retrieve(self, user_context, cutoff, k):
        self.calls.append((deepcopy(user_context), pd.Timestamp(cutoff), k))
        return list(self.predictions.get(user_context["user_id"], []))


class EvaluationRunnerTests(unittest.TestCase):
    def setUp(self):
        self.history_start = "2020-01-06"
        self.week_start = pd.Timestamp("2020-02-10")
        self.requests = pd.DataFrame([
            ("u1:2020-01-27", "u1", pd.Timestamp("2020-01-27"), "B"),
            ("u1:2020-02-10", "u1", self.week_start, "C"),
            ("u2:2020-02-10", "u2", self.week_start, "C"),
            ("u3:2020-02-10", "u3", self.week_start, "C"),
            ("u4:2020-02-10", "u4", self.week_start, "C"),
            ("u1:2020-02-17", "u1", pd.Timestamp("2020-02-17"), "D"),
        ], columns=["request_id", "user_id", "week_start", "split"])
        self.targets = pd.DataFrame([
            ("u1:2020-01-27", "A", True),
            ("u1:2020-02-10", "C", True),
            ("u2:2020-02-10", "D", True),
            ("u4:2020-02-10", "X", False),
            ("u1:2020-02-17", "D", True),
        ], columns=["request_id", "item_id", "is_catalog_eligible"])
        self.events = pd.DataFrame([
            ("u1", "PRE_HISTORY", "2020-01-05"),
            ("u1", "A", "2020-01-06"),
            ("u1", "A", "2020-01-27"),
            ("u1", "A", "2020-01-27"),
            ("u1", "C", "2020-02-09"),
            ("u1", "C", "2020-02-10"),
            ("u1", "D", "2020-02-17"),
            ("u2", "B", "2020-02-09"),
            ("u4", "A", "2020-01-20"),
            ("u4", "X", "2020-02-10"),
            ("outside", "A", "2020-01-20"),
        ], columns=["user_id", "item_id", "event_date"])
        self.events["event_date"] = pd.to_datetime(self.events["event_date"])
        self.catalog = pd.DataFrame({"item_id": ["A", "B", "C", "D"]})
        # Deliberately unsorted: C becomes the rank-three relevant result.
        self.predictions = {
            "u1": [("C", 1.0), ("A", 3.0), ("B", 2.0)],
            "u2": [("A", 1.0)],  # Eligible target D is never retrieved.
            "u3": [("B", 1.0)],  # No future purchase.
            "u4": [("C", 1.0)],  # Its only target X is outside the catalog.
        }

    def evaluate(self, recommender=None, **overrides):
        inputs = {
            "requests": self.requests,
            "targets": self.targets,
            "events": self.events,
            "catalog": self.catalog,
            "history_start": self.history_start,
            "model_name": "fixture",
        }
        inputs.update(overrides)
        if recommender is None:
            recommender = RecordingRecommender(self.predictions)
        return evaluate_recommender(recommender, **inputs)

    def test_rank_three_metrics_and_zero_hit_macro_denominator(self):
        result = self.evaluate()
        rows = result.per_request.set_index("user_id")
        self.assertAlmostEqual(rows.loc["u1", "recall_at_100"], 1.0)
        self.assertAlmostEqual(rows.loc["u1", "ndcg_at_10"], 0.5)
        self.assertAlmostEqual(rows.loc["u1", "mrr_at_10"], 1 / 3)
        for name in ["recall_at_100", "ndcg_at_10", "mrr_at_10"]:
            self.assertEqual(rows.loc["u2", name], 0.0)

        metrics = result.aggregate["metrics"]
        self.assertAlmostEqual(metrics["recall_at_100"], 0.5)
        self.assertAlmostEqual(metrics["ndcg_at_10"], 0.25)
        self.assertAlmostEqual(metrics["mrr_at_10"], 1 / 6)

    def test_requests_without_eligible_targets_remain_with_nan_metrics(self):
        result = self.evaluate()
        rows = result.per_request.set_index("user_id")
        self.assertEqual(set(rows.index), {"u1", "u2", "u3", "u4"})
        self.assertEqual(rows.loc["u3", "target_count"], 0)
        self.assertEqual(rows.loc["u4", "target_count"], 1)
        self.assertEqual(rows.loc["u4", "eligible_target_count"], 0)
        for user in ["u3", "u4"]:
            for name in ["recall_at_100", "ndcg_at_10", "mrr_at_10"]:
                with self.subTest(user=user, metric=name):
                    self.assertTrue(pd.isna(rows.loc[user, name]))

        counts = result.aggregate["counts"]
        self.assertEqual(counts["requests"], 4)
        self.assertEqual(counts["requests_with_eligible_target"], 2)
        self.assertEqual(counts["requests_without_future_purchase"], 1)
        self.assertEqual(counts["requests_with_only_ineligible_targets"], 1)

    def test_coverage_keeps_out_of_catalog_targets_in_all_target_denominators(self):
        result = self.evaluate()
        coverage = result.aggregate["coverage"]
        self.assertAlmostEqual(coverage["catalog_target_coverage"], 2 / 3)
        self.assertAlmostEqual(coverage["all_target_recall_at_100_micro"], 1 / 3)
        self.assertAlmostEqual(coverage["catalog_coverage_at_100"], 3 / 4)

    def test_ndcg_uses_all_eligible_targets_for_ideal_ranking(self):
        requests = self.requests.loc[self.requests["request_id"].eq("u1:2020-02-10")]
        targets = pd.DataFrame([
            ("u1:2020-02-10", "C", True),
            ("u1:2020-02-10", "D", True),
        ], columns=self.targets.columns)
        result = self.evaluate(requests=requests, targets=targets)
        row = result.per_request.iloc[0]
        self.assertEqual(row["target_count"], 2)
        self.assertEqual(row["eligible_target_count"], 2)
        self.assertEqual(row["retrieved_target_count_at_100"], 1)
        self.assertAlmostEqual(row["recall_at_100"], 0.5)
        self.assertAlmostEqual(row["ndcg_at_10"], 0.5 / (1 + 1 / log2(3)))
        self.assertAlmostEqual(row["mrr_at_10"], 1 / 3)

    def test_recommendations_have_canonical_ranks_scores_and_source(self):
        result = self.evaluate()
        recommendations = result.recommendations
        self.assertEqual(len(recommendations), 6)
        self.assertFalse(recommendations.duplicated(["request_id", "item_id"]).any())
        self.assertEqual(set(recommendations["source"]), {"fixture"})
        first = recommendations.loc[
            recommendations["request_id"].eq("u1:2020-02-10")
        ].sort_values("rank")
        self.assertEqual(first["item_id"].tolist(), ["A", "B", "C"])
        self.assertEqual(first["rank"].tolist(), [1, 2, 3])
        self.assertEqual(first["score"].tolist(), [3.0, 2.0, 1.0])
        rows = result.per_request.set_index("user_id")
        self.assertEqual(rows.loc["u1", "returned_candidates"], 3)
        self.assertEqual(rows.loc["u2", "returned_candidates"], 1)
        self.assertTrue(result.per_request["retrieval_ms"].ge(0).all())

    def test_default_split_calls_only_validation_requests(self):
        recommender = RecordingRecommender(self.predictions)
        result = self.evaluate(recommender)
        self.assertEqual(len(recommender.calls), 4)
        expected_ids = {f"u{i}:2020-02-10" for i in range(1, 5)}
        self.assertEqual(
            {context["request_id"] for context, _, _ in recommender.calls},
            expected_ids,
        )
        self.assertTrue(all(cutoff == self.week_start for _, cutoff, _ in recommender.calls))
        self.assertTrue(all(k == 100 for _, _, k in recommender.calls))
        self.assertEqual(set(result.per_request["split"]), {"C"})

    def test_context_contains_only_user_past_history_and_no_target_information(self):
        recommender = RecordingRecommender(self.predictions)
        self.evaluate(recommender)
        contexts = {context["user_id"]: context for context, _, _ in recommender.calls}
        forbidden = {
            "targets", "target_count", "eligible_target_count", "relevant_items",
            "labels", "is_catalog_eligible", "has_future_purchase", "has_eligible_target",
        }
        for context, cutoff, _ in recommender.calls:
            self.assertTrue(forbidden.isdisjoint(context))
            history = context["history"]
            self.assertTrue(history["user_id"].eq(context["user_id"]).all())
            self.assertTrue(history["event_date"].ge(pd.Timestamp(self.history_start)).all())
            self.assertTrue(history["event_date"].lt(cutoff).all())

        first = contexts["u1"]
        self.assertEqual(first["history_purchase_records"], 4)
        self.assertEqual(first["history_unique_items"], 2)
        self.assertEqual(first["history_active_days"], 3)
        self.assertEqual(first["history"]["item_id"].tolist().count("A"), 3)
        # An earlier purchase of the current target is legitimate history.
        self.assertIn("C", set(first["history"]["item_id"]))
        self.assertEqual(contexts["u3"]["history_purchase_records"], 0)
        self.assertTrue(contexts["u3"]["history"].empty)

    def test_future_event_changes_cannot_change_current_history_context(self):
        original_model = RecordingRecommender(self.predictions)
        original = self.evaluate(original_model)
        changed_events = self.events.copy()
        mask = changed_events["event_date"].ge(self.week_start)
        changed_events.loc[mask, "item_id"] = "FUTURE_CHANGED"
        modified_model = RecordingRecommender(self.predictions)
        modified = self.evaluate(modified_model, events=changed_events)

        before = {context["request_id"]: context for context, _, _ in original_model.calls}
        after = {context["request_id"]: context for context, _, _ in modified_model.calls}
        for request_id in before:
            with self.subTest(request_id=request_id):
                pd.testing.assert_frame_equal(before[request_id]["history"], after[request_id]["history"])
                for name in ["history_purchase_records", "history_unique_items", "history_active_days"]:
                    self.assertEqual(before[request_id][name], after[request_id][name])
        pd.testing.assert_frame_equal(original.recommendations, modified.recommendations)
        pd.testing.assert_frame_equal(
            original.per_request.drop(columns="retrieval_ms"),
            modified.per_request.drop(columns="retrieval_ms"),
        )

    def test_model_history_mutation_cannot_modify_input_events(self):
        class MutatingRecommender:
            def retrieve(self, user_context, cutoff, k):
                user_context["history"].loc[:, "item_id"] = "MUTATED"
                return []

        before = self.events.copy(deep=True)
        self.evaluate(MutatingRecommender())
        pd.testing.assert_frame_equal(self.events, before)

    def test_empty_recommendations_remain_empty_and_count_as_misses(self):
        result = self.evaluate(RecordingRecommender({}))
        self.assertTrue(result.recommendations.empty)
        self.assertTrue(result.per_request["returned_candidates"].eq(0).all())
        self.assertTrue(result.per_request["retrieved_target_count_at_100"].eq(0).all())
        for value in result.aggregate["metrics"].values():
            self.assertEqual(value, 0.0)
        self.assertEqual(result.aggregate["coverage"]["catalog_coverage_at_100"], 0.0)

    def test_score_ties_are_broken_by_item_id(self):
        first = self.evaluate(RecordingRecommender({"u1": [("B", 1.0), ("A", 1.0)]}))
        second = self.evaluate(RecordingRecommender({"u1": [("A", 1.0), ("B", 1.0)]}))
        for result in [first, second]:
            rows = result.recommendations.loc[
                result.recommendations["request_id"].eq("u1:2020-02-10")
            ].sort_values("rank")
            self.assertEqual(rows["item_id"].tolist(), ["A", "B"])
        pd.testing.assert_frame_equal(first.recommendations, second.recommendations)

    def test_invalid_candidate_items_and_scores_are_rejected(self):
        invalid_candidates = {
            "duplicate": [("A", 2.0), ("A", 1.0)],
            "outside_catalog": [("X", 1.0)],
            "nan": [("A", float("nan"))],
            "positive_infinity": [("A", float("inf"))],
            "negative_infinity": [("A", -float("inf"))],
            "nonnumeric_score": [("A", "high")],
            "nonstring_item_id": [(123, 1.0)],
        }
        for name, candidates in invalid_candidates.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    self.evaluate(RecordingRecommender({"u1": candidates}))

    def test_more_than_requested_candidates_is_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate(candidate_count=2)

    def test_rank_eleven_counts_for_recall_but_not_top_ten_metrics(self):
        item_ids = [f"item{i:02d}" for i in range(11)]
        recommender = RecordingRecommender({
            "u1": [(item, float(11 - i)) for i, item in enumerate(item_ids)]
        })
        requests = self.requests.loc[self.requests["request_id"].eq("u1:2020-02-10")]
        targets = pd.DataFrame([
            ("u1:2020-02-10", item_ids[-1], True)
        ], columns=self.targets.columns)
        result = self.evaluate(
            recommender,
            requests=requests,
            targets=targets,
            catalog=pd.DataFrame({"item_id": item_ids}),
        )
        row = result.per_request.iloc[0]
        self.assertEqual(row["recall_at_100"], 1.0)
        self.assertEqual(row["ndcg_at_10"], 0.0)
        self.assertEqual(row["mrr_at_10"], 0.0)

    def test_rank_101_is_excluded_from_recall_and_top100_coverage(self):
        item_ids = [f"item{i:03d}" for i in range(101)]
        requests = self.requests.loc[self.requests["request_id"].eq("u1:2020-02-10")]
        targets = pd.DataFrame([
            ("u1:2020-02-10", item_ids[-1], True)
        ], columns=self.targets.columns)
        result = self.evaluate(
            RecordingRecommender({
                "u1": [(item, float(101 - i)) for i, item in enumerate(item_ids)]
            }),
            requests=requests, targets=targets, candidate_count=101,
            catalog=pd.DataFrame({"item_id": item_ids}),
        )
        self.assertEqual(len(result.recommendations), 101)
        self.assertEqual(result.per_request.iloc[0]["recall_at_100"], 0.0)
        self.assertEqual(result.aggregate["coverage"]["all_target_recall_at_100_micro"], 0.0)
        self.assertAlmostEqual(result.aggregate["coverage"]["catalog_coverage_at_100"], 100 / 101)

    def test_no_eligible_requests_have_null_aggregate_metrics(self):
        requests = self.requests.loc[self.requests["user_id"].isin(["u3", "u4"])]
        targets = self.targets.loc[self.targets["request_id"].isin(requests["request_id"])]
        result = self.evaluate(requests=requests, targets=targets)
        self.assertEqual(result.aggregate["counts"]["requests"], 2)
        self.assertEqual(result.aggregate["counts"]["requests_with_eligible_target"], 0)
        self.assertTrue(all(value is None for value in result.aggregate["metrics"].values()))
        self.assertTrue(
            result.per_request[["recall_at_100", "ndcg_at_10", "mrr_at_10"]]
            .isna().all().all()
        )

    def test_config_seed_must_match_benchmark_and_prepared_cohort_before_parquet_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            benchmark_dir = root / "benchmark"
            data_dir.mkdir()
            benchmark_dir.mkdir()
            config = {
                "data_dir": str(data_dir),
                "benchmark_dir": str(benchmark_dir),
                "history_start": "2020-06-01",
                "retrieval_train_start": "2020-06-29",
                "retrieval_train_end_exclusive": "2020-08-24",
                "ranker_train_end_exclusive": "2020-09-07",
                "validation_end_exclusive": "2020-09-14",
                "test_end_exclusive": "2020-09-21",
                "target_days": 7,
                "candidate_count": 100,
                "recommendation_count": 10,
                "repeat_purchases_allowed": True,
                "sampling_seed": 43,
            }
            config_path = root / "splits.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            (data_dir / "manifest.json").write_text(
                json.dumps({"sampling_seed": 42}), encoding="utf-8"
            )

            for benchmark_seed, message in [
                (42, "Benchmark settings changed"),
                (43, "Sampling seed differs"),
            ]:
                with self.subTest(benchmark_seed=benchmark_seed):
                    benchmark_config = dict(config, sampling_seed=benchmark_seed)
                    (benchmark_dir / "evaluation_manifest.json").write_text(
                        json.dumps({"config": benchmark_config}), encoding="utf-8"
                    )
                    recommender = RecordingRecommender({})
                    # There are deliberately no Parquet files: validation must
                    # reject the provenance mismatch before trying to load them.
                    with self.assertRaisesRegex(ValueError, message):
                        evaluate_from_config(recommender, config_path=config_path)
                    self.assertEqual(recommender.calls, [])

    def test_save_results_round_trips_tables_and_valid_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            for name, requests in [
                ("with_metrics", self.requests),
                ("without_eligible_targets", self.requests.loc[
                    self.requests["user_id"].isin(["u3", "u4"])
                ]),
            ]:
                with self.subTest(case=name):
                    targets = self.targets.loc[
                        self.targets["request_id"].isin(requests["request_id"])
                    ]
                    result = self.evaluate(requests=requests, targets=targets)
                    output = Path(temporary) / name
                    save_results(result, output)
                    pd.testing.assert_frame_equal(
                        pd.read_parquet(output / "per_request.parquet"),
                        result.per_request,
                        check_dtype=False,
                    )
                    pd.testing.assert_frame_equal(
                        pd.read_parquet(output / "recommendations.parquet"),
                        result.recommendations,
                        check_dtype=False,
                    )
                    raw_json = (output / "aggregate.json").read_text(encoding="utf-8")
                    self.assertNotIn("NaN", raw_json)
                    self.assertNotIn("Infinity", raw_json)
                    saved = json.loads(raw_json)
                    self.assertEqual(saved["counts"], result.aggregate["counts"])
                    self.assertEqual(saved["metrics"], result.aggregate["metrics"])


if __name__ == "__main__":
    unittest.main()
