"""Check historical replay boundaries across benchmark building and evaluation.

Fixtures are synthetic, so these tests do not load or evaluate the real D data.
Run with: python -m unittest discover -s tests -p test_temporal_rules.py -v
"""

import unittest

import pandas as pd

from evaluation.runner import evaluate_recommender
from scripts.build_benchmark import build_weekly_tables


class HistoryRecorder:
    """Recommend from history so a leaked event can change actual predictions."""

    def __init__(self, catalog_ids):
        self.catalog_ids = set(catalog_ids)
        self.contexts = {}

    def retrieve(self, user_context, cutoff, k):
        history = user_context["history"]
        self.contexts[user_context["request_id"]] = {
            **user_context,
            "history": history.copy(deep=True),
            "cutoff": pd.Timestamp(cutoff),
        }
        counts = history.groupby("item_id").size()
        pairs = [
            (item_id, float(count))
            for item_id, count in counts.items()
            if item_id in self.catalog_ids
        ]
        return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:k]


class TemporalRuleTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "history_start": "2020-01-06",
            "retrieval_train_start": "2020-01-13",
            "retrieval_train_end_exclusive": "2020-01-27",
            "ranker_train_end_exclusive": "2020-02-10",
            "validation_end_exclusive": "2020-02-17",
            "test_end_exclusive": "2020-02-24",
            "target_days": 7,
        }
        self.users = pd.DataFrame({"user_id": ["u1", "u2", "quiet"]})
        self.catalog = pd.DataFrame({"item_id": ["A", "B", "C"]})
        self.events = pd.DataFrame([
            ("u1", "A", "2020-01-05", 999.0, "PRE_HISTORY"),
            ("u1", "A", "2020-01-06", 1.0, "1"),
            ("u1", "A", "2020-01-26", 2.0, "1"),
            ("u1", "B", "2020-01-27", 10.0, "2"),
            ("u1", "C", "2020-01-27", 20.0, "1"),
            ("u1", "B", "2020-01-28", 11.0, "2"),
            ("u1", "X", "2020-02-02", 12.0, "1"),
            ("u1", "C", "2020-02-03", 21.0, "1"),
            ("u1", "A", "2020-02-09", 3.0, "1"),
            ("u1", "B", "2020-02-10", 13.0, "2"),
            ("u1", "C", "2020-02-17", 22.0, "2"),
            ("u1", "A", "2020-02-24", 4.0, "2"),
            ("u2", "C", "2020-01-20", 2.0, "2"),
            ("u2", "B", "2020-02-03", 5.0, "2"),
        ], columns=["user_id", "item_id", "event_date", "price", "sales_channel_id"])
        self.events["event_date"] = pd.to_datetime(self.events["event_date"])

    def tables(self, events=None):
        return build_weekly_tables(
            self.events if events is None else events,
            self.users, self.catalog, self.config,
        )

    def run_evaluation(self, events=None, split="B"):
        events = self.events if events is None else events
        requests, targets, _ = self.tables(events)
        model = HistoryRecorder(self.catalog["item_id"])
        result = evaluate_recommender(
            model, requests, targets, events, self.catalog,
            history_start=self.config["history_start"], split=split,
            model_name="temporal_fixture",
        )
        return model, result

    def assert_same_predictions(self, before, after, request_id):
        first = before.recommendations.loc[
            before.recommendations["request_id"].eq(request_id)
        ].reset_index(drop=True)
        second = after.recommendations.loc[
            after.recommendations["request_id"].eq(request_id)
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(first, second)

    def test_benchmark_and_runner_agree_on_history_at_every_request(self):
        _, _, summary = self.tables()
        summary = summary.set_index("request_id")
        for split in ["B", "C", "D"]:
            model, _ = self.run_evaluation(split=split)
            for request_id, context in model.contexts.items():
                with self.subTest(request_id=request_id):
                    for column in [
                        "history_purchase_records", "history_unique_items", "history_active_days",
                    ]:
                        self.assertEqual(context[column], summary.loc[request_id, column])
                    history = context["history"]
                    self.assertTrue(history["event_date"].lt(context["cutoff"]).all())
                    self.assertTrue(history["user_id"].eq(context["user_id"]).all())

    def test_history_start_is_inclusive_and_request_date_is_exclusive(self):
        model, _ = self.run_evaluation()
        history = model.contexts["u1:2020-01-27"]["history"]
        self.assertEqual(history["event_date"].tolist(), [
            pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-26"),
        ])
        self.assertEqual(history["price"].tolist(), [1.0, 2.0])

    def test_request_day_price_channel_and_label_columns_cannot_leak(self):
        original_model, original_result = self.run_evaluation()
        changed = self.events.copy()
        future = changed["event_date"].ge(pd.Timestamp("2020-01-27"))
        changed.loc[future, "price"] = 1_000_000.0
        changed.loc[future, "sales_channel_id"] = "FUTURE_CHANNEL"
        # Even accidentally joined evaluation labels must not enter context.
        changed["target_count"] = 999
        changed["is_catalog_eligible"] = True
        changed["has_future_purchase"] = True
        modified_model, modified_result = self.run_evaluation(changed)
        request_id = "u1:2020-01-27"
        pd.testing.assert_frame_equal(
            original_model.contexts[request_id]["history"],
            modified_model.contexts[request_id]["history"],
        )
        for context in modified_model.contexts.values():
            for column in ["target_count", "is_catalog_eligible", "has_future_purchase"]:
                self.assertNotIn(column, context)
                self.assertNotIn(column, context["history"].columns)
        self.assert_same_predictions(original_result, modified_result, request_id)

    def test_future_purchase_updates_next_history_but_not_previous_request(self):
        original_model, original_result = self.run_evaluation()
        changed = pd.concat([
            self.events,
            pd.DataFrame([{
                "user_id": "u1", "item_id": "C",
                "event_date": pd.Timestamp("2020-01-29"),
                "price": 30.0, "sales_channel_id": "1",
            }]),
        ], ignore_index=True)
        modified_model, modified_result = self.run_evaluation(changed)
        first, next_week = "u1:2020-01-27", "u1:2020-02-03"
        pd.testing.assert_frame_equal(
            original_model.contexts[first]["history"],
            modified_model.contexts[first]["history"],
        )
        self.assert_same_predictions(original_result, modified_result, first)
        self.assertEqual(
            modified_model.contexts[next_week]["history_purchase_records"],
            original_model.contexts[next_week]["history_purchase_records"] + 1,
        )
        old_count = original_model.contexts[next_week]["history"]["item_id"].eq("C").sum()
        new_count = modified_model.contexts[next_week]["history"]["item_id"].eq("C").sum()
        self.assertEqual(new_count, old_count + 1)

    def test_same_day_reordering_cannot_change_targets_or_request_history(self):
        reordered = self.events.copy()
        same_day = reordered.index[reordered["event_date"].eq(pd.Timestamp("2020-01-27"))]
        reordered.loc[same_day] = self.events.loc[same_day[::-1]].to_numpy()
        _, expected_targets, _ = self.tables()
        _, actual_targets, _ = self.tables(reordered)
        pd.testing.assert_frame_equal(expected_targets, actual_targets)
        original_model, original_result = self.run_evaluation()
        modified_model, modified_result = self.run_evaluation(reordered)
        request_id = "u1:2020-01-27"
        pd.testing.assert_frame_equal(
            original_model.contexts[request_id]["history"],
            modified_model.contexts[request_id]["history"],
        )
        self.assert_same_predictions(original_result, modified_result, request_id)

    def test_ineligible_purchase_enters_later_history_without_changing_catalog(self):
        original_catalog = self.catalog.copy(deep=True)
        _, targets, _ = self.tables()
        marked = targets.loc[
            targets["request_id"].eq("u1:2020-01-27") & targets["item_id"].eq("X")
        ]
        self.assertEqual(len(marked), 1)
        self.assertFalse(marked.iloc[0]["is_catalog_eligible"])
        model, result = self.run_evaluation()
        self.assertNotIn("X", set(model.contexts["u1:2020-01-27"]["history"]["item_id"]))
        self.assertIn("X", set(model.contexts["u1:2020-02-03"]["history"]["item_id"]))
        self.assertTrue(result.recommendations["item_id"].isin(self.catalog["item_id"]).all())
        pd.testing.assert_frame_equal(self.catalog, original_catalog)

    def test_previous_purchase_of_current_target_is_valid_history(self):
        _, targets, _ = self.tables()
        request_id = "u1:2020-02-10"
        model, _ = self.run_evaluation(split="C")
        history = model.contexts[request_id]["history"]
        self.assertEqual(history["item_id"].eq("B").sum(), 2)
        self.assertTrue(history["event_date"].lt(pd.Timestamp("2020-02-10")).all())
        self.assertIn("B", set(targets.loc[targets["request_id"].eq(request_id), "item_id"]))

    def test_purchase_at_week_endpoint_belongs_only_to_next_target_week(self):
        changed = pd.concat([
            self.events,
            pd.DataFrame([{
                "user_id": "u1", "item_id": "NEXT_WEEK_ONLY",
                "event_date": pd.Timestamp("2020-02-03"),
                "price": 8.0, "sales_channel_id": "1",
            }]),
        ], ignore_index=True)
        _, targets, _ = self.tables(changed)
        first = targets.loc[targets["request_id"].eq("u1:2020-01-27"), "item_id"]
        next_week = targets.loc[targets["request_id"].eq("u1:2020-02-03"), "item_id"]
        self.assertNotIn("NEXT_WEEK_ONLY", set(first))
        self.assertIn("NEXT_WEEK_ONLY", set(next_week))
        model, _ = self.run_evaluation(changed)
        self.assertNotIn("NEXT_WEEK_ONLY", set(
            model.contexts["u1:2020-02-03"]["history"]["item_id"]
        ))


if __name__ == "__main__":
    unittest.main()
