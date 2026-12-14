"""Check weekly benchmark semantics using small in-memory purchase records.

Run from the project root with:
    python -m unittest discover -s tests -p test_benchmark.py
"""

import unittest

import pandas as pd

from scripts.build_benchmark import build_weekly_tables


class WeeklyBenchmarkTests(unittest.TestCase):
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
        self.users = pd.DataFrame({"user_id": ["u1", "u2", "idle"]})
        self.catalog = pd.DataFrame({"item_id": ["A", "B", "C"]})
        self.events = pd.DataFrame(
            [
                # This earlier record must not enter the observation history.
                ("u1", "PRE_HISTORY", "2020-01-05"),
                ("u1", "A", "2020-01-06"),
                ("u1", "A", "2020-01-12"),
                ("u1", "B", "2020-01-13"),
                ("u1", "C", "2020-01-26"),
                # Duplicate rows count as records, but targets are unique items.
                ("u1", "A", "2020-01-27"),
                ("u1", "A", "2020-01-27"),
                ("u1", "A", "2020-01-28"),
                ("u1", "X", "2020-02-02"),
                # Purchases exactly on weekly boundaries start the next target.
                ("u1", "B", "2020-02-03"),
                ("u1", "B", "2020-02-09"),
                ("u1", "C", "2020-02-10"),
                ("u1", "D", "2020-02-16"),
                ("u1", "A", "2020-02-17"),
                ("u1", "B", "2020-02-23"),
                # The exclusive test endpoint is outside every target window.
                ("u1", "AFTER_TEST", "2020-02-24"),
                ("u2", "B", "2020-01-20"),
                ("u2", "X", "2020-02-03"),
                ("u2", "B", "2020-02-10"),
            ],
            columns=["user_id", "item_id", "event_date"],
        )
        self.events["event_date"] = pd.to_datetime(self.events["event_date"])

    def build(self, events=None, users=None, catalog=None, config=None):
        return build_weekly_tables(
            self.events if events is None else events,
            self.users if users is None else users,
            self.catalog if catalog is None else catalog,
            self.config if config is None else config,
        )

    @staticmethod
    def targets_for(targets, request_id):
        return set(targets.loc[targets["request_id"].eq(request_id), "item_id"])

    def test_requests_cover_every_cohort_user_and_week(self):
        requests, targets, summary = self.build()
        weeks = [
            ("2020-01-27", "B"),
            ("2020-02-03", "B"),
            ("2020-02-10", "C"),
            ("2020-02-17", "D"),
        ]
        expected = {
            (f"{user}:{week}", user, pd.Timestamp(week), split)
            for user in ["u1", "u2", "idle"]
            for week, split in weeks
        }
        actual = set(
            requests[["request_id", "user_id", "week_start", "split"]]
            .itertuples(index=False, name=None)
        )

        self.assertEqual(len(requests), 12)
        self.assertEqual(actual, expected)
        self.assertTrue(requests["request_id"].is_unique)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(requests["week_start"]))
        self.assertTrue(summary["request_id"].is_unique)
        self.assertEqual(set(summary["request_id"]), set(requests["request_id"]))
        self.assertTrue(set(targets["request_id"]).issubset(set(requests["request_id"])))

    def test_targets_use_inclusive_start_and_exclusive_end(self):
        _, targets, _ = self.build()
        expected = {
            "u1:2020-01-27": {"A", "X"},
            "u1:2020-02-03": {"B"},
            "u1:2020-02-10": {"C", "D"},
            "u1:2020-02-17": {"A", "B"},
        }
        for request_id, items in expected.items():
            with self.subTest(request_id=request_id):
                self.assertEqual(self.targets_for(targets, request_id), items)

        self.assertNotIn("AFTER_TEST", set(targets["item_id"]))
        self.assertNotIn("PRE_HISTORY", set(targets["item_id"]))

    def test_weekly_targets_deduplicate_repeats_without_suppressing_them(self):
        _, targets, summary = self.build()
        self.assertFalse(targets.duplicated(["request_id", "item_id"]).any())
        self.assertEqual(len(targets), 9)

        # A was purchased before the request and on three records in its week.
        # It must appear exactly once as a legitimate repeat-purchase target.
        repeat = targets.loc[
            targets["request_id"].eq("u1:2020-01-27")
            & targets["item_id"].eq("A")
        ]
        self.assertEqual(len(repeat), 1)
        self.assertEqual(
            summary.set_index("request_id").loc["u1:2020-01-27", "target_count"],
            2,
        )

    def test_out_of_catalog_targets_remain_visible(self):
        _, targets, summary = self.build()
        marked = targets.loc[targets["request_id"].eq("u1:2020-01-27")]
        eligibility = marked.set_index("item_id")["is_catalog_eligible"].to_dict()
        self.assertEqual(eligibility, {"A": True, "X": False})

        counts = summary.set_index("request_id")
        self.assertEqual(counts.loc["u1:2020-01-27", "target_count"], 2)
        self.assertEqual(counts.loc["u1:2020-01-27", "eligible_target_count"], 1)
        self.assertEqual(counts.loc["u2:2020-02-03", "target_count"], 1)
        self.assertEqual(counts.loc["u2:2020-02-03", "eligible_target_count"], 0)
        self.assertTrue(counts.loc["u2:2020-02-03", "has_future_purchase"])
        self.assertFalse(counts.loc["u2:2020-02-03", "has_eligible_target"])

    def test_history_counts_records_items_and_days_before_request(self):
        _, _, summary = self.build()
        counts = summary.set_index("request_id")
        columns = [
            "history_purchase_records",
            "history_unique_items",
            "history_active_days",
        ]

        # Jan 6 is included; Jan 5 and the request day's purchases are excluded.
        self.assertEqual(
            counts.loc["u1:2020-01-27", columns].tolist(), [4, 3, 4]
        )
        # Duplicate Jan 27 records increase purchase count, not item/day counts.
        self.assertEqual(
            counts.loc["u1:2020-02-03", columns].tolist(), [8, 4, 7]
        )
        self.assertEqual(
            counts.loc["u1:2020-02-10", columns].tolist(), [10, 4, 9]
        )
        self.assertEqual(
            counts.loc["u1:2020-02-17", columns].tolist(), [12, 5, 11]
        )

    def test_zero_target_and_zero_event_users_remain_in_requests(self):
        requests, targets, summary = self.build()
        counts = summary.set_index("request_id")
        self.assertEqual(counts.loc["u2:2020-01-27", "target_count"], 0)
        self.assertEqual(counts.loc["u2:2020-01-27", "eligible_target_count"], 0)
        self.assertEqual(counts.loc["u2:2020-01-27", "history_purchase_records"], 1)
        self.assertFalse(counts.loc["u2:2020-01-27", "has_future_purchase"])
        self.assertFalse(counts.loc["u2:2020-01-27", "has_eligible_target"])

        idle_ids = set(requests.loc[requests["user_id"].eq("idle"), "request_id"])
        idle_summary = summary.loc[summary["request_id"].isin(idle_ids)]
        numeric_columns = [
            "history_purchase_records", "history_unique_items", "history_active_days",
            "target_count", "eligible_target_count",
            "has_future_purchase", "has_eligible_target",
        ]
        self.assertEqual(len(idle_summary), 4)
        self.assertFalse(targets["request_id"].isin(idle_ids).any())
        self.assertFalse(idle_summary[numeric_columns].isna().any().any())
        self.assertTrue(idle_summary[numeric_columns].eq(0).all().all())

    def test_empty_events_still_generate_all_requests_with_zero_counts(self):
        requests, targets, summary = self.build(events=self.events.iloc[:0].copy())
        self.assertEqual(len(requests), 12)
        self.assertTrue(targets.empty)
        self.assertTrue(
            {"request_id", "item_id", "is_catalog_eligible"}.issubset(targets.columns)
        )
        self.assertEqual(len(summary), 12)
        numeric_columns = [
            "history_purchase_records", "history_unique_items", "history_active_days",
            "target_count", "eligible_target_count",
            "has_future_purchase", "has_eligible_target",
        ]
        self.assertFalse(summary[numeric_columns].isna().any().any())
        self.assertTrue(summary[numeric_columns].eq(0).all().all())

    def test_future_changes_do_not_change_earlier_history(self):
        _, _, before = self.build()
        changed = self.events.copy()
        future = changed["event_date"].ge(pd.Timestamp("2020-01-27"))
        changed.loc[future, "item_id"] = "CHANGED_FUTURE_ITEM"
        changed = pd.concat([
            changed,
            pd.DataFrame({
                "user_id": ["u1"],
                "item_id": ["EXTRA_FUTURE_ITEM"],
                "event_date": [pd.Timestamp("2020-01-28")],
            }),
        ], ignore_index=True)
        _, _, after = self.build(events=changed)

        first_ids = {f"{user}:2020-01-27" for user in ["u1", "u2", "idle"]}
        history_columns = [
            "history_purchase_records",
            "history_unique_items",
            "history_active_days",
        ]
        original = before.set_index("request_id").loc[sorted(first_ids), history_columns]
        modified = after.set_index("request_id").loc[sorted(first_ids), history_columns]
        pd.testing.assert_frame_equal(original, modified)

    def test_shuffling_inputs_produces_identical_tables(self):
        original = self.build()
        shuffled = self.build(
            events=self.events.sample(frac=1, random_state=11).reset_index(drop=True),
            users=self.users.sample(frac=1, random_state=12).reset_index(drop=True),
            catalog=self.catalog.sample(frac=1, random_state=13).reset_index(drop=True),
        )
        for name, expected, actual in zip(
            ["requests", "targets", "summary"], original, shuffled
        ):
            with self.subTest(table=name):
                pd.testing.assert_frame_equal(expected, actual)

    def test_events_outside_explicit_cohort_do_not_change_tables(self):
        original = self.build()
        wider_events = pd.concat([
            self.events,
            pd.DataFrame({
                "user_id": ["outside", "outside"],
                "item_id": ["A", "B"],
                "event_date": pd.to_datetime(["2020-01-20", "2020-01-27"]),
            }),
        ], ignore_index=True)
        expanded = self.build(events=wider_events)
        for name, expected, actual in zip(
            ["requests", "targets", "summary"], original, expanded
        ):
            with self.subTest(table=name):
                pd.testing.assert_frame_equal(expected, actual)

    def test_invalid_split_dates_and_durations_are_rejected(self):
        invalid_overrides = [
            {"history_start": "not-a-date"},
            {"history_start": "2020-01-20"},
            {"retrieval_train_start": "2020-01-27"},
            {"ranker_train_end_exclusive": "2020-01-27"},
            {"ranker_train_end_exclusive": "2020-02-11"},
            {"validation_end_exclusive": "2020-02-10"},
            {"test_end_exclusive": "2020-02-16"},
            {"test_end_exclusive": "2020-02-30"},
            {"target_days": 0},
            {"target_days": 6},
        ]
        for overrides in invalid_overrides:
            with self.subTest(overrides=overrides):
                config = dict(self.config, **overrides)
                with self.assertRaises(ValueError):
                    self.build(config=config)

    def test_null_mandatory_event_keys_are_rejected(self):
        for column in ["user_id", "item_id", "event_date"]:
            with self.subTest(column=column):
                events = self.events.copy()
                events.loc[0, column] = None
                with self.assertRaises(ValueError):
                    self.build(events=events)


if __name__ == "__main__":
    unittest.main()
