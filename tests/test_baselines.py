"""Synthetic checks for non-neural retrieval baselines; no dataset loading."""

from math import sqrt
import sys
import unittest

import pandas as pd

from retrieval.cooccurrence import CooccurrenceRetriever
from retrieval.popularity import (
    CategoryPopularityRetriever, PopularityRetriever, RandomRetriever,
    complete_ranking,
)


def purchase_events(records):
    result = pd.DataFrame(records, columns=["user_id", "item_id", "event_date"])
    result["event_date"] = pd.to_datetime(result["event_date"])
    return result


def user_context(records=(), user_id="requester"):
    return {
        "user_id": user_id,
        "request_id": f"{user_id}:2020-01-20",
        "history": purchase_events(records),
    }


class StaticFallback:
    def __init__(self, pairs):
        self.pairs = pairs

    def retrieve(self, context, cutoff, k):
        return list(self.pairs)


class CompleteRankingTests(unittest.TestCase):
    def test_primary_scores_and_ties_precede_unique_fallback_order(self):
        fallback = StaticFallback([
            ("001", 200.0), ("004", 100.0), ("004", 100.0), ("002", 90.0),
        ])
        result = complete_ranking(
            [("003", 0.0), ("001", 0.0)], fallback, {}, "2020-01-20", 4,
        )
        self.assertEqual([item for item, _ in result], ["001", "003", "004", "002"])
        self.assertEqual(result[:2], [("001", 0.0), ("003", 0.0)])
        self.assertLess(result[2][1], 0.0)
        self.assertLess(result[3][1], result[2][1])
        self.assertEqual(result, sorted(result, key=lambda pair: (-pair[1], pair[0])))

    def test_empty_primary_preserves_fallback_scores_and_deduplicates(self):
        result = complete_ranking([], StaticFallback([
            ("002", 2.0), ("001", 2.0), ("001", 1.0), ("003", 0.0),
        ]), {}, "2020-01-20", 3)
        self.assertEqual(result, [("001", 2.0), ("002", 2.0), ("003", 0.0)])

    def test_no_fallback_returns_only_available_primary(self):
        self.assertEqual(
            complete_ranking([("002", 1), ("001", 1)], None, {}, "2020-01-20", 4),
            [("001", 1.0), ("002", 1.0)],
        )
        self.assertEqual(complete_ranking([], None, {}, "2020-01-20", 4), [])
        self.assertEqual(complete_ranking([], None, {}, "2020-01-20", 0), [])

    def test_invalid_primary_scores_and_duplicates_are_rejected(self):
        for primary in [
            [("001", 1.0), ("001", 0.0)],
            [("001", float("nan"))],
            [("001", float("inf"))],
            [("001", True)],
            [(1, 0.0)],
        ]:
            with self.subTest(primary=primary), self.assertRaises(ValueError):
                complete_ranking(primary, None, {}, "2020-01-20", 4)

    def test_unrepresentable_fallback_score_is_rejected(self):
        with self.assertRaises(ValueError):
            complete_ranking(
                [("001", -sys.float_info.max)], StaticFallback([("002", 0.0)]),
                {}, "2020-01-20", 2,
            )


class PopularityTests(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame({"item_id": ["005", "003", "001", "004", "002"]})
        self.events = purchase_events([
            ("before", "004", "2019-12-31"),
            ("u1", "001", "2020-01-01"),
            ("u1", "001", "2020-01-02"),
            ("u2", "001", "2020-01-03"),
            ("u3", "002", "2020-01-07"),
            ("u4", "002", "2020-01-08"),
            ("u5", "003", "2020-01-09"),
            ("u6", "003", "2020-01-10"),
            ("u7", "004", "2020-01-11"),
        ])

    def test_global_distinct_buyers_and_zero_count_catalog_filling(self):
        model = PopularityRetriever(self.events, self.catalog, "2020-01-01")
        self.assertEqual(model.retrieve({}, "2020-01-10", 20), [
            ("001", 2.0), ("002", 2.0), ("003", 1.0), ("004", 0.0), ("005", 0.0),
        ])

    def test_recent_window_includes_lower_bound_excludes_request_day_and_refreshes(self):
        model = PopularityRetriever(self.events, self.catalog, "2020-01-01", window_days=3)
        first = model.retrieve({}, "2020-01-10", 5)
        self.assertEqual(first, [
            ("002", 2.0), ("003", 1.0), ("001", 0.0), ("004", 0.0), ("005", 0.0),
        ])
        self.assertEqual(model.retrieve({}, "2020-01-11", 2), [("003", 2.0), ("002", 1.0)])
        self.assertEqual(model.retrieve({}, "2020-01-10", 5), first)

    def test_future_events_and_nonpurchase_events_cannot_affect_earlier_popularity(self):
        original = PopularityRetriever(self.events, self.catalog, "2020-01-01")
        changed = self.events.copy()
        changed.loc[changed["event_date"].ge("2020-01-10"), "item_id"] = "005"
        changed["event_type"] = "purchase"
        changed = pd.concat([
            changed,
            pd.DataFrame({
                "user_id": ["clicker"], "item_id": ["005"],
                "event_date": [pd.Timestamp("2020-01-09")], "event_type": ["click"],
            }),
        ], ignore_index=True)
        modified = PopularityRetriever(changed, self.catalog, "2020-01-01")
        self.assertEqual(
            original.retrieve({}, "2020-01-10", 5), modified.retrieve({}, "2020-01-10", 5),
        )

    def test_no_history_returns_full_catalog_in_id_order_and_preserves_zeroes(self):
        model = PopularityRetriever(self.events.iloc[:0], self.catalog, "2020-01-01")
        self.assertEqual(
            model.retrieve({}, "2020-01-10", 6),
            [(item, 0.0) for item in ["001", "002", "003", "004", "005"]],
        )

    def test_random_is_request_specific_reproducible_and_without_replacement(self):
        catalog = pd.DataFrame({"item_id": [f"{index:03d}" for index in range(20)]})
        model = RandomRetriever(catalog, seed=42)
        context = user_context()
        result = model.retrieve(context, "2020-01-20", 25)
        model.retrieve(user_context(user_id="someone_else"), "2020-01-20", 25)
        self.assertEqual(model.retrieve(context, "2020-01-20", 25), result)
        self.assertEqual(
            RandomRetriever(catalog.iloc[::-1], seed=42).retrieve(context, "2020-01-20", 25),
            result,
        )
        self.assertNotEqual(
            model.retrieve(user_context(user_id="someone_else"), "2020-01-20", 25), result,
        )
        self.assertEqual(len(result), 20)
        self.assertEqual(len({item for item, _ in result}), 20)
        self.assertEqual(result, sorted(result, key=lambda pair: (-pair[1], pair[0])))


class CategoryPopularityTests(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame({"item_id": ["001", "002", "003", "004", "005"]})
        self.events = purchase_events([
            ("a", "001", "2020-01-08"), ("b", "001", "2020-01-08"),
            ("c", "002", "2020-01-08"), ("d", "002", "2020-01-08"),
            ("e", "002", "2020-01-09"), ("f", "003", "2020-01-09"),
        ])
        self.items = pd.DataFrame({
            "item_id": ["001", "002", "003", "004", "005", "007"],
            "category": ["tops", "dress", "tops", None, "dress", "tops"],
        })
        self.model = CategoryPopularityRetriever(
            self.events, self.catalog, self.items, "2020-01-01", window_days=3,
        )

    def test_category_preference_precedes_fallback_without_excluding_repeats(self):
        result = self.model.retrieve(user_context([
            ("requester", "001", "2020-01-09"),
        ]), "2020-01-10", 5)
        self.assertEqual([item for item, _ in result], ["001", "003", "002", "004", "005"])
        self.assertEqual(result[:2], [("001", 2.0), ("003", 1.0)])
        self.assertLess(result[2][1], result[1][1])
        self.assertEqual(result, sorted(result, key=lambda pair: (-pair[1], pair[0])))

    def test_history_window_user_ownership_future_and_nonpurchase_filters(self):
        clean = user_context([("requester", "001", "2020-01-09")])
        noisy = user_context([
            ("requester", "001", "2020-01-09"),
            ("requester", "002", "2020-01-06"),
            ("requester", "002", "2020-01-10"),
            ("someone_else", "002", "2020-01-09"),
            ("requester", "002", "2020-01-09"),
        ])
        noisy["history"]["event_type"] = ["purchase"] * 4 + ["click"]
        self.assertEqual(
            self.model.retrieve(clean, "2020-01-10", 5),
            self.model.retrieve(noisy, "2020-01-10", 5),
        )

    def test_empty_or_missing_category_history_uses_recent_popularity(self):
        expected = PopularityRetriever(
            self.events, self.catalog, "2020-01-01", window_days=3,
        ).retrieve({}, "2020-01-10", 5)
        for context in [user_context(), user_context([
            ("requester", "004", "2020-01-09"),
        ]), user_context([("requester", "unknown", "2020-01-09")])]:
            with self.subTest(context=context):
                self.assertEqual(self.model.retrieve(context, "2020-01-10", 5), expected)

    def test_historical_item_outside_catalog_can_supply_category_preference(self):
        result = self.model.retrieve(user_context([
            ("requester", "007", "2020-01-09"),
        ]), "2020-01-10", 2)
        self.assertEqual([item for item, _ in result], ["001", "003"])

    def test_raw_product_group_metadata_name_is_supported(self):
        model = CategoryPopularityRetriever(
            self.events, self.catalog,
            self.items.rename(columns={"category": "product_group_name"}),
            "2020-01-01", window_days=3,
        )
        context = user_context([("requester", "001", "2020-01-09")])
        self.assertEqual(
            model.retrieve(context, "2020-01-10", 5),
            self.model.retrieve(context, "2020-01-10", 5),
        )


class CooccurrenceTests(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame({"item_id": ["001", "002", "003", "004", "005"]})
        self.events = purchase_events([
            ("u1", "001", "2020-01-06"), ("u1", "001", "2020-01-07"),
            ("u1", "002", "2020-01-07"), ("u1", "003", "2020-01-08"),
            ("u2", "001", "2020-01-10"), ("u2", "002", "2020-01-11"),
            ("u3", "001", "2020-01-12"), ("u3", "004", "2020-01-12"),
            ("u4", "002", "2020-01-15"),
            ("future", "003", "2020-01-20"), ("future", "004", "2020-01-20"),
            ("too_early", "004", "2020-01-05"),
        ])
        self.fallback = PopularityRetriever(self.events, self.catalog, "2020-01-01")

    def model(self, **kwargs):
        return CooccurrenceRetriever(
            kwargs.pop("events", self.events), self.catalog,
            train_start="2020-01-06", train_end="2020-01-20",
            fallback=self.fallback, **kwargs,
        )

    def test_binary_buyers_cosine_normalization_no_diagonal_and_stable_ties(self):
        model = self.model()
        self.assertEqual(model.buyer_counts, {"001": 3, "002": 3, "003": 1, "004": 1})
        self.assertEqual(model.training_stats["purchase_records"], 9)
        self.assertEqual(model.training_stats["user_item_pairs"], 8)
        neighbors = model.neighbors["001"]
        self.assertEqual([item for item, _ in neighbors], ["002", "003", "004"])
        self.assertAlmostEqual(neighbors[0][1], 2 / 3)
        self.assertAlmostEqual(neighbors[1][1], 1 / sqrt(3))
        self.assertAlmostEqual(neighbors[2][1], 1 / sqrt(3))
        for source, values in model.neighbors.items():
            self.assertNotIn(source, {item for item, _ in values})

    def test_neighbor_limit_uses_score_then_id_and_ignores_input_order(self):
        model = self.model(neighbors_per_item=2)
        shuffled = self.model(
            events=self.events.sample(frac=1, random_state=5), neighbors_per_item=2,
        )
        self.assertEqual(model.neighbors, shuffled.neighbors)
        self.assertEqual([item for item, _ in model.neighbors["001"]], ["002", "003"])

    def test_aggregate_neighbors_per_unique_history_item_and_keep_repeat_candidates(self):
        context = user_context([
            ("requester", "001", "2020-01-06"),
            ("requester", "001", "2020-01-07"),
            ("requester", "002", "2020-01-08"),
            ("requester", "005", "2020-01-20"),
        ])
        result = self.model().retrieve(context, "2020-01-20", 5)
        self.assertEqual([item for item, _ in result], ["003", "001", "002", "004", "005"])
        self.assertAlmostEqual(result[0][1], 2 / sqrt(3))
        self.assertAlmostEqual(result[1][1], 2 / 3)
        self.assertAlmostEqual(result[2][1], 2 / 3)
        self.assertLess(result[-1][1], result[-2][1])
        self.assertEqual(result, sorted(result, key=lambda pair: (-pair[1], pair[0])))

    def test_future_data_cannot_change_fitted_graph_or_existing_request(self):
        original = self.model()
        changed = self.events.copy()
        changed.loc[changed["event_date"].ge("2020-01-20"), "item_id"] = "005"
        modified = self.model(events=changed)
        self.assertEqual(original.neighbors, modified.neighbors)
        context = user_context([("requester", "001", "2020-01-19")])
        self.assertEqual(
            original.retrieve(context, "2020-01-20", 3),
            modified.retrieve(context, "2020-01-20", 3),
        )
        later = original.retrieve(context, "2020-01-27", 3)
        self.assertEqual(original.retrieve(context, "2020-01-20", 3), later)

    def test_empty_or_unseen_history_uses_unique_full_catalog_fallback(self):
        for context in [user_context(), user_context([
            ("requester", "unseen", "2020-01-19"),
        ])]:
            result = self.model().retrieve(context, "2020-01-20", 100)
            self.assertEqual(result, self.fallback.retrieve(context, "2020-01-20", 100))
            self.assertEqual(len({item for item, _ in result}), 5)

    def test_request_cannot_use_a_graph_fitted_after_its_cutoff(self):
        with self.assertRaises(ValueError):
            self.model().retrieve(user_context(), "2020-01-19", 5)


if __name__ == "__main__":
    unittest.main()
