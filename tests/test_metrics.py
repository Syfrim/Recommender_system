"""Hand-calculated examples for binary-relevance recommendation metrics."""

from math import log2
import unittest

from evaluation.metrics import ranking_metrics


class RankingMetricsTests(unittest.TestCase):
    def assertMetrics(self, actual, *, recall, ndcg, mrr):
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(actual["recall_at_100"], recall)
        self.assertAlmostEqual(actual["ndcg_at_10"], ndcg)
        self.assertAlmostEqual(actual["mrr_at_10"], mrr)

    def test_perfect_ranking_scores_one(self):
        self.assertMetrics(
            ranking_metrics(["A", "B", "C", "unrelated"], {"A", "B", "C"}),
            recall=1.0,
            ndcg=1.0,
            mrr=1.0,
        )

    def test_one_relevant_item_at_rank_three(self):
        # Recall is complete, DCG is 1/log2(4), and the first hit is rank 3.
        self.assertMetrics(
            ranking_metrics(["X", "Y", "A"], {"A"}),
            recall=1.0,
            ndcg=0.5,
            mrr=1 / 3,
        )

    def test_missed_targets_and_empty_candidates_score_zero(self):
        for candidates in [["X", "Y"], []]:
            with self.subTest(candidates=candidates):
                self.assertMetrics(
                    ranking_metrics(candidates, {"A", "B"}),
                    recall=0.0,
                    ndcg=0.0,
                    mrr=0.0,
                )

    def test_no_relevant_items_returns_none(self):
        # These requests have no ranking denominator; the runner retains them
        # separately rather than treating their metric values as zero.
        for candidates in [["A", "B"], []]:
            with self.subTest(candidates=candidates):
                self.assertIsNone(ranking_metrics(candidates, set()))

    def test_unretrieved_targets_remain_in_recall_and_ideal_dcg_denominators(self):
        # A and C occur at ranks 2 and 4; relevant B is never retrieved.
        # The ideal ranking still has three relevant positions (1, 2 and 3).
        actual_dcg = 1 / log2(3) + 1 / log2(5)
        ideal_dcg = 1 + 1 / log2(3) + 1 / log2(4)
        self.assertMetrics(
            ranking_metrics(["X", "A", "Y", "C"], {"A", "B", "C"}),
            recall=2 / 3,
            ndcg=actual_dcg / ideal_dcg,
            mrr=0.5,
        )

    def test_mrr_uses_only_the_first_relevant_rank(self):
        result = ranking_metrics(["X", "A", "B", "C"], {"A", "B", "C"})
        self.assertAlmostEqual(result["mrr_at_10"], 0.5)

    def test_top_ten_metrics_include_rank_ten_and_exclude_rank_eleven(self):
        for rank, ndcg, mrr in [
            (10, 1 / log2(11), 0.1),
            (11, 0.0, 0.0),
        ]:
            with self.subTest(relevant_rank=rank):
                candidates = [f"miss-{i}" for i in range(rank - 1)] + ["hit"]
                self.assertMetrics(
                    ranking_metrics(candidates, {"hit"}),
                    recall=1.0,
                    ndcg=ndcg,
                    mrr=mrr,
                )

    def test_recall_includes_rank_one_hundred_and_excludes_one_hundred_one(self):
        for rank, recall in [(100, 1.0), (101, 0.0)]:
            with self.subTest(relevant_rank=rank):
                candidates = [f"miss-{i}" for i in range(rank - 1)] + ["hit"]
                self.assertMetrics(
                    ranking_metrics(candidates, {"hit"}),
                    recall=recall,
                    ndcg=0.0,
                    mrr=0.0,
                )

    def test_repeated_relevant_ids_are_binary_relevance(self):
        self.assertMetrics(
            ranking_metrics(["A", "B"], ["A", "A", "B", "B"]),
            recall=1.0,
            ndcg=1.0,
            mrr=1.0,
        )

    def test_duplicate_recommendations_are_rejected(self):
        for candidates in [["A", "B", "A"], ["miss", "miss"]]:
            with self.subTest(candidates=candidates):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    ranking_metrics(candidates, {"A"})

    def test_ideal_dcg_stops_at_ten_when_more_targets_exist(self):
        relevant = [f"item-{i}" for i in range(15)]
        # The first ten positions are ideal for NDCG@10 even though five of
        # the fifteen relevant items are absent and still reduce Recall@100.
        self.assertMetrics(
            ranking_metrics(relevant[:10], relevant),
            recall=10 / 15,
            ndcg=1.0,
            mrr=1.0,
        )


if __name__ == "__main__":
    unittest.main()
