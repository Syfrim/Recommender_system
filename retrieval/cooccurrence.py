"""Frozen item-to-item cosine similarities from binary historical buyers.

The sparse implementation stores observed pairs only. Its work is quadratic
in each training user's distinct-item history, rather than catalog size;
it never allocates a dense catalog-by-catalog array.
"""

from collections import Counter, defaultdict
from itertools import combinations
from math import sqrt

from retrieval.popularity import (
    _calendar_date, _catalog, _history, _positive_k, _purchase_events,
    complete_ranking,
)


class CooccurrenceRetriever:
    """Sum retained neighbors of distinct items in a user's permitted history.

    Similarity(i, j) = shared buyers / sqrt(buyers(i) * buyers(j)).
    Training uses binary user/item presence in [train_start, train_end).
    The graph stays frozen; request histories can update before each cutoff.
    Previously purchased candidates remain eligible.
    """

    def __init__(
        self, events, catalog, *, train_start, train_end, fallback,
        neighbors_per_item=50,
    ):
        self.catalog_ids = _catalog(catalog)
        self.train_start = _calendar_date(train_start, "train_start")
        self.train_end = _calendar_date(train_end, "train_end")
        if self.train_start >= self.train_end:
            raise ValueError("train_start must precede train_end.")
        if type(neighbors_per_item) is not int or neighbors_per_item <= 0:
            raise ValueError("neighbors_per_item must be a positive integer.")
        self.neighbors_per_item = neighbors_per_item
        self.fallback = fallback
        purchases = _purchase_events(events)
        training = purchases.loc[
            purchases["event_date"].ge(self.train_start)
            & purchases["event_date"].lt(self.train_end)
            & purchases["item_id"].isin(set(self.catalog_ids))
        ]
        binary = training[["user_id", "item_id"]].drop_duplicates()
        buyers, pairs = Counter(), Counter()
        for _, group in binary.groupby("user_id", sort=False):
            items = sorted(group["item_id"])
            buyers.update(items)
            pairs.update(combinations(items, 2))

        adjacency = defaultdict(list)
        for (left, right), shared in pairs.items():
            score = shared / sqrt(buyers[left] * buyers[right])
            adjacency[left].append((right, score))
            adjacency[right].append((left, score))
        self.neighbors = {
            item_id: tuple(sorted(values, key=lambda pair: (-pair[1], pair[0]))[:neighbors_per_item])
            for item_id, values in adjacency.items()
        }
        self.buyer_counts = dict(buyers)
        self.training_stats = {
            "purchase_records": len(training),
            "users": int(binary["user_id"].nunique()),
            "items": len(buyers),
            "user_item_pairs": len(binary),
            "cooccurring_pairs": len(pairs),
            "neighbors_per_item": neighbors_per_item,
        }

    def retrieve(self, context, cutoff, k):
        _positive_k(k)
        cutoff = _calendar_date(cutoff, "cutoff")
        if cutoff < self.train_end:
            raise ValueError("Request cutoff cannot precede the frozen training endpoint.")
        history = _history(context, cutoff)
        scores = Counter()
        # Binary history avoids treating duplicate transaction rows as known
        # unit quantities; repeated items can still appear as recommendations.
        for source in sorted(set(history["item_id"])):
            for item_id, score in self.neighbors.get(source, ()):
                scores[item_id] += score
        return complete_ranking(
            scores.items(), self.fallback, context, cutoff, k,
        )
