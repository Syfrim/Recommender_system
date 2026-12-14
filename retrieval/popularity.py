"""Simple full-catalog baselines with request-time historical cutoffs.

Popularity means distinct buyers, rather than raw purchase-record quantity.
All eligible catalog items remain available, including zero-count items and
items the requesting user has already purchased.
"""

from collections import Counter
import hashlib
import json
from math import isfinite, nextafter
import random

import pandas as pd


def _positive_k(k):
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer.")
    return k


def _calendar_date(value, name):
    try:
        value = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a calendar date.") from error
    if pd.isna(value) or value.tz is not None or value != value.normalize():
        raise ValueError(f"{name} must be a timezone-naive calendar date.")
    return value


def _string_ids(frame, column, name):
    if column not in frame:
        raise ValueError(f"{name} is missing {column}.")
    values = frame[column]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name}.{column} must contain nonblank string IDs.")
    return values.astype("string")


def _catalog(catalog):
    values = _string_ids(catalog, "item_id", "catalog")
    if values.empty or values.duplicated().any():
        raise ValueError("The catalog must contain unique items and cannot be empty.")
    return tuple(sorted(values))


def _purchase_events(events, name="events"):
    """Copy the purchase columns needed by these baselines."""
    if not isinstance(events, pd.DataFrame):
        raise ValueError(f"{name} must be a DataFrame.")
    user_ids = _string_ids(events, "user_id", name)
    item_ids = _string_ids(events, "item_id", name)
    if "event_date" not in events:
        raise ValueError(f"{name} is missing event_date.")
    dates = pd.to_datetime(events["event_date"], errors="raise")
    if (
        dates.isna().any()
        or dates.dt.tz is not None
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise ValueError(f"{name}.event_date must contain calendar dates.")
    result = pd.DataFrame({
        "user_id": user_ids, "item_id": item_ids, "event_date": dates,
    })
    if "event_type" in events:
        result = result.loc[events["event_type"].eq("purchase")]
    return result.copy()


def _window_days(value):
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError("window_days must be a positive integer or None.")
    return value


def _history(context, cutoff, *, history_start=None, window_days=None):
    """Recheck user ownership and temporal bounds even outside the runner."""
    raw = context.get("history")
    if raw is None:
        return pd.DataFrame(columns=["user_id", "item_id", "event_date"])
    history = _purchase_events(raw, "history")
    if history.empty:
        return history
    user_id = context.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_context must contain a nonblank string user_id.")
    mask = history["user_id"].eq(user_id) & history["event_date"].lt(cutoff)
    if history_start is not None:
        mask &= history["event_date"].ge(history_start)
    if window_days is not None:
        mask &= history["event_date"].ge(cutoff - pd.Timedelta(days=window_days))
    return history.loc[mask]


def _pairs(pairs, name):
    result, seen = [], set()
    for pair in pairs:
        try:
            item_id, score = pair
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must contain (item_id, score) pairs.") from error
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"{name} must use nonblank string item IDs.")
        try:
            if isinstance(score, (str, bytes, bool)):
                raise ValueError
            score = float(score)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} must contain finite numeric scores.") from error
        if not isfinite(score):
            raise ValueError(f"{name} must contain finite numeric scores.")
        result.append((item_id, score))
        seen.add(item_id)
    return sorted(result, key=lambda pair: (-pair[1], pair[0]))


def complete_ranking(primary_pairs, fallback, context, cutoff, k):
    """Sort primary candidates and fill remaining slots from a fallback.

    Callers must supply eligible, unique primary IDs and a fallback using
    the same catalog. Primary duplicates/nonfinite scores are rejected.
    Duplicate fallback IDs (including primary overlaps) are skipped.
    Fallback pairs are ordered by score and item ID, then assigned successive
    representable scores below the minimum primary score. The runner can
    therefore sort the combined scores without changing the intended order.

    With no primary candidates, fallback scores are kept. With fallback=None,
    return the available primary candidates without inventing replacements.
    """
    _positive_k(k)
    primary = _pairs(primary_pairs, "Primary candidates")
    primary_ids = {item_id for item_id, _ in primary}
    if len(primary_ids) != len(primary):
        raise ValueError("Primary candidates contain duplicate item IDs.")
    result = primary[:k]
    if len(result) == k or fallback is None:
        return result
    retrieve = getattr(fallback, "retrieve", fallback)
    if not callable(retrieve):
        raise ValueError("fallback must implement retrieve(context, cutoff, k).")
    # At most len(primary) distinct fallback results can overlap primary IDs.
    raw = retrieve(context, cutoff, k + len(primary))
    if raw is None:
        raise ValueError("Fallback must return pairs; use [] for no results.")
    fallback_pairs = _pairs(raw, "Fallback candidates")
    seen = set(primary_ids)
    previous = primary[-1][1] if primary else None
    for item_id, score in fallback_pairs:
        if item_id in seen:
            continue
        if previous is not None:
            score = nextafter(previous, float("-inf"))
            if not isfinite(score):
                raise ValueError("Primary scores leave no finite score below them for fallback.")
            previous = score
        result.append((item_id, score))
        seen.add(item_id)
        if len(result) == k:
            break
    return result


class RandomRetriever:
    """Request-specific seeded sampling without replacement from the catalog."""

    def __init__(self, catalog, seed=42):
        if type(seed) is not int:
            raise ValueError("seed must be an integer.")
        self.catalog_ids = _catalog(catalog)
        self.seed = seed

    def retrieve(self, context, cutoff, k):
        _positive_k(k)
        cutoff = _calendar_date(cutoff, "cutoff")
        user_id = context.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_context must contain a nonblank string user_id.")
        key = json.dumps(
            [self.seed, user_id, context.get("request_id", ""), cutoff.isoformat()],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
        generator = random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))
        items = generator.sample(self.catalog_ids, min(k, len(self.catalog_ids)))
        return [(item_id, float(-rank)) for rank, item_id in enumerate(items)]


class PopularityRetriever:
    """Rank distinct historical buyers, with zero-count catalog items retained."""

    def __init__(self, events, catalog, history_start, window_days=None):
        self.catalog_ids = _catalog(catalog)
        self._catalog_set = set(self.catalog_ids)
        self.history_start = _calendar_date(history_start, "history_start")
        self.window_days = _window_days(window_days)
        self.events = _purchase_events(events)
        self._counts_cache = {}
        self._rankings_cache = {}

    def _counts(self, cutoff):
        cutoff = _calendar_date(cutoff, "cutoff")
        if cutoff < self.history_start:
            raise ValueError("cutoff cannot precede history_start.")
        if cutoff not in self._counts_cache:
            start = self.history_start
            if self.window_days is not None:
                start = max(start, cutoff - pd.Timedelta(days=self.window_days))
            permitted = self.events.loc[
                self.events["event_date"].ge(start)
                & self.events["event_date"].lt(cutoff)
                & self.events["item_id"].isin(self._catalog_set)
            ]
            self._counts_cache[cutoff] = permitted.groupby("item_id")["user_id"].nunique().to_dict()
        return self._counts_cache[cutoff]

    def retrieve(self, context, cutoff, k):
        _positive_k(k)
        cutoff = _calendar_date(cutoff, "cutoff")
        if cutoff not in self._rankings_cache:
            counts = self._counts(cutoff)
            self._rankings_cache[cutoff] = tuple(sorted(
                ((item_id, float(counts.get(item_id, 0))) for item_id in self.catalog_ids),
                key=lambda pair: (-pair[1], pair[0]),
            ))
        return list(self._rankings_cache[cutoff][:k])


class CategoryPopularityRetriever:
    """Weight recent item popularity by the user's recent category purchases.

    User preferences are proportions of purchase records with known category
    in the same historical window. Item popularity counts distinct buyers.
    Positive scores in preferred categories come first; recent popularity
    fills all remaining slots. Missing category history uses only fallback.
    """

    def __init__(self, events, catalog, items, history_start, window_days=28, fallback=None):
        self.catalog_ids = _catalog(catalog)
        self.history_start = _calendar_date(history_start, "history_start")
        self.window_days = _window_days(window_days)
        self.popularity = PopularityRetriever(events, catalog, history_start, window_days)
        self.fallback = self.popularity if fallback is None else fallback
        ids = _string_ids(items, "item_id", "items")
        if ids.duplicated().any():
            raise ValueError("items must contain unique item IDs.")
        column = next((name for name in ["category", "product_group_name"] if name in items), None)
        if column is None:
            raise ValueError("items must contain category or product_group_name.")
        categories = items[column].astype("string").str.strip()
        self.item_categories = {
            item_id: category
            for item_id, category in zip(ids, categories)
            if pd.notna(category) and category
        }

    def retrieve(self, context, cutoff, k):
        _positive_k(k)
        cutoff = _calendar_date(cutoff, "cutoff")
        if cutoff < self.history_start:
            raise ValueError("cutoff cannot precede history_start.")
        history = _history(
            context, cutoff, history_start=self.history_start, window_days=self.window_days,
        )
        preferences = Counter(
            category for category in history["item_id"].map(self.item_categories)
            if pd.notna(category)
        )
        total = sum(preferences.values())
        counts = self.popularity._counts(cutoff)
        primary = []
        if total:
            for item_id in self.catalog_ids:
                category = self.item_categories.get(item_id)
                score = preferences.get(category, 0) * counts.get(item_id, 0) / total
                if score > 0:
                    primary.append((item_id, score))
        return complete_ranking(primary, self.fallback, context, cutoff, k)
