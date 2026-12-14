"""Small CPU matrix factorization with date-aware BPR negative sampling.

Training positives are unique user/item/date purchases in A. Each negative
must have been globally observed before that date and must not be a prior
purchase or any same-day positive. Later purchases never enter that mask.

Only users and items with positive support in optimized triplets receive
personalized scores. Unsupported rows are filled using the supplied fallback.
"""

from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_SETTINGS = {
    "embedding_dim": 32,
    "batch_size": 256,
    "epochs": 10,
    "learning_rate": 0.001,
    "l2": 0.0001,
    "seed": 42,
    "device": "cpu",
    "num_threads": 2,
}


def _settings(settings):
    if not isinstance(settings, dict):
        raise ValueError("BPR settings must be a dictionary.")
    unknown = set(settings) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(f"Unknown BPR settings: {sorted(unknown)}")
    result = {**DEFAULT_SETTINGS, **settings}
    for name in ["embedding_dim", "batch_size", "epochs", "num_threads"]:
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"BPR {name} must be a positive integer.")
        result[name] = int(value)
    seed = result["seed"]
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        raise ValueError("BPR seed must be an integer in [0, 2**63).")
    result["seed"] = int(seed)
    for name in ["learning_rate", "l2"]:
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"BPR {name} must be finite and numeric.")
        if value < 0 or (name == "learning_rate" and value == 0):
            raise ValueError(f"Invalid BPR {name}: {value}")
        result[name] = float(value)
    if result["device"] != "cpu":
        raise ValueError("This reproducible BPR implementation supports device='cpu'.")
    return result


def _date(value, name):
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a calendar date.") from error
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError(f"{name} must be a timezone-naive calendar date.")
    return result


def _ids(frame, column, name):
    if column not in frame:
        raise ValueError(f"{name} is missing {column}.")
    values = frame[column]
    if values.isna().any() or not values.map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError(f"{name}.{column} must contain nonblank string IDs.")
    return values.astype("string")


def _catalog(catalog):
    frame = catalog.copy()
    frame["item_id"] = _ids(frame, "item_id", "catalog")
    if frame.empty or not frame["item_id"].is_unique:
        raise ValueError("BPR requires a nonempty catalog with unique item IDs.")
    if "first_seen_date" not in frame:
        raise ValueError("BPR catalog requires first_seen_date for temporal negatives.")
    frame["first_seen_date"] = frame["first_seen_date"].map(
        lambda value: _date(value, "catalog.first_seen_date")
    )
    return frame.sort_values("item_id").reset_index(drop=True)


@dataclass(frozen=True)
class BPRExample:
    user_index: int
    item_index: int
    event_date: str
    available_count: int
    excluded_item_indices: frozenset


@dataclass
class BPRTrainingData:
    user_ids: list
    item_ids: list
    item_first_seen_dates: list
    available_item_order: tuple
    examples: tuple
    counts: dict
    cutoffs: dict


def prepare_bpr_examples(
    events, catalog, *, history_start, train_start, train_end,
):
    """Prepare deterministic examples without fitting or reading any files."""
    history_start = _date(history_start, "history_start")
    train_start = _date(train_start, "train_start")
    train_end = _date(train_end, "train_end")
    if not history_start <= train_start < train_end:
        raise ValueError("BPR dates must obey history_start <= train_start < train_end.")
    catalog = _catalog(catalog)
    if catalog["first_seen_date"].ge(train_end).any():
        raise ValueError("The frozen BPR catalog must be observed before train_end.")

    frame = events.copy()
    for column in ["user_id", "item_id"]:
        frame[column] = _ids(frame, column, "events")
    if "event_date" not in frame:
        raise ValueError("events is missing event_date.")
    frame["event_date"] = frame["event_date"].map(
        lambda value: _date(value, "events.event_date")
    )
    frame = frame.loc[
        frame["event_date"].ge(history_start) & frame["event_date"].lt(train_end),
        ["user_id", "item_id", "event_date"],
    ]
    training_rows = frame.loc[frame["event_date"].ge(train_start)]
    if training_rows.empty:
        raise ValueError("No purchases occur in the BPR training interval A.")

    item_ids = catalog["item_id"].tolist()
    item_index = {item: index for index, item in enumerate(item_ids)}
    first_seen = [value.date().isoformat() for value in catalog["first_seen_date"]]
    order = tuple(sorted(range(len(item_ids)), key=lambda index: (first_seen[index], item_ids[index])))
    ordered_dates = [first_seen[index] for index in order]
    if not training_rows["item_id"].isin(item_index).all():
        raise ValueError("A training positive is missing from the frozen BPR catalog.")
    if any(
        first_seen[item_index[row.item_id]] > row.event_date.date().isoformat()
        for row in training_rows.itertuples(index=False)
    ):
        raise ValueError("A catalog first_seen_date occurs after its training purchase.")

    user_ids = sorted(training_rows["user_id"].unique().tolist())
    user_index = {user: index for index, user in enumerate(user_ids)}
    unique = frame.drop_duplicates(["user_id", "item_id", "event_date"])
    unique = unique.sort_values(["user_id", "event_date", "item_id"])
    examples = []
    skipped = 0
    for user_id, user_events in unique.groupby("user_id", sort=True):
        if user_id not in user_index:
            continue
        history = set()
        for event_date, day_events in user_events.groupby("event_date", sort=True):
            day_items = set(day_events["item_id"])
            if event_date >= train_start:
                date_string = event_date.date().isoformat()
                available_count = bisect_left(ordered_dates, date_string)
                excluded = frozenset(
                    item_index[item] for item in history | day_items if item in item_index
                )
                excluded_available = sum(first_seen[index] < date_string for index in excluded)
                if available_count <= excluded_available:
                    skipped += len(day_items)
                else:
                    examples.extend(
                        BPRExample(
                            user_index[user_id], item_index[item], date_string,
                            available_count, excluded,
                        )
                        for item in sorted(day_items)
                    )
            # All same-day purchases enter history together, after examples.
            history.update(day_items)
    if not examples:
        raise ValueError(
            f"No eligible BPR negatives remain; skipped {skipped} positive examples."
        )
    return BPRTrainingData(
        user_ids, item_ids, first_seen, order, tuple(examples),
        {
            "raw_A_purchase_records": len(training_rows),
            "unique_A_positive_examples": len(training_rows.drop_duplicates()),
            "usable_training_examples": len(examples),
            "skipped_no_eligible_negatives": skipped,
        },
        {
            "history_start": history_start.date().isoformat(),
            "train_start": train_start.date().isoformat(),
            "train_end_exclusive": train_end.date().isoformat(),
        },
    )


def sample_negatives(training_data, examples, rng):
    """Sample one allowed item per example using only its historical mask."""
    sampled = []
    order = training_data.available_item_order
    for example in examples:
        for _ in range(32):
            candidate = order[int(rng.integers(example.available_count))]
            if candidate not in example.excluded_item_indices:
                break
        else:
            allowed = [
                item for item in order[:example.available_count]
                if item not in example.excluded_item_indices
            ]
            if not allowed:
                raise ValueError("No eligible negative remains for a BPR example.")
            candidate = allowed[int(rng.integers(len(allowed)))]
        sampled.append(candidate)
    return torch.tensor(sampled, dtype=torch.long)


class _MatrixFactorization(nn.Module):
    def __init__(self, users, items, dimension):
        super().__init__()
        self.user_embeddings = nn.Embedding(users, dimension)
        self.item_embeddings = nn.Embedding(items, dimension)
        nn.init.normal_(self.user_embeddings.weight, std=0.05)
        nn.init.normal_(self.item_embeddings.weight, std=0.05)


def train_bpr(
    events, catalog, *, history_start, train_start, train_end, settings,
):
    """Return a weights-only-safe checkpoint dictionary and epoch log.

    The caller adds its data provenance before saving checkpoint.pt. No files
    are read or written here. CPU RNG/thread/determinism settings are restored.
    """
    settings = _settings(settings)
    prepared = prepare_bpr_examples(
        events, catalog, history_start=history_start,
        train_start=train_start, train_end=train_end,
    )
    rng = np.random.default_rng(settings["seed"])
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    training_log = []
    try:
        torch.set_num_threads(settings["num_threads"])
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(settings["seed"])
            model = _MatrixFactorization(
                len(prepared.user_ids), len(prepared.item_ids), settings["embedding_dim"],
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
            for epoch in range(settings["epochs"]):
                started = perf_counter()
                totals = np.zeros(3, dtype=np.float64)
                permutation = rng.permutation(len(prepared.examples))
                for offset in range(0, len(permutation), settings["batch_size"]):
                    batch = [prepared.examples[int(index)] for index in permutation[
                        offset:offset + settings["batch_size"]
                    ]]
                    users = torch.tensor([row.user_index for row in batch], dtype=torch.long)
                    positives = torch.tensor([row.item_index for row in batch], dtype=torch.long)
                    negatives = sample_negatives(prepared, batch, rng)
                    u = model.user_embeddings(users)
                    positive = model.item_embeddings(positives)
                    negative = model.item_embeddings(negatives)
                    positive_score = (u * positive).sum(dim=1)
                    negative_score = (u * negative).sum(dim=1)
                    bpr_loss = F.softplus(negative_score - positive_score).mean()
                    penalty = settings["l2"] * (
                        u.square().sum(dim=1)
                        + positive.square().sum(dim=1)
                        + negative.square().sum(dim=1)
                    ).mean()
                    loss = bpr_loss + penalty
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite BPR training loss.")
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    totals += np.array([loss.item(), bpr_loss.item(), penalty.item()]) * len(batch)
                if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
                    raise ValueError("Nonfinite BPR embedding parameters.")
                means = totals / len(prepared.examples)
                training_log.append({
                    "epoch": epoch + 1,
                    "mean_loss": float(means[0]),
                    "mean_bpr_loss": float(means[1]),
                    "mean_l2_penalty": float(means[2]),
                    "triplets": len(prepared.examples),
                    "runtime_seconds": perf_counter() - started,
                })
            state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)

    user_mask = torch.zeros(len(prepared.user_ids), dtype=torch.bool)
    item_mask = torch.zeros(len(prepared.item_ids), dtype=torch.bool)
    for example in prepared.examples:
        user_mask[example.user_index] = True
        item_mask[example.item_index] = True
    checkpoint = {
        "schema_version": 1,
        "model_type": "bpr_matrix_factorization",
        "model_state_dict": state,
        "user_ids": prepared.user_ids,
        "item_ids": prepared.item_ids,
        "item_first_seen_dates": prepared.item_first_seen_dates,
        "trained_user_mask": user_mask,
        "trained_item_mask": item_mask,
        "settings": settings,
        "cutoffs": prepared.cutoffs,
        "training_counts": {
            **prepared.counts,
            "trained_users": int(user_mask.sum()),
            "trained_positive_items": int(item_mask.sum()),
        },
        "data_semantics": {
            "positives": "Unique (user_id, item_id, date) purchases in A; same-day purchases unordered",
            "history": "history_start <= event_date < positive_date",
            "negatives": "Global first_seen_date < positive_date; exclude prior history and all same-day positives; never inspect later purchases",
            "negative_meaning": "Unobserved alternatives, not confirmed dislikes",
            "serving_masks": "Only users/items with positive support in optimized triplets receive personalized scores; other IDs use popularity fallback",
            "repeat_purchases": "Eligible at serving time",
            "loss": "mean softplus(s_negative - s_positive) + l2 * mean sampled embedding squared norms",
        },
        "torch_version": str(torch.__version__),
    }
    return checkpoint, pd.DataFrame(training_log)


class MatrixFactorizationRetriever:
    """Frozen A-only ID embeddings with a supplied popularity fallback."""

    @classmethod
    def from_checkpoint(
        cls, path, catalog, fallback, expected_provenance=None, expected_settings=None,
    ):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"BPR checkpoint not found: {path}. Run python -m scripts.train_bpr first.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1 or checkpoint.get("model_type") != "bpr_matrix_factorization":
            raise ValueError("Unsupported BPR checkpoint format.")
        required = {
            "settings", "cutoffs", "user_ids", "item_ids", "item_first_seen_dates",
            "model_state_dict", "trained_user_mask", "trained_item_mask",
        }
        if not required.issubset(checkpoint):
            raise ValueError("BPR checkpoint is missing required model fields.")
        settings = _settings(checkpoint["settings"])
        if expected_settings is not None and settings != _settings(expected_settings):
            raise ValueError("BPR checkpoint settings differ; retrain with the current configuration.")
        if expected_provenance is not None and checkpoint.get("provenance") != expected_provenance:
            raise ValueError("BPR checkpoint provenance differs; retrain on the current data.")
        catalog = _catalog(catalog)
        item_ids = checkpoint["item_ids"]
        user_ids = checkpoint["user_ids"]
        for name, ids in [("user_ids", user_ids), ("item_ids", item_ids)]:
            if not isinstance(ids, list) or not ids or not all(isinstance(value, str) and value.strip() for value in ids) or ids != sorted(set(ids)):
                raise ValueError(f"BPR checkpoint {name} must be nonempty sorted unique string IDs.")
        if item_ids != catalog["item_id"].tolist() or checkpoint["item_first_seen_dates"] != [value.date().isoformat() for value in catalog["first_seen_date"]]:
            raise ValueError("BPR checkpoint catalog IDs or first-seen dates differ.")
        cutoffs = checkpoint["cutoffs"]
        try:
            history_start = _date(cutoffs["history_start"], "history_start")
            train_start = _date(cutoffs["train_start"], "train_start")
            train_end = _date(cutoffs["train_end_exclusive"], "train_end_exclusive")
        except (KeyError, TypeError) as error:
            raise ValueError("BPR checkpoint has invalid cutoffs.") from error
        if not history_start <= train_start < train_end or catalog["first_seen_date"].ge(train_end).any():
            raise ValueError("BPR checkpoint has inconsistent temporal boundaries.")
        state = checkpoint["model_state_dict"]
        expected_shapes = {
            "user_embeddings.weight": (len(user_ids), settings["embedding_dim"]),
            "item_embeddings.weight": (len(item_ids), settings["embedding_dim"]),
        }
        if not isinstance(state, dict) or set(state) != set(expected_shapes):
            raise ValueError("BPR checkpoint has invalid embedding state keys.")
        for name, shape in expected_shapes.items():
            tensor = state[name]
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f"BPR checkpoint contains invalid embeddings: {name}")
        for name, count in [("trained_user_mask", len(user_ids)), ("trained_item_mask", len(item_ids))]:
            mask = checkpoint[name]
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (count,) or not mask.any():
                raise ValueError(f"BPR checkpoint has an invalid {name}.")
        instance = cls()
        instance.user_index = {user: index for index, user in enumerate(user_ids)}
        instance.user_vectors = state["user_embeddings.weight"]
        instance.trained_user_mask = checkpoint["trained_user_mask"]
        mask = checkpoint["trained_item_mask"]
        instance.item_ids = [item for item, supported in zip(item_ids, mask.tolist()) if supported]
        instance.item_vectors = state["item_embeddings.weight"][mask]
        instance.train_end = train_end
        instance.fallback = fallback
        return instance

    def retrieve(self, user_context, cutoff, k):
        from retrieval.popularity import complete_ranking

        if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
            raise ValueError("k must be a nonnegative integer.")
        if _date(cutoff, "cutoff") < self.train_end:
            raise ValueError("BPR cannot serve requests before its training cutoff.")
        k = int(k)
        if k == 0:
            return []
        user = self.user_index.get(user_context.get("user_id"))
        pairs = []
        if user is not None and self.trained_user_mask[user]:
            with torch.inference_mode():
                scores = torch.mv(self.item_vectors, self.user_vectors[user]).tolist()
            if not all(isfinite(score) for score in scores):
                raise ValueError("BPR produced nonfinite candidate scores.")
            pairs = sorted(zip(self.item_ids, scores), key=lambda pair: (-pair[1], pair[0]))[:k]
        return complete_ranking(pairs, self.fallback, user_context, cutoff, k)
