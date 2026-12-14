"""Small synthetic checks for temporal BPR sampling and checkpoint serving."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from retrieval.matrix_factorization import (
    MatrixFactorizationRetriever,
    prepare_bpr_examples,
    sample_negatives,
    train_bpr,
)


class FixedFallback:
    def __init__(self, item_ids):
        self.item_ids = item_ids
        self.calls = 0

    def retrieve(self, context, cutoff, k):
        self.calls += 1
        return [(item, float(100 - index)) for index, item in enumerate(self.item_ids[:k])]


class BPRTests(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame({
            "item_id": ["A", "B", "C", "D", "E", "F", "Z"],
            "first_seen_date": pd.to_datetime([
                "2020-01-01", "2020-01-01", "2020-01-06", "2020-01-07",
                "2020-01-15", "2020-01-19", "2019-12-01",
            ]),
        })
        self.events = pd.DataFrame([
            ("u1", "Z", "2019-12-31"),  # Outside configured history.
            ("u1", "A", "2020-01-01"),
            ("u1", "B", "2020-01-06"),
            ("u1", "B", "2020-01-06"),  # Repeated raw purchase record.
            ("u1", "C", "2020-01-06"),  # Same-day positive, no ordering.
            ("u1", "D", "2020-01-07"),
            ("u1", "E", "2020-01-15"),
            ("u1", "F", "2020-01-19"),
            ("u1", "OUTSIDE", "2020-01-20"),
            ("u2", "A", "2020-01-06"),
            ("u2", "Z", "2020-01-15"),  # Unknown outcome to Jan 6 example.
            ("future_only_user", "B", "2020-01-20"),
        ], columns=["user_id", "item_id", "event_date"])
        self.events["event_date"] = pd.to_datetime(self.events["event_date"])
        self.dates = {
            "history_start": "2020-01-01",
            "train_start": "2020-01-06",
            "train_end": "2020-01-20",
        }
        self.settings = {
            "embedding_dim": 4,
            "batch_size": 4,
            "epochs": 3,
            "learning_rate": 0.03,
            "l2": 0.0001,
            "seed": 42,
            "device": "cpu",
            "num_threads": 1,
        }

    def prepare(self, events=None, catalog=None, **dates):
        return prepare_bpr_examples(
            self.events if events is None else events,
            self.catalog if catalog is None else catalog,
            **{**self.dates, **dates},
        )

    @staticmethod
    def tiny_fixture():
        catalog = pd.DataFrame({
            "item_id": ["A", "B"],
            "first_seen_date": pd.to_datetime(["2020-01-01", "2020-01-06"]),
        })
        events = pd.DataFrame({
            "user_id": ["u1"], "item_id": ["B"],
            "event_date": pd.to_datetime(["2020-01-06"]),
        })
        return events, catalog

    def train_tiny(self, **settings):
        events, catalog = self.tiny_fixture()
        checkpoint, log = train_bpr(
            events, catalog, history_start="2020-01-01",
            train_start="2020-01-06", train_end="2020-01-13",
            settings={**self.settings, **settings},
        )
        return checkpoint, log, catalog

    def test_negatives_obey_date_history_and_all_same_day_positive_exclusions(self):
        prepared = self.prepare()
        early = [
            example for example in prepared.examples
            if prepared.user_ids[example.user_index] == "u1"
            and example.event_date == "2020-01-06"
        ]
        self.assertEqual({prepared.item_ids[row.item_index] for row in early}, {"B", "C"})
        self.assertEqual(len(early), 2)
        # A is prior history, B/C are same-day targets, and D/E/F are not yet
        # globally observed. Z is allowed because its purchase is before history_start.
        sampled = sample_negatives(prepared, early * 25, np.random.default_rng(11))
        self.assertEqual({prepared.item_ids[index] for index in sampled.tolist()}, {"Z"})

        all_rows = list(prepared.examples) * 5
        samples = sample_negatives(prepared, all_rows, np.random.default_rng(12))
        for example, negative in zip(all_rows, samples.tolist()):
            self.assertNotIn(negative, example.excluded_item_indices)
            self.assertLess(prepared.item_first_seen_dates[negative], example.event_date)

    def test_later_positive_is_not_used_to_exclude_an_earlier_negative(self):
        original = self.prepare()
        earlier = next(
            row for row in original.examples
            if original.user_ids[row.user_index] == "u2"
            and row.event_date == "2020-01-06"
        )
        z_index = original.item_ids.index("Z")
        self.assertNotIn(z_index, earlier.excluded_item_indices)
        sampled = sample_negatives(original, [earlier] * 100, np.random.default_rng(42))
        self.assertIn(z_index, sampled.tolist())

        changed = self.events.copy()
        changed.loc[
            changed["user_id"].eq("u2") & changed["event_date"].eq(pd.Timestamp("2020-01-15")),
            "item_id",
        ] = "D"
        modified = self.prepare(events=changed)
        same_example = next(
            row for row in modified.examples
            if modified.user_ids[row.user_index] == "u2"
            and row.event_date == "2020-01-06"
        )
        self.assertEqual(earlier, same_example)
        self.assertEqual(
            sample_negatives(original, [earlier] * 20, np.random.default_rng(9)).tolist(),
            sample_negatives(modified, [same_example] * 20, np.random.default_rng(9)).tolist(),
        )

    def test_positive_records_deduplicate_and_future_only_users_are_excluded(self):
        prepared = self.prepare()
        self.assertEqual(prepared.user_ids, ["u1", "u2"])
        self.assertEqual(prepared.counts["raw_A_purchase_records"], 8)
        self.assertEqual(prepared.counts["unique_A_positive_examples"], 7)
        self.assertEqual(prepared.counts["usable_training_examples"], 7)
        self.assertTrue(all("2020-01-06" <= row.event_date < "2020-01-20" for row in prepared.examples))
        # A first-observed-on-the-target-date product remains a valid positive.
        self.assertIn("C", {prepared.item_ids[row.item_index] for row in prepared.examples})

    def test_examples_without_negatives_are_counted_and_all_skipped_training_fails(self):
        catalog = self.tiny_fixture()[1]
        events = pd.DataFrame([
            ("u1", "A", pd.Timestamp("2020-01-01")),
            ("u1", "B", pd.Timestamp("2020-01-06")),
            ("u2", "B", pd.Timestamp("2020-01-06")),
        ], columns=["user_id", "item_id", "event_date"])
        prepared = self.prepare(events=events, catalog=catalog, train_end="2020-01-13")
        self.assertEqual(prepared.counts["skipped_no_eligible_negatives"], 1)
        self.assertEqual(prepared.counts["usable_training_examples"], 1)
        with self.assertRaisesRegex(ValueError, "negative"):
            self.prepare(events=events.loc[events["user_id"].eq("u1")], catalog=catalog, train_end="2020-01-13")

    def test_tiny_training_has_finite_decreasing_loss_and_supported_item_mask(self):
        checkpoint, log, _ = self.train_tiny(epochs=12, learning_rate=0.05)
        self.assertTrue(np.isfinite(log["mean_loss"]).all())
        self.assertTrue(log["runtime_seconds"].ge(0).all())
        self.assertLess(log["mean_loss"].iloc[-1], log["mean_loss"].iloc[0])
        self.assertEqual(checkpoint["trained_item_mask"].tolist(), [False, True])
        self.assertEqual(checkpoint["trained_user_mask"].tolist(), [True])
        self.assertTrue(all(torch.isfinite(value).all() for value in checkpoint["model_state_dict"].values()))

    def test_training_is_deterministic_after_input_shuffle_and_future_changes(self):
        first, _ = train_bpr(self.events, self.catalog, settings=self.settings, **self.dates)
        modified_events = self.events.sample(frac=1, random_state=4).reset_index(drop=True)
        future = modified_events["event_date"].ge(pd.Timestamp(self.dates["train_end"]))
        modified_events.loc[future, "user_id"] = "a_new_future_only_user"
        modified_events.loc[future, "item_id"] = "NEW_FUTURE_ITEM"
        second, _ = train_bpr(
            modified_events, self.catalog.sample(frac=1, random_state=5),
            settings=self.settings, **self.dates,
        )
        self.assertEqual(first["user_ids"], second["user_ids"])
        self.assertEqual(first["item_ids"], second["item_ids"])
        self.assertEqual(first["training_counts"], second["training_counts"])
        for name in first["model_state_dict"]:
            torch.testing.assert_close(first["model_state_dict"][name], second["model_state_dict"][name], rtol=0, atol=0)

    def test_checkpoint_roundtrip_uses_fallback_for_unknown_and_unsupported_items(self):
        checkpoint, _, catalog = self.train_tiny()
        checkpoint["provenance"] = {"fixture": "same-data"}
        fallback = FixedFallback(["A", "B"])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save(checkpoint, path)
            model = MatrixFactorizationRetriever.from_checkpoint(
                path, catalog, fallback,
                expected_provenance={"fixture": "same-data"},
                expected_settings=self.settings,
            )
            known = model.retrieve({"user_id": "u1"}, "2020-01-13", 2)
            self.assertEqual([item for item, _ in known], ["B", "A"])
            self.assertGreater(known[0][1], known[1][1])
            self.assertTrue(all(np.isfinite(score) for _, score in known))
            unknown = model.retrieve({"user_id": "unknown"}, "2020-01-13", 2)
            self.assertEqual([item for item, _ in unknown], ["A", "B"])
            self.assertGreater(fallback.calls, 0)
            with self.assertRaisesRegex(ValueError, "cutoff"):
                model.retrieve({"user_id": "u1"}, "2020-01-12", 1)

    def test_scoring_ties_are_stable_and_repeat_purchases_remain_eligible(self):
        catalog = pd.DataFrame({
            "item_id": ["A", "B", "C"],
            "first_seen_date": pd.to_datetime(["2020-01-01", "2020-01-06", "2020-01-06"]),
        })
        events = pd.DataFrame({
            "user_id": ["u1", "u1"], "item_id": ["B", "C"],
            "event_date": pd.to_datetime(["2020-01-06", "2020-01-06"]),
        })
        checkpoint, _ = train_bpr(
            events, catalog, history_start="2020-01-01", train_start="2020-01-06",
            train_end="2020-01-13", settings=self.settings,
        )
        for tensor in checkpoint["model_state_dict"].values():
            tensor.zero_()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save(checkpoint, path)
            model = MatrixFactorizationRetriever.from_checkpoint(path, catalog, FixedFallback(["A", "B", "C"]))
            result = model.retrieve({"user_id": "u1", "history": events}, "2020-01-13", 2)
            self.assertEqual([item for item, _ in result], ["B", "C"])

    def test_checkpoint_rejects_incompatible_provenance_settings_and_catalog(self):
        checkpoint, _, catalog = self.train_tiny()
        checkpoint["provenance"] = {"fixture": "original"}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save(checkpoint, path)
            fallback = FixedFallback(["A", "B"])
            with self.assertRaisesRegex(ValueError, "provenance"):
                MatrixFactorizationRetriever.from_checkpoint(path, catalog, fallback, expected_provenance={"fixture": "changed"})
            with self.assertRaisesRegex(ValueError, "settings"):
                MatrixFactorizationRetriever.from_checkpoint(path, catalog, fallback, expected_settings={**self.settings, "seed": 99})
            changed_catalog = catalog.copy()
            changed_catalog.loc[0, "first_seen_date"] = pd.Timestamp("2020-01-02")
            with self.assertRaisesRegex(ValueError, "catalog"):
                MatrixFactorizationRetriever.from_checkpoint(path, changed_catalog, fallback)

    def test_checkpoint_rejects_nonfinite_embeddings_bad_shapes_and_empty_masks(self):
        original, _, catalog = self.train_tiny()
        corruptions = {
            "nonfinite": lambda state: state["model_state_dict"]["user_embeddings.weight"].fill_(float("nan")),
            "shape": lambda state: state["model_state_dict"].update({"item_embeddings.weight": torch.zeros(3, 4)}),
            "mask": lambda state: state["trained_item_mask"].fill_(False),
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            for name, corrupt in corruptions.items():
                with self.subTest(corruption=name):
                    checkpoint = deepcopy(original)
                    corrupt(checkpoint)
                    torch.save(checkpoint, path)
                    with self.assertRaises(ValueError):
                        MatrixFactorizationRetriever.from_checkpoint(path, catalog, FixedFallback(["A", "B"]))

    def test_invalid_training_dates_and_non_cpu_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            self.prepare(train_end="2020-01-06")
        with self.assertRaises(ValueError):
            self.train_tiny(device="cuda")


if __name__ == "__main__":
    unittest.main()
