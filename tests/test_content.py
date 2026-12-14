"""Synthetic checks for content profiles, modality ablations and exact retrieval."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from features.clip_cache import finalize_cache, item_order_sha256, resume_chunks, write_chunk
from retrieval.content import ClipFeatures, ContentRetriever


class FixedFallback:
    def __init__(self, ids):
        self.ids, self.calls = ids, 0

    def retrieve(self, context, cutoff, k):
        self.calls += 1
        return [(item, float(100 - rank)) for rank, item in enumerate(self.ids[:k])]


def store(ids, images, texts=None):
    images = np.asarray(images, dtype=np.float32)
    texts = images.copy() if texts is None else np.asarray(texts, dtype=np.float32)
    return ClipFeatures(
        ids, images, texts,
        np.linalg.norm(images, axis=1) > 0,
        np.linalg.norm(texts, axis=1) > 0,
    )


def context(rows, user="u1"):
    history = pd.DataFrame(rows, columns=["user_id", "item_id", "event_date"])
    history["event_date"] = pd.to_datetime(history["event_date"])
    return {"user_id": user, "history": history}


class ContentRetrievalTests(unittest.TestCase):
    def setUp(self):
        # Deliberately unsorted feature rows exercise explicit ID-to-row mapping.
        self.features = store(
            ["D", "H", "B", "A", "Z", "C"],
            [[0, 0], [1, 0], [0, 1], [1, 0], [0, 0], [-1, 0]],
            [[1, 0], [1, 0], [1, 0], [0, 1], [0, 0], [0, 1]],
        )
        self.catalog = pd.DataFrame({"item_id": ["Z", "C", "A", "D", "B"]})
        self.history = context([("u1", "H", "2020-01-05")])
        self.cutoff = "2020-01-16"

    def model(self, **settings):
        return ContentRetriever(
            self.features, self.catalog, history_start="2020-01-01", **settings,
        )

    def test_out_of_catalog_history_uses_correct_mapping_and_never_becomes_candidate(self):
        model = self.model(modality="image")
        result = model.retrieve(self.history, self.cutoff, 3)
        self.assertEqual([item for item, _ in result], ["A", "B", "C"])
        self.assertEqual([score for _, score in result], [1.0, 0.0, -1.0])
        self.assertNotIn("H", {item for item, _ in result})
        self.assertEqual(model.catalog_coverage, {
            "catalog_items": 5, "usable_content_items": 3,
            "unavailable_content_items": 2, "usable_content_fraction": 3 / 5,
        })

    def test_history_rechecks_owner_purchase_type_and_both_time_boundaries(self):
        rows = context([
            ("u1", "A", "2020-01-02"),  # Before history_start.
            ("u1", "B", "2020-01-03"),  # Included lower boundary.
            ("u2", "A", "2020-01-04"),  # Another user's purchase.
            ("u1", "A", "2020-01-04"),  # Click, not purchase.
            ("u1", "A", "2020-01-06"),  # Request day excluded.
            ("u1", "A", "2020-01-07"),
        ])
        rows["history"]["event_type"] = ["purchase", "purchase", "purchase", "click", "purchase", "purchase"]
        model = ContentRetriever(self.features, self.catalog, history_start="2020-01-03")
        before = model.retrieve(rows, "2020-01-06", 1)
        self.assertEqual(before, [("B", 1.0)])
        changed = {"user_id": "u1", "history": rows["history"].copy()}
        future = changed["history"]["event_date"].ge(pd.Timestamp("2020-01-06"))
        changed["history"].loc[future, "item_id"] = "FUTURE_NOT_IN_CACHE"
        self.assertEqual(model.retrieve(changed, "2020-01-06", 1), before)

    def test_duplicate_same_day_purchases_count_once_but_distinct_days_count_again(self):
        model = ContentRetriever(
            self.features, pd.DataFrame({"item_id": ["A", "B"]}), history_start="2020-01-01",
        )
        duplicate_rows = context([
            ("u1", "A", "2020-01-04"), ("u1", "A", "2020-01-04"),
            ("u1", "A", "2020-01-04"), ("u1", "B", "2020-01-05"),
        ])
        first = dict(model.retrieve(duplicate_rows, "2020-01-06", 2))
        self.assertAlmostEqual(first["A"], 1 / np.sqrt(2), places=6)
        self.assertAlmostEqual(first["B"], 1 / np.sqrt(2), places=6)
        two_days = context([
            ("u1", "A", "2020-01-03"), ("u1", "A", "2020-01-04"),
            ("u1", "B", "2020-01-05"),
        ])
        second = dict(model.retrieve(two_days, "2020-01-06", 2))
        self.assertAlmostEqual(second["A"], 2 / np.sqrt(5), places=6)
        self.assertAlmostEqual(second["B"], 1 / np.sqrt(5), places=6)

    def test_recency_weighting_changes_profile_with_a_known_half_life(self):
        history = context([("u1", "A", "2020-01-01"), ("u1", "B", "2020-01-15")])
        uniform = self.model(history_weighting="uniform").retrieve(history, self.cutoff, 2)
        recency = self.model(history_weighting="recency", half_life_days=7).retrieve(history, self.cutoff, 2)
        self.assertEqual([item for item, _ in uniform], ["A", "B"])
        self.assertEqual([item for item, _ in recency], ["B", "A"])
        # The older purchase is two half-lives older: weights are proportional 1:4.
        self.assertAlmostEqual(dict(recency)["A"], 1 / np.sqrt(17), places=6)
        self.assertAlmostEqual(dict(recency)["B"], 4 / np.sqrt(17), places=6)

    def test_recency_rescaling_avoids_false_empty_profiles_for_very_old_history(self):
        history = context([("u1", "A", "1900-01-01"), ("u1", "B", "1900-01-02")])
        model = ContentRetriever(
            self.features, self.catalog, history_start="1900-01-01",
            history_weighting="recency", half_life_days=0.1,
        )
        self.assertEqual(model.retrieve(history, "2020-01-16", 1)[0][0], "B")
        self.assertEqual(model.retrieval_stats["profile_fallback_requests"], 0)

    def test_combined_fusion_uses_text_for_missing_images_and_normalizes_weights(self):
        combined = self.model(modality="combined", image_weight=0.8)
        result = combined.retrieve(self.history, self.cutoff, 4)
        self.assertEqual([item for item, _ in result], ["D", "A", "B", "C"])
        self.assertAlmostEqual(dict(result)["D"], 1.0)
        self.assertAlmostEqual(dict(result)["A"], 0.8 / np.sqrt(0.8**2 + 0.2**2), places=6)
        other = self.model(modality="combined", image_weight=0.2)
        self.assertEqual([item for item, _ in other.retrieve(self.history, self.cutoff, 3)], ["D", "B", "A"])

    def test_single_modalities_never_consume_the_other_modality(self):
        features = store(["I", "T"], [[1, 0], [0, 0]], [[0, 0], [0, 1]])
        catalog = pd.DataFrame({"item_id": ["I", "T"]})
        image_fallback = FixedFallback(["I", "T"])
        image = ContentRetriever(features, catalog, history_start="2020-01-01", modality="image", fallback=image_fallback)
        self.assertEqual(image.retrieve(context([("u1", "T", "2020-01-02")]), self.cutoff, 1)[0][0], "I")
        self.assertEqual(image_fallback.calls, 1)
        self.assertEqual(image.retrieval_stats["profile_fallback_requests"], 1)
        text_fallback = FixedFallback(["T", "I"])
        text = ContentRetriever(features, catalog, history_start="2020-01-01", modality="text", fallback=text_fallback)
        self.assertEqual(text.retrieve(context([("u1", "I", "2020-01-02")]), self.cutoff, 1)[0][0], "T")
        self.assertEqual(text_fallback.calls, 1)
        combined = ContentRetriever(features, catalog, history_start="2020-01-01", modality="combined")
        for item in ["I", "T"]:
            self.assertEqual(combined.retrieve(context([("u1", item, "2020-01-02")]), self.cutoff, 1)[0][0], item)

    def test_zero_fusion_vectors_are_excluded_and_cancelled_profiles_fall_back(self):
        features = store(
            ["H", "X", "Y"], [[1, 0], [1, 0], [0, 0]],
            [[1, 0], [-1, 0], [0, 1]],
        )
        model = ContentRetriever(
            features, pd.DataFrame({"item_id": ["X", "Y"]}),
            history_start="2020-01-01", modality="combined", fallback=FixedFallback(["X", "Y"]),
        )
        result = model.retrieve(context([("u1", "H", "2020-01-02")]), self.cutoff, 2)
        self.assertEqual([item for item, _ in result], ["Y", "X"])
        self.assertEqual(result[0][1], 0.0)  # Zero cosine is valid for a nonzero item vector.
        self.assertLess(result[1][1], result[0][1])
        self.assertEqual(model.catalog_coverage["usable_content_items"], 1)
        fallback = FixedFallback(["Z", "A", "B", "C", "D"])
        cancelled = self.model(fallback=fallback)
        result = cancelled.retrieve(
            context([("u1", "A", "2020-01-03"), ("u1", "C", "2020-01-04")]), self.cutoff, 1,
        )
        self.assertEqual(result[0][0], "Z")
        self.assertEqual(cancelled.retrieval_stats["profile_fallback_requests"], 1)

    def test_fallback_fills_content_shortfalls_below_even_negative_primary_scores(self):
        fallback = FixedFallback(["D", "Z", "A", "B", "C"])
        model = self.model(fallback=fallback)
        result = model.retrieve(self.history, self.cutoff, 5)
        self.assertEqual([item for item, _ in result], ["A", "B", "C", "D", "Z"])
        self.assertLess(result[3][1], -1.0)
        self.assertGreater(result[3][1], result[4][1])
        self.assertEqual(model.retrieval_stats, {
            "requests": 1, "fallback_requests": 1, "profile_fallback_requests": 0,
            "catalog_fill_requests": 1, "primary_candidates_returned": 3,
            "fallback_candidates_returned": 2,
        })

    def test_unknown_or_empty_history_uses_fallback_and_repeat_items_stay_eligible(self):
        model = self.model(fallback=FixedFallback(["D", "Z", "A", "B", "C"]))
        for history in [context([]), context([("u1", "UNKNOWN", "2020-01-02")])]:
            self.assertEqual(model.retrieve(history, self.cutoff, 1)[0][0], "D")
        repeated = model.retrieve(context([("u1", "A", "2020-01-02")]), self.cutoff, 1)
        self.assertEqual(repeated, [("A", 1.0)])
        self.assertEqual(model.retrieval_stats["profile_fallback_requests"], 2)

    def test_top_k_boundary_ties_use_item_ids_independently_of_input_order(self):
        features = store(["D", "H", "B", "A", "C"], [[1, 0]] * 5)
        for ids in [["D", "C", "B", "A"], ["B", "D", "A", "C"]]:
            model = ContentRetriever(features, pd.DataFrame({"item_id": ids}), history_start="2020-01-01")
            self.assertEqual(model.retrieve(self.history, self.cutoff, 2), [("A", 1.0), ("B", 1.0)])

    def test_bad_feature_alignment_masks_norms_and_values_are_rejected(self):
        image = np.asarray([[1, 0], [0, 0]], dtype=np.float32)
        text = np.asarray([[0, 1], [1, 0]], dtype=np.float32)
        valid = (["A", "B"], image, text, np.asarray([True, False]), np.asarray([True, True]))
        invalid = [
            (["A", "A"], image, text, valid[3], valid[4]),
            (["A"], image, text, valid[3], valid[4]),
            (valid[0], image, text[:, :1], valid[3], valid[4]),
            (valid[0], image, text, np.asarray([1, 0]), valid[4]),
            (valid[0], np.asarray([[np.nan, 0], [0, 0]], dtype=np.float32), text, valid[3], valid[4]),
            (valid[0], np.asarray([[2, 0], [0, 0]], dtype=np.float32), text, valid[3], valid[4]),
            (valid[0], np.asarray([[1, 0], [1, 0]], dtype=np.float32), text, valid[3], valid[4]),
        ]
        for index, arguments in enumerate(invalid):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    ClipFeatures(*arguments)

    def test_invalid_model_settings_missing_catalog_ids_and_bad_fallback_are_rejected(self):
        for settings in [
            {"modality": "invalid"}, {"history_weighting": "invalid"},
            {"image_weight": 0}, {"image_weight": 1}, {"image_weight": np.nan},
            {"half_life_days": 0}, {"half_life_days": float("inf")},
        ]:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    self.model(**settings)
        with self.assertRaisesRegex(ValueError, "missing"):
            ContentRetriever(self.features, pd.DataFrame({"item_id": ["UNKNOWN"]}), history_start="2020-01-01")
        model = self.model(fallback=FixedFallback(["OUTSIDE_CATALOG"]))
        with self.assertRaisesRegex(ValueError, "outside"):
            model.retrieve(context([]), self.cutoff, 1)

    def test_zero_k_and_explicit_model_or_store_close(self):
        model = self.model()
        self.assertEqual(model.retrieve(self.history, self.cutoff, 0), [])
        self.assertEqual(model.retrieval_stats["requests"], 0)
        model.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.retrieve(self.history, self.cutoff, 1)
        other = self.model()
        self.features.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            other.retrieve(self.history, self.cutoff, 1)

    def test_validated_cache_uses_read_only_memmaps_and_closes_owned_files(self):
        ids = ["0001", "0002"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity = {
                "schema_version": 1, "mode": "full", "n_items": 2, "embedding_dim": 2,
                "source_articles_sha256": "a" * 64, "item_order_sha256": item_order_sha256(ids),
                "encoder": {"model_name": "fixture", "pretrained": "fixture"},
                "packages": {"numpy": np.__version__}, "chunk_size": 2,
            }
            resume_chunks(root, None, identity, ids)
            arrays = {
                "item_ids": np.asarray(ids),
                "image_embeddings": np.asarray([[1, 0], [0, 0]], dtype=np.float32),
                "text_embeddings": np.asarray([[0, 1], [1, 0]], dtype=np.float32),
                "image_available": np.asarray([True, False]),
                "text_available": np.asarray([True, True]),
                "image_status": np.asarray(["ok", "missing"]),
            }
            write_chunk(root / "chunks" / "chunk_000000.npz", arrays, identity, 0)
            finalize_cache(root, identity, ids)
            with ClipFeatures.from_cache(
                root, expected_articles_sha256="a" * 64,
                expected_item_ids=ids, catalog_item_ids=["0001"],
            ) as features:
                self.assertIsInstance(features.image_embeddings, np.memmap)
                self.assertFalse(features.image_embeddings.flags.writeable)
                self.assertEqual(features.validation_summary["verified_files"], 6)
                self.assertEqual(features.validation_summary["encoder"]["model_name"], "fixture")
                expected_hash = hashlib.sha256((root / "feature_manifest.json").read_bytes()).hexdigest()
                self.assertEqual(features.validation_summary["feature_manifest_sha256"], expected_hash)
                mappings = [array._mmap for array in features._owned_maps]
                with ContentRetriever(features, pd.DataFrame({"item_id": ["0001"]}), history_start="2020-01-01") as model:
                    self.assertEqual(model.retrieve(context([("u1", "0001", "2020-01-02")]), self.cutoff, 1), [("0001", 1.0)])
            self.assertTrue(all(mapping.closed for mapping in mappings))
            features.close()  # Idempotent close.
            (root / "image_embeddings.npy").rename(root / "closed_image_embeddings.npy")


if __name__ == "__main__":
    unittest.main()
