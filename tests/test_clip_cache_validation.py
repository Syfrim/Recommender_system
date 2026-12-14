"""Validate tiny synthetic caches without downloading models or using a GPU."""

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import verify_clip_cache as verifier


class ClipCacheValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.source_sha = "a" * 64
        self.original = {
            "item_ids.npy": np.array(["001", "002", "003"], dtype="U3"),
            "image_embeddings.npy": np.array([
                [1, 0, 0], [0, 1, 0], [0, 0, 0],
            ], dtype=np.float32),
            "text_embeddings.npy": np.array([
                [0, 1, 0], [0, 0, 0], [0, 0, 1],
            ], dtype=np.float32),
            "image_available.npy": np.array([True, True, False]),
            "text_available.npy": np.array([True, False, True]),
            "image_status.npy": np.array(["ok", "ok", "missing"], dtype="U10"),
        }
        self.write_cache()

    def write_cache(self, arrays=None, manifest_changes=None):
        arrays = deepcopy(self.original) if arrays is None else arrays
        for name, array in arrays.items():
            np.save(self.cache / name, array)
        ids = arrays["item_ids.npy"].tolist()
        self.manifest = {
            "schema_version": 1, "complete": True, "mode": "full",
            "n_items": 3, "embedding_dim": 3,
            "source_articles_sha256": self.source_sha,
            "item_order_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
            "encoder": {"model_name": "synthetic", "pretrained": "test", "weights_sha256": "b" * 64},
            "packages": {"numpy": np.__version__},
            "counts": {
                "image_available": int(np.count_nonzero(arrays["image_available.npy"])),
                "text_available": int(np.count_nonzero(arrays["text_available.npy"])),
                "missing_images": int(np.count_nonzero(arrays["image_status.npy"] == "missing")),
                "unreadable_images": int(np.count_nonzero(arrays["image_status.npy"] == "unreadable")),
            },
            "files": {
                name: self.fingerprint(self.cache / name) for name in verifier.ARRAY_FILES
            },
        }
        if manifest_changes:
            self.manifest.update(manifest_changes)
        self.write_manifest()

    def write_manifest(self):
        (self.cache / "feature_manifest.json").write_text(
            json.dumps(self.manifest), encoding="utf-8",
        )

    @staticmethod
    def fingerprint(path):
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}

    def validate(self, **kwargs):
        return verifier.validate_cache(self.cache, **kwargs)

    def test_full_cache_validates_ids_source_catalog_and_counts_without_rewriting_files(self):
        before = {path.name: self.fingerprint(path) for path in self.cache.iterdir()}
        result = self.validate(
            expected_articles_sha256=self.source_sha,
            expected_item_ids=["003", "001", "002"], catalog_item_ids=["001", "003"],
        )
        self.assertEqual(result["n_items"], 3)
        self.assertEqual(result["embedding_dim"], 3)
        self.assertEqual(result["catalog_items"], 2)
        self.assertEqual(result["counts"], self.manifest["counts"])
        self.assertEqual(result["verified_files"], 6)
        self.assertEqual(before, {path.name: self.fingerprint(path) for path in self.cache.iterdir()})

    def test_preview_and_incomplete_outputs_are_rejected(self):
        for changes in [{"mode": "preview"}, {"complete": False}, {"complete": 1}]:
            with self.subTest(changes=changes):
                self.write_cache(manifest_changes=changes)
                with self.assertRaises(ValueError):
                    self.validate()

    def test_source_checksum_and_full_metadata_item_set_must_match(self):
        with self.assertRaisesRegex(ValueError, "source articles checksum"):
            self.validate(expected_articles_sha256="c" * 64)
        for expected in [["1", "2", "3"], ["001", "002"], ["001", "002", "003", "004"]]:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ValueError, "full prepared item table"):
                    self.validate(expected_item_ids=expected)

    def test_catalog_must_be_a_subset_of_cached_items(self):
        with self.assertRaisesRegex(ValueError, "benchmark catalog"):
            self.validate(catalog_item_ids=["001", "999"])

    def test_item_ids_must_be_unique_sorted_canonical_strings(self):
        for ids in [
            ["002", "001", "003"], ["001", "001", "003"],
            ["001", "002", "003 "], ["001", "002", "003\n"],
        ]:
            with self.subTest(ids=ids):
                arrays = deepcopy(self.original)
                arrays["item_ids.npy"] = np.array(ids)
                self.write_cache(arrays)
                with self.assertRaises(ValueError):
                    self.validate()

    def test_order_hash_is_checked_independently_of_file_hash(self):
        self.manifest["item_order_sha256"] = "d" * 64
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Item-order checksum"):
            self.validate()

    def test_numpy_object_arrays_are_rejected_without_pickle_loading(self):
        arrays = deepcopy(self.original)
        arrays["item_ids.npy"] = np.array(["001", "002", "003"], dtype=object)
        self.write_cache(arrays)
        with self.assertRaisesRegex(ValueError, "safely load"):
            self.validate()

    def test_file_hash_and_file_size_are_both_checked(self):
        path = self.cache / "image_embeddings.npy"
        original = path.read_bytes()
        changed = bytearray(original)
        changed[-1] ^= 1
        path.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.validate()
        path.write_bytes(original + b"extra")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.validate()

    def test_missing_array_file_is_rejected(self):
        # Renaming is confined to the explicitly known temporary fixture.
        path = self.cache / "text_embeddings.npy"
        path.rename(self.cache / "text_embeddings.missing")
        with self.assertRaisesRegex(ValueError, "Missing cache file"):
            self.validate()

    def test_embedding_shapes_and_all_array_dtypes_are_checked(self):
        variants = [
            ("image_embeddings.npy", np.zeros((3, 2), dtype=np.float32)),
            ("text_embeddings.npy", self.original["text_embeddings.npy"].astype(np.float64)),
            ("image_available.npy", np.array([1, 1, 0], dtype=np.uint8)),
            ("text_available.npy", np.array([[True, False, True]])),
            ("image_status.npy", np.array([b"ok", b"ok", b"missing"])),
            ("item_ids.npy", np.array([["001", "002", "003"]])),
        ]
        for name, replacement in variants:
            with self.subTest(filename=name, dtype=str(replacement.dtype), shape=replacement.shape):
                arrays = deepcopy(self.original)
                arrays[name] = replacement
                if name == "item_ids.npy":
                    # Keep the manifest's declared order digest valid so the
                    # validator reaches the array dimensionality check.
                    np.save(self.cache / name, replacement)
                    self.manifest["files"][name] = self.fingerprint(self.cache / name)
                    self.write_manifest()
                else:
                    self.write_cache(arrays)
                with self.assertRaises(ValueError):
                    self.validate()
                self.write_cache()

    def test_vectors_must_be_finite_unit_norm_and_zero_when_unavailable(self):
        for name, row, column, value, message in [
            ("image_embeddings.npy", 0, 0, np.nan, "nonfinite"),
            ("text_embeddings.npy", 2, 2, np.inf, "nonfinite"),
            ("image_embeddings.npy", 0, 0, 0.5, "unit-normalized"),
            ("text_embeddings.npy", 0, 1, 2.0, "unit-normalized"),
            ("image_embeddings.npy", 2, 0, 0.001, "nonzero vectors"),
            ("text_embeddings.npy", 1, 1, 0.001, "nonzero vectors"),
        ]:
            with self.subTest(filename=name, row=row, value=value):
                arrays = deepcopy(self.original)
                arrays[name][row, column] = value
                self.write_cache(arrays)
                with self.assertRaisesRegex(ValueError, message):
                    self.validate()

    def test_image_status_flags_and_manifest_counts_must_agree(self):
        for status in ["missing", "unknown"]:
            with self.subTest(status=status):
                arrays = deepcopy(self.original)
                arrays["image_status.npy"][0] = status
                self.write_cache(arrays)
                with self.assertRaises(ValueError):
                    self.validate()
        self.write_cache()
        self.manifest["counts"]["image_available"] = 3
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Manifest counts disagree"):
            self.validate()

    def test_unreadable_images_and_all_unavailable_modalities_are_valid_when_reported(self):
        arrays = deepcopy(self.original)
        arrays["image_status.npy"][2] = "unreadable"
        self.write_cache(arrays)
        self.assertEqual(self.validate()["counts"]["unreadable_images"], 1)
        for name in ["image_embeddings.npy", "text_embeddings.npy"]:
            arrays[name][:] = 0
        arrays["image_available.npy"][:] = False
        arrays["text_available.npy"][:] = False
        arrays["image_status.npy"][:] = "missing"
        self.write_cache(arrays)
        self.assertEqual(self.validate()["counts"], {
            "image_available": 0, "text_available": 0,
            "missing_images": 3, "unreadable_images": 0,
        })

    def test_chunked_validation_includes_the_last_partial_chunk(self):
        arrays = deepcopy(self.original)
        arrays["text_embeddings.npy"][2, 2] = 0.5
        self.write_cache(arrays)
        with patch.object(verifier, "CHUNK_ROWS", 2):
            with self.assertRaisesRegex(ValueError, "rows 2:3"):
                self.validate()

    def test_invalid_schema_dimension_and_count_types_are_rejected(self):
        for changes in [
            {"schema_version": 2}, {"schema_version": True},
            {"n_items": 0}, {"n_items": 4}, {"embedding_dim": False},
            {"embedding_dim": 4}, {"packages": {}},
        ]:
            with self.subTest(changes=changes):
                self.write_cache(manifest_changes=changes)
                with self.assertRaises(ValueError):
                    self.validate()

    def test_cli_uses_prepared_source_and_full_items_without_modifying_inputs(self):
        data = self.root / "prepared"
        benchmark = self.root / "benchmark"
        data.mkdir()
        benchmark.mkdir()
        config = {"data_dir": str(data), "benchmark_dir": str(benchmark)}
        config_path = self.root / "splits.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        (data / "manifest.json").write_text(json.dumps({
            "source_files": {"articles.csv": {"sha256": self.source_sha}},
        }), encoding="utf-8")
        pd.DataFrame({"item_id": ["001", "002", "003"]}).to_parquet(data / "items.parquet", index=False)
        pd.DataFrame({"item_id": ["001", "003"]}).to_parquet(benchmark / "catalog.parquet", index=False)
        before = {
            str(path.relative_to(self.root)): self.fingerprint(path)
            for path in self.root.rglob("*") if path.is_file()
        }
        with patch("sys.argv", [
            "verify_clip_cache", "--config", str(config_path), "--cache-dir", str(self.cache),
        ]), redirect_stdout(io.StringIO()) as output:
            verifier.main()
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["n_items"], 3)
        self.assertEqual(summary["catalog_items"], 2)
        self.assertEqual(before, {
            str(path.relative_to(self.root)): self.fingerprint(path)
            for path in self.root.rglob("*") if path.is_file()
        })


if __name__ == "__main__":
    unittest.main()
