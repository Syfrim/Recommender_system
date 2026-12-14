"""Pure encoding-cache tests: no Torch/OpenCLIP imports, models or downloads."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from features.clip_cache import (
    ARRAY_FILES,
    PRECISION,
    TEXT_TEMPLATE,
    _ImageDataset,
    _stable_repr,
    finalize_cache,
    item_order_sha256,
    load_chunk,
    load_items,
    normalize_embeddings,
    pack_cache,
    resume_chunks,
    sha256_file,
    write_chunk,
)


class ClipCacheTests(unittest.TestCase):
    def setUp(self):
        self.ids = ["0001", "0002", "0003"]
        self.arrays = {
            "item_ids": np.asarray(self.ids, dtype="<U4"),
            "image_embeddings": np.asarray([[1, 0], [0, 0], [0, 0]], dtype=np.float32),
            "text_embeddings": np.asarray([[0, 1], [0.6, 0.8], [0, 0]], dtype=np.float32),
            "image_available": np.asarray([True, False, False], dtype=np.bool_),
            "text_available": np.asarray([True, True, False], dtype=np.bool_),
            "image_status": np.asarray(["ok", "missing", "unreadable"], dtype="<U10"),
        }
        self.identity = {
            "schema_version": 1,
            "mode": "full",
            "n_items": 3,
            "embedding_dim": 2,
            "source_articles_sha256": "a" * 64,
            "item_order_sha256": item_order_sha256(self.ids),
            "encoder": {
                "model_name": "fixture", "pretrained": "fixture-paired-weights",
                "weights_sha256": "b" * 64, "preprocess": "resize+normalize",
                "tokenizer": "fixture tokenizer/version1", "text_template": TEXT_TEMPLATE,
                "precision": PRECISION, "normalization": "l2",
            },
            "packages": {"numpy": np.__version__},
            "chunk_size": 2,
        }

    def write_chunks(self, output_dir, count=2):
        resume_chunks(output_dir, None, self.identity, self.ids)
        for index, start in enumerate(range(0, len(self.ids), 2)):
            if index >= count:
                break
            arrays = {name: value[start:start + 2].copy() for name, value in self.arrays.items()}
            write_chunk(Path(output_dir) / "chunks" / f"chunk_{index:06d}.npz", arrays, self.identity, start)

    def test_normalization_preserves_alignment_and_zeros_unavailable_rows(self):
        actual = normalize_embeddings(
            np.asarray([[3, 4], [8, 9], [0, 2]], dtype=np.float32),
            np.asarray([True, False, True]),
        )
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, [[0.6, 0.8], [0, 0], [0, 1]], atol=1e-7)
        self.assertTrue(np.isfinite(actual).all())

    def test_normalization_rejects_nonfinite_rows_and_zero_available_vectors(self):
        for values, mask in [
            ([[np.nan, 0]], [False]),
            ([[np.inf, 1]], [True]),
            ([[0, 0]], [True]),
        ]:
            with self.subTest(values=values, mask=mask):
                with self.assertRaises(ValueError):
                    normalize_embeddings(np.asarray(values, dtype=np.float32), np.asarray(mask))

    def test_article_loading_preserves_ids_and_preview_is_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = ["0101234567", "0000000002", "0000000001", "0200000001", "0000000003"]
            pd.DataFrame({
                "article_id": ids, "prod_name": [" Top ", "Trousers", None, "Hat", "Coat"],
                "detail_desc": [None] * 5, "product_type_name": ["Garment"] * 5,
                "product_group_name": ["Clothes"] * 5, "colour_group_name": ["Blue"] * 5,
            }).to_csv(root / "articles.csv", index=False)
            full = load_items(root, "full")
            self.assertEqual(full["item_id"].tolist(), sorted(ids))
            self.assertTrue(full["description"].eq("").all())
            self.assertEqual(full.loc[full["item_id"].eq("0101234567"), "product_name"].item(), "Top")
            first = load_items(root, "preview", 3)
            second = load_items(root, "preview", 3)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(len(first), 3)
            self.assertEqual(first["item_id"].tolist(), sorted(first["item_id"]))
            self.assertTrue(set(first["item_id"]).issubset(ids))
            # No transactions CSV is present or needed by this helper.

    def test_duplicate_article_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pd.DataFrame({
                "article_id": ["0001", "0001"], "prod_name": ["A", "B"],
                "detail_desc": ["", ""], "product_type_name": ["", ""],
                "product_group_name": ["", ""], "colour_group_name": ["", ""],
            }).to_csv(root / "articles.csv", index=False)
            with self.assertRaisesRegex(ValueError, "unique"):
                load_items(root, "full")

    def test_image_reader_distinguishes_missing_unreadable_and_valid_rows(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "images" / "000"
            images.mkdir(parents=True)
            Image.new("RGB", (8, 8), color="red").save(images / "0001.jpg")
            (images / "0003.jpg").write_bytes(b"not an image")
            reader = _ImageDataset(root, self.ids, lambda image: np.asarray(image))
            index, image, status = reader[0]
            self.assertEqual((index, status), (0, "ok"))
            self.assertEqual(image.shape, (8, 8, 3))
            self.assertEqual(reader[1], (1, None, "missing"))
            self.assertEqual(reader[2], (2, None, "unreadable"))

    def test_preprocessing_errors_propagate_instead_of_becoming_missing_images(self):
        from PIL import Image
        def fail_preprocess(image):
            raise RuntimeError("preprocess failure")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "images" / "000"
            images.mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(images / "0001.jpg")
            reader = _ImageDataset(root, ["0001"], fail_preprocess)
            with self.assertRaisesRegex(RuntimeError, "preprocess failure"):
                reader[0]

    def test_chunk_roundtrip_checks_exact_ids_and_start_position(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "full"
            self.write_chunks(output)
            path = output / "chunks" / "chunk_000000.npz"
            actual = load_chunk(path, self.identity, self.ids[:2], 0)
            for name in self.arrays:
                np.testing.assert_array_equal(actual[name], self.arrays[name][:2])
            with self.assertRaisesRegex(ValueError, "alignment"):
                load_chunk(path, self.identity, self.ids[:2][::-1], 0)
            with self.assertRaisesRegex(ValueError, "index"):
                load_chunk(path, self.identity, self.ids[:2], 2)
            self.assertFalse(list((output / "chunks").glob("*.tmp")))

    def test_resume_identity_rejects_source_model_preprocessing_and_mode_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "full"
            self.write_chunks(output)
            path = output / "chunks" / "chunk_000000.npz"
            changes = [
                ("source_articles_sha256", "different source"),
                ("item_order_sha256", "different order"),
                ("embedding_dim", 3), ("mode", "preview"),
                ("weights_sha256", "different weights"), ("preprocess", "different resize"),
                ("tokenizer", "different tokenizer"), ("text_template", "different template"),
                ("precision", "different precision"),
            ]
            for key, value in changes:
                with self.subTest(key=key):
                    changed = deepcopy(self.identity)
                    target = changed["encoder"] if key in changed["encoder"] else changed
                    target[key] = value
                    with self.assertRaisesRegex(ValueError, "identity"):
                        load_chunk(path, changed, self.ids[:2], 0)

    def test_invalid_chunk_values_are_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            for problem in ["nan", "masked_nonzero", "not_normalized", "status"]:
                with self.subTest(problem=problem):
                    arrays = {name: value.copy() for name, value in self.arrays.items()}
                    if problem == "nan":
                        arrays["text_embeddings"][0, 0] = np.nan
                    elif problem == "masked_nonzero":
                        arrays["image_embeddings"][1, 0] = 1
                    elif problem == "not_normalized":
                        arrays["image_embeddings"][0, 0] = 2
                    else:
                        arrays["image_status"][1] = "ok"
                    with self.assertRaises(ValueError):
                        write_chunk(Path(temporary) / "invalid.npz", arrays, self.identity, 0)

    def test_resume_copies_checked_chunks_without_modifying_saved_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "saved" / "full", root / "working" / "full"
            self.write_chunks(source)
            original = {path.name: sha256_file(path) for path in (source / "chunks").iterdir()}
            resume_chunks(destination, root / "saved", self.identity, self.ids)
            for name, fingerprint in original.items():
                self.assertEqual(sha256_file(source / "chunks" / name), fingerprint)
                if name.endswith(".npz"):
                    self.assertEqual(sha256_file(destination / "chunks" / name), fingerprint)
            changed = deepcopy(self.identity)
            changed["mode"] = "preview"
            with self.assertRaisesRegex(ValueError, "identity"):
                resume_chunks(root / "wrong", source, changed, self.ids)

    def test_final_arrays_keep_missing_rows_aligned_and_fingerprint_six_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "full"
            self.write_chunks(output)
            manifest = finalize_cache(output, self.identity, self.ids)
            self.assertTrue(manifest["complete"])
            self.assertEqual(set(manifest["files"]), set(ARRAY_FILES))
            self.assertEqual(manifest["counts"], {
                "image_available": 1, "text_available": 2,
                "missing_images": 1, "unreadable_images": 1,
            })
            for filename in ARRAY_FILES:
                actual = np.load(output / filename, allow_pickle=False)
                np.testing.assert_array_equal(actual, self.arrays[Path(filename).stem])
                self.assertEqual(manifest["files"][filename]["sha256"], sha256_file(output / filename))
                self.assertEqual(manifest["files"][filename]["bytes"], (output / filename).stat().st_size)
            self.assertEqual(manifest["item_order_sha256"], item_order_sha256(self.ids))

    def test_packing_excludes_resume_chunks_and_includes_optional_gallery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "full"
            self.write_chunks(output)
            finalize_cache(output, self.identity, self.ids)
            (output / "neighbors_preview.jpg").write_bytes(b"gallery fixture")
            packed = pack_cache(output, root / "cache.zip")
            with zipfile.ZipFile(packed) as archive:
                self.assertEqual(set(archive.namelist()), {*ARRAY_FILES, "feature_manifest.json", "neighbors_preview.jpg"})
                self.assertFalse(any("chunks" in name for name in archive.namelist()))

    def test_incomplete_or_tampered_caches_cannot_be_packed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "full"
            output.mkdir()
            (output / "feature_manifest.json").write_text(json.dumps({"complete": False}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                pack_cache(output, root / "incomplete.zip")
            self.assertFalse((root / "incomplete.zip").exists())
            self.write_chunks(output)
            finalize_cache(output, self.identity, self.ids)
            with (output / "image_embeddings.npy").open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                pack_cache(output, root / "tampered.zip")

    def test_missing_chunk_leaves_incomplete_manifest_and_no_final_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "full"
            self.write_chunks(output, count=1)
            with self.assertRaises(FileNotFoundError):
                finalize_cache(output, self.identity, self.ids)
            manifest = json.loads((output / "feature_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["complete"])
            self.assertTrue((output / "chunks" / "chunk_000000.npz").is_file())
            self.assertTrue(all(not (output / filename).exists() for filename in ARRAY_FILES))
            self.assertFalse(list(output.glob("*.partial.npy")))

    def test_process_specific_addresses_do_not_change_preprocess_identity(self):
        class ReprFixture:
            def __init__(self, address):
                self.address = address

            def __repr__(self):
                return f"Transform(<function convert_rgb at {self.address}>, size=224)"

        self.assertEqual(_stable_repr(ReprFixture("0xABC123")), _stable_repr(ReprFixture("0xF0E10")))


if __name__ == "__main__":
    unittest.main()
