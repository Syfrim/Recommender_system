"""Exercise the cloud-cache format against the independent laptop validator."""

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from features.clip_cache import (
    ARRAY_FILES, finalize_cache, item_order_sha256, normalize_embeddings,
    pack_cache, resume_chunks, write_chunk,
)
from scripts.verify_clip_cache import validate_cache


class ClipCacheRoundtripTests(unittest.TestCase):
    def test_chunked_export_zip_download_and_local_validation_preserve_alignment(self):
        ids = ["0000000001", "0000000002", "0000000003"]
        image_mask = np.array([True, False, True])
        text_mask = np.array([True, True, False])
        arrays = {
            "item_ids": np.array(ids),
            "image_embeddings": normalize_embeddings(
                [[3, 4], [0, 0], [0, 2]], image_mask,
            ),
            "text_embeddings": normalize_embeddings(
                [[1, 1], [3, 4], [0, 0]], text_mask,
            ),
            "image_available": image_mask,
            "text_available": text_mask,
            "image_status": np.array(["ok", "missing", "ok"]),
        }
        identity = {
            "schema_version": 1, "mode": "full", "n_items": 3,
            "embedding_dim": 2, "chunk_size": 2,
            "source_articles_sha256": "a" * 64,
            "item_order_sha256": item_order_sha256(ids),
            "encoder": {
                "model_name": "synthetic", "pretrained": "synthetic",
                "weights_sha256": "b" * 64, "preprocess": "synthetic",
                "tokenizer": "synthetic", "text_template": "{product_name}",
                "precision": "cuda_autocast_fp16_float32_normalize",
                "normalization": "l2",
            },
            "packages": {"numpy": np.__version__},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first" / "full"
            resume_chunks(first, None, identity, ids)
            for index, start in enumerate(range(0, len(ids), 2)):
                write_chunk(
                    first / "chunks" / f"chunk_{index:06d}.npz",
                    {name: values[start:start + 2] for name, values in arrays.items()},
                    identity, start,
                )
            # A new session receives the previous notebook's saved output.
            resumed = root / "second" / "full"
            resume_chunks(resumed, first, identity, ids)
            manifest = finalize_cache(resumed, identity, ids)
            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["counts"]["missing_images"], 1)
            archive = pack_cache(resumed, root / "download.zip")
            downloaded = root / "laptop"
            with zipfile.ZipFile(archive) as bundle:
                self.assertEqual(set(bundle.namelist()), {*ARRAY_FILES, "feature_manifest.json"})
                bundle.extractall(downloaded)
            verified = validate_cache(
                downloaded, expected_articles_sha256="a" * 64,
                expected_item_ids=ids[::-1], catalog_item_ids=[ids[0], ids[-1]],
            )
            self.assertEqual(verified["n_items"], 3)
            self.assertEqual(verified["catalog_items"], 2)
            self.assertEqual(verified["counts"]["image_available"], 2)
            for filename in ARRAY_FILES:
                np.testing.assert_array_equal(
                    np.load(downloaded / filename, allow_pickle=False),
                    arrays[Path(filename).stem],
                )

    def test_partial_saved_output_cannot_be_packaged_as_a_complete_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "feature_manifest.json").write_text(
                json.dumps({"complete": False}), encoding="utf-8",
            )
            archive = root / "download.zip"
            with self.assertRaisesRegex(ValueError, "incomplete"):
                pack_cache(root, archive)
            self.assertFalse(archive.exists())


if __name__ == "__main__":
    unittest.main()
