"""Validate a downloaded full CLIP feature cache using CPU NumPy/Pandas only.

Run from the project root after extracting the full cache:
    python -m scripts.verify_clip_cache --cache-dir artifacts/debug/clip

This reads and validates files; it never encodes images or modifies a cache,
prepared dataset, catalog or benchmark. Embedding arrays are memory-mapped
and inspected in bounded chunks rather than loaded together into RAM.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARRAY_FILES = (
    "item_ids.npy", "image_embeddings.npy", "text_embeddings.npy",
    "image_available.npy", "text_available.npy", "image_status.npy",
)
COUNT_KEYS = (
    "image_available", "text_available", "missing_images", "unreadable_images",
)
CHUNK_ROWS = 4096
NORM_ATOL = 1e-3


def _sha256(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest.")
    return value


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _file_fingerprint(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def _string_ids(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a collection of item ID strings.")
    ids = list(values)
    if not ids or not all(
        isinstance(value, str) and value and value == value.strip()
        and "\n" not in value and "\r" not in value
        for value in ids
    ):
        raise ValueError(f"{name} must contain nonblank canonical string IDs.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate item IDs.")
    return ids


def _load_array(path):
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot safely load NumPy array {path.name}: {error}") from error
    if not isinstance(array, np.ndarray):
        if hasattr(array, "close"):
            array.close()
        raise ValueError(f"{path.name} must be a single .npy array.")
    return array


def _check_vectors(array, available, name, n_items, embedding_dim):
    if array.shape != (n_items, embedding_dim) or array.dtype != np.dtype("float32"):
        raise ValueError(f"{name} must be a float32 array shaped ({n_items}, {embedding_dim}).")
    for start in range(0, n_items, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, n_items)
        block = array[start:end]
        mask = available[start:end]
        if not np.isfinite(block).all():
            raise ValueError(f"{name} contains nonfinite embeddings in rows {start}:{end}.")
        if np.any(block[~mask] != 0):
            raise ValueError(f"{name} has nonzero vectors in unavailable rows {start}:{end}.")
        if mask.any():
            norms = np.linalg.norm(block[mask].astype(np.float64), axis=1)
            if not np.allclose(norms, 1.0, rtol=0.0, atol=NORM_ATOL):
                raise ValueError(f"{name} available vectors are not unit-normalized in rows {start}:{end}.")


def validate_cache(
    cache_dir, *, expected_articles_sha256=None,
    expected_item_ids=None, catalog_item_ids=None,
):
    """Check a complete full cache and return a JSON-serializable summary.

    expected_item_ids must describe the entire prepared item metadata table.
    catalog_item_ids may be a smaller historical eligibility set. Masked
    embeddings must be exactly zero; available vectors must have L2 norm1
    within an absolute tolerance of 1e-3. No pickle loading is permitted.
    """
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "feature_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("feature_manifest.json must contain a JSON object.")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported cache schema_version; expected 1.")
    if manifest.get("complete") is not True:
        raise ValueError("Cache is incomplete; finish full encoding before downloading it.")
    if manifest.get("mode") != "full":
        raise ValueError("A full cache is required; preview caches cannot be used for evaluation.")
    n_items = _positive_int(manifest.get("n_items"), "n_items")
    embedding_dim = _positive_int(manifest.get("embedding_dim"), "embedding_dim")
    source_sha = _sha256(manifest.get("source_articles_sha256"), "source_articles_sha256")
    order_sha = _sha256(manifest.get("item_order_sha256"), "item_order_sha256")
    if expected_articles_sha256 is not None and source_sha != _sha256(
        expected_articles_sha256, "expected_articles_sha256",
    ):
        raise ValueError("Cache source articles checksum differs from the prepared dataset.")
    encoder = manifest.get("encoder")
    if not isinstance(encoder, dict) or not all(
        isinstance(encoder.get(key), str) and encoder[key].strip()
        for key in ["model_name", "pretrained"]
    ):
        raise ValueError("Manifest encoder must record model_name and pretrained checkpoint.")
    if not isinstance(manifest.get("packages"), dict) or not manifest["packages"]:
        raise ValueError("Manifest packages must record the encoding environment.")
    counts = manifest.get("counts")
    if not isinstance(counts, dict) or any(
        type(counts.get(name)) is not int or not 0 <= counts[name] <= n_items
        for name in COUNT_KEYS
    ):
        raise ValueError("Manifest counts must contain bounded integer availability/status counts.")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(ARRAY_FILES):
        raise ValueError("Manifest files must describe the six expected .npy arrays.")
    for filename in ARRAY_FILES:
        expected = files[filename]
        if not isinstance(expected, dict):
            raise ValueError(f"Manifest fingerprint is invalid for {filename}.")
        _sha256(expected.get("sha256"), f"files.{filename}.sha256")
        _positive_int(expected.get("bytes"), f"files.{filename}.bytes")
        path = cache_dir / filename
        if not path.is_file():
            raise ValueError(f"Missing cache file: {filename}.")
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"File size mismatch for {filename}.")
        if _file_fingerprint(path)["sha256"] != expected["sha256"]:
            raise ValueError(f"File checksum mismatch for {filename}.")

    arrays = {}
    try:
        for filename in ARRAY_FILES:
            arrays[filename] = _load_array(cache_dir / filename)
        ids_array = arrays["item_ids.npy"]
        if ids_array.shape != (n_items,) or ids_array.dtype.kind != "U":
            raise ValueError("item_ids.npy must be a fixed-width Unicode array shaped (n_items,).")
        item_ids = _string_ids(ids_array.tolist(), "item_ids.npy")
        if item_ids != sorted(item_ids):
            raise ValueError("Cached item IDs must be sorted in canonical string order.")
        actual_order_sha = hashlib.sha256("\n".join(item_ids).encode("utf-8")).hexdigest()
        if actual_order_sha != order_sha:
            raise ValueError("Item-order checksum does not match item_ids.npy.")
        item_set = set(item_ids)
        if expected_item_ids is not None:
            expected_set = set(_string_ids(expected_item_ids, "expected_item_ids"))
            if item_set != expected_set:
                raise ValueError(
                    "Cached IDs differ from the full prepared item table: "
                    f"{len(expected_set - item_set)} missing, {len(item_set - expected_set)} extra."
                )
        catalog_count = None
        if catalog_item_ids is not None:
            catalog_ids = set(_string_ids(catalog_item_ids, "catalog_item_ids"))
            if not catalog_ids.issubset(item_set):
                raise ValueError("The full benchmark catalog is not covered by cached item IDs.")
            catalog_count = len(catalog_ids)

        image_available = arrays["image_available.npy"]
        text_available = arrays["text_available.npy"]
        for filename in ["image_available.npy", "text_available.npy"]:
            if arrays[filename].shape != (n_items,) or arrays[filename].dtype != np.dtype("bool"):
                raise ValueError(f"{filename} must be a bool array shaped (n_items,).")
        status = arrays["image_status.npy"]
        if status.shape != (n_items,) or status.dtype.kind != "U":
            raise ValueError("image_status.npy must be a Unicode array shaped (n_items,).")
        observed = dict.fromkeys(COUNT_KEYS, 0)
        for start in range(0, n_items, CHUNK_ROWS):
            end = min(start + CHUNK_ROWS, n_items)
            block = status[start:end]
            if not np.isin(block, ["ok", "missing", "unreadable"]).all():
                raise ValueError(f"image_status.npy contains unknown statuses in rows {start}:{end}.")
            if not np.array_equal(image_available[start:end], block == "ok"):
                raise ValueError("Image availability flags disagree with image status.")
            observed["image_available"] += int(np.count_nonzero(image_available[start:end]))
            observed["text_available"] += int(np.count_nonzero(text_available[start:end]))
            observed["missing_images"] += int(np.count_nonzero(block == "missing"))
            observed["unreadable_images"] += int(np.count_nonzero(block == "unreadable"))
        if any(observed[name] != counts[name] for name in COUNT_KEYS):
            raise ValueError("Manifest counts disagree with the actual availability/status arrays.")
        _check_vectors(arrays["image_embeddings.npy"], image_available,
                       "image_embeddings.npy", n_items, embedding_dim)
        _check_vectors(arrays["text_embeddings.npy"], text_available,
                       "text_embeddings.npy", n_items, embedding_dim)
        return {
            "cache_dir": str(cache_dir.resolve()),
            "mode": "full", "complete": True,
            "n_items": n_items, "embedding_dim": embedding_dim,
            "counts": observed, "catalog_items": catalog_count,
            "source_articles_sha256": source_sha,
            "item_order_sha256": actual_order_sha,
            "model_name": encoder["model_name"], "pretrained": encoder["pretrained"],
            "verified_files": len(ARRAY_FILES), "unit_norm_atol": NORM_ATOL,
        }
    finally:
        # Explicitly release read-only mappings so Windows can move/unzip the
        # cache after validation, including when validation raises an error.
        for array in arrays.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                mapping.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="artifacts/debug/clip")
    parser.add_argument("--config", default="configs/splits.json")
    args = parser.parse_args()
    try:
        config = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
        preparation = json.loads((
            PROJECT_ROOT / config["data_dir"] / "manifest.json"
        ).read_text(encoding="utf-8"))
        items = pd.read_parquet(
            PROJECT_ROOT / config["data_dir"] / "items.parquet", columns=["item_id"],
        )
        catalog = pd.read_parquet(
            PROJECT_ROOT / config["benchmark_dir"] / "catalog.parquet", columns=["item_id"],
        )
        summary = validate_cache(
            PROJECT_ROOT / args.cache_dir,
            expected_articles_sha256=preparation["source_files"]["articles.csv"]["sha256"],
            expected_item_ids=items["item_id"], catalog_item_ids=catalog["item_id"],
        )
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Cache validation failed: {error}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
