"""Frozen OpenCLIP encoding for Kaggle, with independently checked resumable chunks.

Only run_encoding imports Torch/OpenCLIP. Pure cache helpers need NumPy and
pandas only. output_dir is a base folder: preview/full caches stay separate.
"""

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
from time import perf_counter
import uuid
import zipfile

import numpy as np
import pandas as pd


ARRAY_FILES = (
    "item_ids.npy", "image_embeddings.npy", "text_embeddings.npy",
    "image_available.npy", "text_available.npy", "image_status.npy",
)
TEXT_TEMPLATE = (
    "Product: {product_name}. Type: {product_type}. Category: {category}. "
    "Color: {color}. Description: {description}."
)
PRECISION = "cuda_autocast_fp16_float32_normalize"
FIELDS = {
    "prod_name": "product_name", "detail_desc": "description",
    "product_type_name": "product_type", "product_group_name": "category",
    "colour_group_name": "color",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def item_order_sha256(item_ids):
    return hashlib.sha256("\n".join(item_ids).encode("utf-8")).hexdigest()


def _json_write(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_items(data_root, mode="preview", preview_items=500):
    """Read articles only, preserving IDs and using a seeded preview sample."""
    if mode not in {"preview", "full"}:
        raise ValueError("mode must be 'preview' or 'full'.")
    if type(preview_items) is not int or preview_items < 1:
        raise ValueError("preview_items must be a positive integer.")
    items = pd.read_csv(Path(data_root) / "articles.csv", dtype={"article_id": "string"})
    required = {"article_id", *FIELDS}
    if not required.issubset(items.columns):
        raise ValueError(f"articles.csv is missing columns: {sorted(required - set(items.columns))}")
    items = items.rename(columns={"article_id": "item_id", **FIELDS})
    ids = items["item_id"]
    if items.empty or ids.isna().any() or ids.str.strip().eq("").any() or not ids.is_unique:
        raise ValueError("articles.csv must have nonempty unique string article IDs.")
    items = items[["item_id", *FIELDS.values()]].copy()
    for field in FIELDS.values():
        items[field] = items[field].astype("string").fillna("").str.strip()
    items = items.sort_values("item_id").reset_index(drop=True)
    if mode == "preview":
        items = items.sample(n=min(preview_items, len(items)), random_state=42)
        items = items.sort_values("item_id").reset_index(drop=True)
    return items


def normalize_embeddings(values, available):
    """Normalize available rows; keep unavailable rows zero and reject bad output."""
    values = np.asarray(values, dtype=np.float32)
    available = np.asarray(available)
    if values.ndim != 2 or available.dtype != np.bool_ or available.shape != (len(values),):
        raise ValueError("Embeddings require an N-by-D matrix and a boolean N-row mask.")
    if not np.isfinite(values).all():
        raise ValueError("Encoder produced nonfinite embeddings.")
    result = np.zeros_like(values)
    norms = np.linalg.norm(values[available].astype(np.float64), axis=1)
    if (norms <= 0).any() or not np.isfinite(norms).all():
        raise ValueError("Available embeddings must have finite positive norms.")
    result[available] = (values[available] / norms[:, None]).astype(np.float32)
    return result


def _validate_arrays(arrays, dimension, expected_ids=None):
    ids = arrays["item_ids"]
    if ids.ndim != 1 or ids.dtype.kind != "U" or not len(ids):
        raise ValueError("Cache IDs must be a nonempty fixed-width Unicode vector.")
    if any(not value.strip() for value in ids) or ids.tolist() != sorted(set(ids.tolist())):
        raise ValueError("Cache IDs must be unique and sorted.")
    if expected_ids is not None and not np.array_equal(ids, np.asarray(expected_ids)):
        raise ValueError("Chunk item IDs differ from the expected row alignment.")
    for modality in ["image", "text"]:
        vectors, mask = arrays[f"{modality}_embeddings"], arrays[f"{modality}_available"]
        if vectors.dtype != np.float32 or vectors.shape != (len(ids), dimension):
            raise ValueError(f"Invalid {modality} embedding dtype or shape.")
        if mask.dtype != np.bool_ or mask.shape != (len(ids),):
            raise ValueError(f"Invalid {modality} availability mask.")
        if not np.isfinite(vectors).all() or np.any(vectors[~mask] != 0):
            raise ValueError(f"Invalid {modality} missing-row values or nonfinite embeddings.")
        norms = np.linalg.norm(vectors[mask].astype(np.float64), axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4):
            raise ValueError(f"Available {modality} embeddings must have unit L2 norm.")
    status = arrays["image_status"]
    if status.dtype.kind != "U" or status.shape != (len(ids),) or not np.isin(status, ["ok", "missing", "unreadable"]).all():
        raise ValueError("Invalid image_status values.")
    if not np.array_equal(status == "ok", arrays["image_available"]):
        raise ValueError("Image status and availability mask disagree.")


def write_chunk(path, arrays, identity, start):
    """Publish one validated NPZ atomically, with its full encoding identity."""
    _validate_arrays(arrays, identity["embedding_dim"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays,
                identity_json=np.asarray(json.dumps(identity, sort_keys=True)),
                start_index=np.asarray(start, dtype=np.int64))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_chunk(path, identity, expected_ids, start):
    with np.load(path, allow_pickle=False) as archive:
        required = {Path(name).stem for name in ARRAY_FILES} | {"identity_json", "start_index"}
        if set(archive.files) != required:
            raise ValueError("Chunk has unexpected or missing arrays.")
        if json.loads(str(archive["identity_json"].item())) != identity:
            raise ValueError("Chunk encoder/source identity differs; do not mix caches.")
        if int(archive["start_index"].item()) != start:
            raise ValueError("Chunk starts at a different row index.")
        arrays = {Path(name).stem: archive[Path(name).stem].copy() for name in ARRAY_FILES}
    _validate_arrays(arrays, identity["embedding_dim"], expected_ids)
    return arrays


def resume_chunks(output_dir, resume_root, identity, item_ids):
    """Validate and copy saved read-only chunks into the working cache."""
    output_dir = Path(output_dir)
    chunks = output_dir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    identity_path = chunks / "cache_identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Working cache identity differs; use a separate output folder.")
    elif list(chunks.glob("*.npz")):
        raise ValueError("Existing chunks lack their cache identity file.")
    source = None
    if resume_root is not None:
        source = Path(resume_root)
        if not (source / "chunks" / "cache_identity.json").is_file():
            source = source / identity["mode"]
        source_identity = source / "chunks" / "cache_identity.json"
        if not source_identity.is_file():
            raise ValueError("resume_root has no matching chunks/cache_identity.json.")
        if json.loads(source_identity.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume cache identity differs (source, model, preprocessing or mode).")
    _json_write(identity_path, identity)
    chunk_size = identity["chunk_size"]
    for index, start in enumerate(range(0, len(item_ids), chunk_size)):
        name = f"chunk_{index:06d}.npz"
        destination = chunks / name
        expected = item_ids[start:start + chunk_size]
        if destination.is_file():
            load_chunk(destination, identity, expected, start)
        elif source is not None and (source / "chunks" / name).is_file():
            incoming = source / "chunks" / name
            load_chunk(incoming, identity, expected, start)
            temporary = destination.with_name(f".{name}.{uuid.uuid4().hex}.tmp")
            try:
                shutil.copyfile(incoming, temporary)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)


def _manifest(identity, *, complete, counts=None, files=None):
    return {
        key: identity[key] for key in [
            "schema_version", "mode", "n_items", "embedding_dim",
            "source_articles_sha256", "item_order_sha256", "encoder", "packages",
        ]
    } | {
        "complete": complete,
        "counts": counts or {"image_available": 0, "text_available": 0, "missing_images": 0, "unreadable_images": 0},
        "files": files or {},
    }


def _incomplete(output_dir, identity):
    for filename in ARRAY_FILES:
        (Path(output_dir) / filename).unlink(missing_ok=True)
    _json_write(Path(output_dir) / "feature_manifest.json", _manifest(identity, complete=False))


def finalize_cache(output_dir, identity, item_ids):
    """Merge checked chunks into aligned memory-mapped arrays and publish manifest last."""
    output_dir = Path(output_dir)
    if len(item_ids) != identity["n_items"] or item_order_sha256(item_ids) != identity["item_order_sha256"]:
        raise ValueError("Final item order differs from the encoding identity.")
    _incomplete(output_dir, identity)
    n, dimension = len(item_ids), identity["embedding_dim"]
    width = max(len(value) for value in item_ids)
    specs = {
        "item_ids": (f"<U{width}", (n,)),
        "image_embeddings": (np.float32, (n, dimension)),
        "text_embeddings": (np.float32, (n, dimension)),
        "image_available": (np.bool_, (n,)), "text_available": (np.bool_, (n,)),
        "image_status": ("<U10", (n,)),
    }
    arrays, temporary = {}, []
    counts = {"image_available": 0, "text_available": 0, "missing_images": 0, "unreadable_images": 0}
    try:
        for name, (dtype, shape) in specs.items():
            path = output_dir / f".{name}.partial.npy"
            temporary.append(path)
            arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        for index, start in enumerate(range(0, n, identity["chunk_size"])):
            expected = item_ids[start:start + identity["chunk_size"]]
            batch = load_chunk(output_dir / "chunks" / f"chunk_{index:06d}.npz", identity, expected, start)
            for name in specs:
                arrays[name][start:start + len(expected)] = batch[name]
            counts["image_available"] += int(batch["image_available"].sum())
            counts["text_available"] += int(batch["text_available"].sum())
            counts["missing_images"] += int((batch["image_status"] == "missing").sum())
            counts["unreadable_images"] += int((batch["image_status"] == "unreadable").sum())
        for name in arrays:
            arrays[name].flush()
        arrays.clear()
        for name, path in zip(specs, temporary):
            os.replace(path, output_dir / f"{name}.npy")
    finally:
        arrays.clear()
        for path in temporary:
            path.unlink(missing_ok=True)
    files = {filename: {"sha256": sha256_file(output_dir / filename), "bytes": (output_dir / filename).stat().st_size} for filename in ARRAY_FILES}
    manifest = _manifest(identity, complete=True, counts=counts, files=files)
    _json_write(output_dir / "feature_manifest.json", manifest)
    return manifest


def _check_complete_files(output_dir, identity=None):
    output_dir = Path(output_dir)
    path = output_dir / "feature_manifest.json"
    if not path.is_file():
        raise ValueError("Encoding is incomplete: feature_manifest.json is missing.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("Encoding is incomplete; resume its chunks before packing.")
    if identity is not None:
        expected = _manifest(identity, complete=True)
        keys = set(expected) - {"complete", "counts", "files"}
        if any(manifest.get(key) != expected[key] for key in keys):
            raise ValueError("Complete cache manifest differs from the current encoding identity.")
    if set(manifest.get("files", {})) != set(ARRAY_FILES):
        raise ValueError("Complete cache must fingerprint exactly the six NPY arrays.")
    for filename in ARRAY_FILES:
        path, expected = output_dir / filename, manifest["files"][filename]
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            raise ValueError(f"Cache file fingerprint mismatch: {filename}")
    return manifest


def pack_cache(output_dir, zip_path):
    """Pack only complete final arrays, their manifest and an optional gallery."""
    output_dir, zip_path = Path(output_dir), Path(zip_path)
    _check_complete_files(output_dir)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = zip_path.with_name(f".{zip_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename in [*ARRAY_FILES, "feature_manifest.json", "neighbors_preview.jpg"]:
                if (output_dir / filename).is_file():
                    archive.write(output_dir / filename, arcname=filename)
        os.replace(temporary, zip_path)
    finally:
        temporary.unlink(missing_ok=True)
    return zip_path


class _ImageDataset:
    def __init__(self, data_root, item_ids, preprocess):
        self.root, self.ids, self.preprocess = Path(data_root), item_ids, preprocess

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        from PIL import Image, UnidentifiedImageError
        item_id = self.ids[index]
        path = self.root / "images" / item_id[:3] / f"{item_id}.jpg"
        if not path.is_file():
            return index, None, "missing"
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.load()
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            return index, None, "unreadable"
        # Preprocessing/model errors propagate rather than becoming missing images.
        return index, self.preprocess(image), "ok"


def _collate_images(records):
    import torch
    valid = [(index, tensor) for index, tensor, status in records if status == "ok"]
    batch = torch.stack([tensor for _, tensor in valid]) if valid else None
    return [(index, status) for index, _, status in records], [index for index, _ in valid], batch


def _stable_repr(value):
    return re.sub(r"0x[0-9a-fA-F]+", "0xADDR", repr(value))


def _weights_sha256(model):
    import torch
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode("utf-8"))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def run_encoding(
    data_root, output_dir, *, mode="preview", preview_items=500, batch_size=64,
    chunk_size=2048, num_workers=2, resume_root=None, max_new_chunks=None,
    model_name="ViT-B-32", pretrained="laion2b_s34b_b79k",
):
    """Encode on Kaggle CUDA; return BASE/mode, complete or safely resumable."""
    for name, value in [("batch_size", batch_size), ("chunk_size", chunk_size)]:
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    if max_new_chunks is not None and (type(max_new_chunks) is not int or max_new_chunks < 0):
        raise ValueError("max_new_chunks must be None or a nonnegative integer.")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Enable a GPU accelerator in Kaggle before encoding.")
    import open_clip
    items = load_items(data_root, mode, preview_items)
    item_ids = items["item_id"].tolist()
    sample = items.sample(n=min(32, len(items)), random_state=42)["item_id"]
    if not any((Path(data_root) / "images" / item[:3] / f"{item}.jpg").is_file() for item in sample):
        raise FileNotFoundError("No image files found in a representative sample. Check DATA_ROOT/images and the official directory layout.")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device="cpu")
    tokenizer = open_clip.get_tokenizer(model_name)
    weights_hash = _weights_sha256(model)  # CPU state, before CUDA or autocast.
    model.requires_grad_(False)
    model.eval().to("cuda")
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        probe = model.encode_text(tokenizer(["a garment"]).to("cuda")).float()
    dimension = int(probe.shape[-1])
    normalize_embeddings(probe.cpu().numpy(), np.ones(1, dtype=np.bool_))
    packages = {name: metadata.version(distribution) for name, distribution in {
        "torch": "torch", "torchvision": "torchvision", "open_clip_torch": "open_clip_torch",
        "numpy": "numpy", "pandas": "pandas", "pillow": "Pillow",
    }.items()}
    encoder = {
        "model_name": model_name, "pretrained": pretrained, "weights_sha256": weights_hash,
        "preprocess": _stable_repr(preprocess), "tokenizer": _stable_repr(tokenizer),
        "text_template": TEXT_TEMPLATE, "precision": PRECISION, "normalization": "l2",
    }
    identity = {
        "schema_version": 1, "mode": mode, "n_items": len(items), "embedding_dim": dimension,
        "source_articles_sha256": sha256_file(Path(data_root) / "articles.csv"),
        "item_order_sha256": item_order_sha256(item_ids), "encoder": encoder,
        "packages": packages, "chunk_size": chunk_size,
    }
    output_dir = Path(output_dir) / mode
    resume_chunks(output_dir, resume_root, identity, item_ids)
    manifest_path = output_dir / "feature_manifest.json"
    if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")).get("complete") is True:
        _check_complete_files(output_dir, identity)
        print(f"Verified existing complete cache: {output_dir}")
        return output_dir
    _incomplete(output_dir, identity)
    new_chunks = 0
    for index, start in enumerate(range(0, len(items), chunk_size)):
        rows = items.iloc[start:start + chunk_size]
        ids = rows["item_id"].tolist()
        path = output_dir / "chunks" / f"chunk_{index:06d}.npz"
        if path.is_file():
            load_chunk(path, identity, ids, start)
            continue
        if max_new_chunks is not None and new_chunks >= max_new_chunks:
            print(f"Stopped normally after {new_chunks} new chunks. Save the chunks to resume; cache is incomplete.")
            return output_dir
        chunk_started = perf_counter()
        n = len(rows)
        image_vectors = np.zeros((n, dimension), dtype=np.float32)
        text_vectors = np.zeros((n, dimension), dtype=np.float32)
        image_mask = np.zeros(n, dtype=np.bool_)
        statuses = np.full(n, "missing", dtype="<U10")
        loader = torch.utils.data.DataLoader(
            _ImageDataset(data_root, ids, preprocess), batch_size=batch_size,
            num_workers=num_workers, shuffle=False, collate_fn=_collate_images, pin_memory=True,
        )
        for status_rows, positions, batch in loader:
            for position, status in status_rows:
                statuses[position] = status
            if batch is not None:
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    encoded = model.encode_image(batch.to("cuda", non_blocking=True)).float()
                image_vectors[positions] = encoded.cpu().numpy()
                image_mask[positions] = True
        text_mask = rows[list(FIELDS.values())].ne("").any(axis=1).to_numpy(dtype=np.bool_)
        texts = [TEXT_TEMPLATE.format(**row) for row in rows.to_dict(orient="records")]
        positions = np.flatnonzero(text_mask)
        for offset in range(0, len(positions), batch_size):
            batch_positions = positions[offset:offset + batch_size]
            tokens = tokenizer([texts[position] for position in batch_positions]).to("cuda")
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                encoded = model.encode_text(tokens).float()
            text_vectors[batch_positions] = encoded.cpu().numpy()
        arrays = {
            "item_ids": np.asarray(ids, dtype=str),
            "image_embeddings": normalize_embeddings(image_vectors, image_mask),
            "text_embeddings": normalize_embeddings(text_vectors, text_mask),
            "image_available": image_mask, "text_available": text_mask, "image_status": statuses,
        }
        write_chunk(path, arrays, identity, start)
        new_chunks += 1
        print(f"Saved chunk {index + 1}: rows {start:,}–{start + n:,}; images {int(image_mask.sum()):,}/{n:,}; seconds={perf_counter() - chunk_started:.1f}")
    manifest = finalize_cache(output_dir, identity, item_ids)
    print(f"Complete {mode} cache: {output_dir}; counts={manifest['counts']}")
    return output_dir
