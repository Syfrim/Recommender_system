"""Exact content retrieval from frozen CLIP features and past purchase profiles.

Single modalities never borrow the other modality. Combined features use a
normalized weighted fusion, with the remaining modality when one is missing.
Each historical user/item/day contributes once; repeat recommendations remain
eligible. Full-cache history features may describe items outside the catalog.
"""

import hashlib
import json
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np

from retrieval.popularity import _calendar_date, _catalog, _history, _positive_k, complete_ranking


CHUNK_ROWS = 4096
ZERO_NORM = 1e-12


class ClipFeatures:
    """Shared aligned arrays; from_cache validates then opens read-only memmaps.

    A direct constructor checks synthetic arrays in bounded chunks. Callers
    must treat supplied arrays as immutable. close() closes only maps opened
    by from_cache; retrievers must be closed before their shared store.
    """

    def __init__(self, item_ids, image_embeddings, text_embeddings, image_available, text_available):
        self._initialize(item_ids, image_embeddings, text_embeddings, image_available, text_available, validated=False)

    def _initialize(self, item_ids, image_embeddings, text_embeddings, image_available, text_available, *, validated):
        self._closed = False
        self._owned_maps = []
        self.validation_summary = {}
        self.item_ids = np.asanyarray(item_ids)
        self.image_embeddings = np.asanyarray(image_embeddings)
        self.text_embeddings = np.asanyarray(text_embeddings)
        self.image_available = np.asanyarray(image_available)
        self.text_available = np.asanyarray(text_available)
        if self.item_ids.ndim != 1 or not len(self.item_ids):
            raise ValueError("CLIP item IDs must be a nonempty vector.")
        ids = self.item_ids.tolist()
        if any(not isinstance(item, str) or not item or item != item.strip() or "\n" in item or "\r" in item for item in ids):
            raise ValueError("CLIP features require canonical nonblank string item IDs.")
        if len(set(ids)) != len(ids):
            raise ValueError("CLIP feature item IDs must be unique.")
        self.n_items = len(ids)
        if self.image_embeddings.ndim != 2 or self.image_embeddings.shape[0] != self.n_items or self.image_embeddings.shape[1] < 1:
            raise ValueError("Image embeddings must be an N-by-D matrix.")
        self.embedding_dim = self.image_embeddings.shape[1]
        for modality in ["image", "text"]:
            vectors = getattr(self, f"{modality}_embeddings")
            available = getattr(self, f"{modality}_available")
            if vectors.shape != (self.n_items, self.embedding_dim) or vectors.dtype != np.float32:
                raise ValueError(f"{modality} embeddings must be aligned float32 N-by-D arrays.")
            if available.shape != (self.n_items,) or available.dtype != np.bool_:
                raise ValueError(f"{modality} availability must be an aligned boolean vector.")
            if not validated:
                for start in range(0, self.n_items, CHUNK_ROWS):
                    block, mask = vectors[start:start + CHUNK_ROWS], available[start:start + CHUNK_ROWS]
                    if not np.isfinite(block).all() or np.any(block[~mask] != 0):
                        raise ValueError(f"{modality} embeddings have nonfinite or nonzero unavailable rows.")
                    norms = np.linalg.norm(block[mask].astype(np.float64), axis=1)
                    if not np.allclose(norms, 1.0, rtol=0, atol=1e-3):
                        raise ValueError(f"Available {modality} embeddings must have unit norm.")
        self.item_index = {item: index for index, item in enumerate(ids)}

    @classmethod
    def from_cache(cls, cache_dir, **validation_kwargs):
        from scripts.verify_clip_cache import validate_cache

        cache_dir = Path(cache_dir)
        summary = validate_cache(cache_dir, **validation_kwargs)
        opened = []
        try:
            for filename in [
                "item_ids.npy", "image_embeddings.npy", "text_embeddings.npy",
                "image_available.npy", "text_available.npy",
            ]:
                opened.append(np.load(cache_dir / filename, mmap_mode="r", allow_pickle=False))
            instance = cls.__new__(cls)
            # validate_cache already scanned finiteness, masks and norms.
            instance._initialize(*opened, validated=True)
            instance._owned_maps = opened
            manifest_path = cache_dir / "feature_manifest.json"
            manifest_bytes = manifest_path.read_bytes()
            manifest = json.loads(manifest_bytes)
            instance.validation_summary = {
                **summary,
                "encoder": manifest["encoder"],
                "feature_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "files": manifest["files"],
            }
            return instance
        except Exception:
            for array in opened:
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
            raise

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("The CLIP feature store is closed.")

    def close(self):
        if not self._closed:
            for array in self._owned_maps:
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
            self._owned_maps.clear()
            self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *unused):
        self.close()


def _positive_float(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return float(value)


class ContentRetriever:
    """One modality/profile variant sharing a feature store.

    retrieval_stats counts requests with k>0; fallback_requests means at least
    one returned item came from the fallback, profile_fallback_requests means
    no valid profile, catalog_fill_requests means a valid profile had fewer
    usable candidates than k. Candidate counters count actual returned items.
    Negative cosine scores remain eligible. No item-item matrix is built.
    """

    def __init__(
        self, features, catalog, *, history_start, modality="image",
        history_weighting="uniform", half_life_days=14.0, image_weight=0.5,
        fallback=None,
    ):
        if not isinstance(features, ClipFeatures):
            raise ValueError("features must be a ClipFeatures store.")
        features._ensure_open()
        if modality not in {"image", "text", "combined"}:
            raise ValueError("modality must be image, text or combined.")
        if history_weighting not in {"uniform", "recency"}:
            raise ValueError("history_weighting must be uniform or recency.")
        self.half_life_days = _positive_float(half_life_days, "half_life_days")
        self.image_weight = _positive_float(image_weight, "image_weight")
        if self.image_weight >= 1:
            raise ValueError("image_weight must be strictly between zero and one.")
        if fallback is not None and not callable(getattr(fallback, "retrieve", fallback)):
            raise ValueError("fallback must implement retrieve(context, cutoff, k).")
        self.features = features
        self.history_start = _calendar_date(history_start, "history_start")
        self.modality, self.history_weighting, self.fallback = modality, history_weighting, fallback
        self._closed = False
        self.catalog_ids = _catalog(catalog)
        missing = [item for item in self.catalog_ids if item not in features.item_index]
        if missing:
            raise ValueError(f"{len(missing)} eligible catalog items are missing from the CLIP cache.")
        self._catalog_set = set(self.catalog_ids)
        if modality == "combined":
            self._vectors, self._available = self._fuse()
        else:
            self._vectors = getattr(features, f"{modality}_embeddings")
            self._available = getattr(features, f"{modality}_available")
        catalog_indices = np.fromiter((features.item_index[item] for item in self.catalog_ids), dtype=np.intp, count=len(self.catalog_ids))
        usable = self._available[catalog_indices]
        self._candidate_indices = catalog_indices[usable]
        self._candidate_ids = np.asarray(self.catalog_ids, dtype=str)[usable]
        self.catalog_coverage = {
            "catalog_items": len(self.catalog_ids),
            "usable_content_items": int(usable.sum()),
            "unavailable_content_items": int((~usable).sum()),
            "usable_content_fraction": float(usable.mean()),
        }
        self.retrieval_stats = dict.fromkeys([
            "requests", "fallback_requests", "profile_fallback_requests",
            "catalog_fill_requests", "primary_candidates_returned", "fallback_candidates_returned",
        ], 0)

    def _fuse(self):
        features = self.features
        vectors = np.zeros((features.n_items, features.embedding_dim), dtype=np.float32)
        available = np.zeros(features.n_items, dtype=np.bool_)
        for start in range(0, features.n_items, CHUNK_ROWS):
            end = min(start + CHUNK_ROWS, features.n_items)
            images, texts = features.image_embeddings[start:end], features.text_embeddings[start:end]
            image_mask, text_mask = features.image_available[start:end], features.text_available[start:end]
            block = vectors[start:end]
            image_only, text_only, both = image_mask & ~text_mask, text_mask & ~image_mask, image_mask & text_mask
            block[image_only], block[text_only] = images[image_only], texts[text_only]
            block[both] = self.image_weight * images[both] + (1 - self.image_weight) * texts[both]
            norms = np.linalg.norm(block.astype(np.float64), axis=1)
            valid = norms > ZERO_NORM
            block[valid] = (block[valid] / norms[valid, None]).astype(np.float32)
            block[~valid] = 0
            available[start:end] = valid
        return vectors, available

    def _profile(self, context, cutoff):
        history = _history(context, cutoff, history_start=self.history_start)
        if history.empty:
            return None
        history = history.drop_duplicates(["user_id", "item_id", "event_date"]).sort_values(["event_date", "item_id"])
        indices = np.asarray([self.features.item_index.get(item, -1) for item in history["item_id"]], dtype=np.intp)
        known = indices >= 0
        available = np.zeros(len(indices), dtype=np.bool_)
        available[known] = self._available[indices[known]]
        if not available.any():
            return None
        positions = np.flatnonzero(available)
        weights = np.ones(len(positions), dtype=np.float64)
        if self.history_weighting == "recency":
            age_days = (cutoff - history.iloc[positions]["event_date"]).dt.days.to_numpy(dtype=np.float64)
            # Removing a common exponent prevents underflow and preserves the
            # final normalized profile direction exactly.
            weights = np.exp2(-(age_days - age_days.min()) / self.half_life_days)
        vectors = self._vectors[indices[positions]].astype(np.float64)
        profile = np.einsum("i,ij->j", weights, vectors, optimize=False)
        norm = np.linalg.norm(profile)
        if not np.isfinite(norm):
            raise ValueError("Content profile produced a nonfinite norm.")
        return (profile / norm).astype(np.float32) if norm > ZERO_NORM else None

    def _top_candidates(self, profile, k):
        if not len(self._candidate_indices):
            return []
        # einsum avoids a per-request N-by-D advanced-indexing copy and avoids
        # many-thread BLAS overhead for one vector query against shared memmaps.
        all_scores = np.einsum("ij,j->i", self._vectors, profile, optimize=False)
        scores = all_scores[self._candidate_indices]
        if not np.isfinite(scores).all():
            raise ValueError("Content retrieval produced nonfinite cosine scores.")
        count = min(k, len(scores))
        if count < len(scores):
            boundary = np.partition(scores, len(scores) - count)[len(scores) - count]
            selected = np.flatnonzero(scores >= boundary)
        else:
            selected = np.arange(len(scores))
        ordered = np.lexsort((self._candidate_ids[selected], -scores[selected]))
        selected = selected[ordered[:count]]
        return [(str(self._candidate_ids[index]), float(scores[index])) for index in selected]

    def retrieve(self, context, cutoff, k):
        _positive_k(k)
        if self._closed:
            raise RuntimeError("The content retriever is closed.")
        self.features._ensure_open()
        cutoff = _calendar_date(cutoff, "cutoff")
        if cutoff < self.history_start:
            raise ValueError("Content request cutoff precedes history_start.")
        if k == 0:
            return []
        self.retrieval_stats["requests"] += 1
        profile = self._profile(context, cutoff)
        primary = self._top_candidates(profile, k) if profile is not None else []
        result = complete_ranking(primary, self.fallback, context, cutoff, k)
        if any(item not in self._catalog_set for item, _ in result):
            raise ValueError("Content fallback returned an item outside the eligible catalog.")
        fallback_count = len(result) - len(primary)
        self.retrieval_stats["primary_candidates_returned"] += len(primary)
        self.retrieval_stats["fallback_candidates_returned"] += fallback_count
        self.retrieval_stats["fallback_requests"] += int(fallback_count > 0)
        self.retrieval_stats["profile_fallback_requests"] += int(profile is None)
        self.retrieval_stats["catalog_fill_requests"] += int(profile is not None and len(primary) < k)
        return result

    def close(self):
        self._vectors = self._available = None
        self.features = None
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("The content retriever is closed.")
        return self

    def __exit__(self, *unused):
        self.close()
