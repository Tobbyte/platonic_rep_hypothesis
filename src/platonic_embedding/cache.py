"""Per-text embedding cache.

One regime = one directory holding, per model, `<model>__memo_vectors.npy` (n, d) float32,
unit-length rows, and `<model>__memo_hashes.json` (SHA-1 of every cached raw text, same order),
plus a `manifest.json` that records how the vectors were made. The default regime lives in
data/cache/ itself (this is the cache the first version of the notebook used); other regimes
live in data/cache/regimes/<name>/.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .data import ROOT

DIM = 384
CACHE_ROOT = ROOT / "data" / "cache"


def regime_dir(regime="default", cache_root=CACHE_ROOT):
    return Path(cache_root) if regime == "default" else Path(cache_root) / "regimes" / regime


def safe_name(model_name):
    return model_name.replace("/", "_")


def text_key(text):
    """SHA-1 of the raw UTF-8 text: the cache key. No normalisation, so edits change the key."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def find_cache_dir(start=None):
    """Walk upwards from `start` (default: cwd) until a folder containing data/cache is found."""
    start = Path(start or Path.cwd()).resolve()
    for p in [start, *start.parents]:
        if (p / "data" / "cache").is_dir():
            return p / "data" / "cache"
    raise FileNotFoundError("data/cache not found in any parent folder")


class EmbeddingCache:
    """Lookup (and, for the build script, append) of per-text embeddings for one model and regime.

    Reading validates the cache: equal lengths, unique keys, float32, finite, unit-length rows.
    A text that is not cached raises a KeyError, so analysis code can never encode silently.
    """

    def __init__(self, model_name, cache_dir, dim=DIM, validate=True):
        self.name = model_name
        self.dir = Path(cache_dir)
        self.dim = dim
        safe = safe_name(model_name)
        self._vec_file = self.dir / f"{safe}__memo_vectors.npy"
        self._hash_file = self.dir / f"{safe}__memo_hashes.json"
        if self._vec_file.exists():
            self._vectors = np.load(self._vec_file)
            hashes = json.loads(self._hash_file.read_text())
        else:
            self._vectors = np.zeros((0, dim), np.float32)
            hashes = []
        self._hashes = hashes
        self._index = {h: i for i, h in enumerate(hashes)}
        if validate:
            self.validate()

    def validate(self):
        v = self._vectors
        if len(self._hashes) != len(v):
            raise ValueError(f"{self.name}: {len(self._hashes)} hashes but {len(v)} vectors")
        if len(self._index) != len(self._hashes):
            raise ValueError(f"{self.name}: duplicate hashes in cache")
        if len(v):
            if v.shape[1] != self.dim:
                raise ValueError(f"{self.name}: dimension {v.shape[1]}, expected {self.dim}")
            if v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError(f"{self.name}: vectors must be finite float32")
            norms = np.linalg.norm(v, axis=1)
            if np.abs(norms - 1).max() > 1e-3:
                raise ValueError(f"{self.name}: rows are not unit length (max deviation {np.abs(norms - 1).max():.2e})")

    def __len__(self):
        return len(self._hashes)

    def has(self, texts):
        return [text_key(t) in self._index for t in texts]

    def encode(self, texts):
        """list of n texts -> (n, dim) float32, unit-length rows (a copy)."""
        keys = [text_key(t) for t in texts]
        missing = [k for k in keys if k not in self._index]
        if missing:
            raise KeyError(f"{len(missing)} text(s) not in the {self.name} cache at {self.dir}")
        return self._vectors[[self._index[k] for k in keys]]

    def add(self, texts, vectors):
        """Append vectors for texts that are not cached yet (the build script only)."""
        vectors = np.asarray(vectors, dtype=np.float32)
        new = [(t, v) for t, v in zip(texts, vectors) if text_key(t) not in self._index]
        if not new:
            return 0
        uniq = {text_key(t): v for t, v in new}
        for k, v in uniq.items():
            self._index[k] = len(self._hashes)
            self._hashes.append(k)
        self._vectors = np.vstack([self._vectors, np.stack(list(uniq.values()))]).astype(np.float32)
        return len(uniq)

    def save(self):
        """Atomic write, so an interrupted build never leaves a half-written cache."""
        self.validate()
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp_v, tmp_h = self._vec_file.with_suffix(".tmp.npy"), self._hash_file.with_suffix(".tmp")
        np.save(tmp_v, self._vectors)
        tmp_h.write_text(json.dumps(self._hashes))
        os.replace(tmp_v, self._vec_file)
        os.replace(tmp_h, self._hash_file)


class CachedEmbedder(EmbeddingCache):
    """Read-only use of an EmbeddingCache, as the notebook uses it."""

    def __init__(self, model_name, cache_dir, dim=DIM):
        super().__init__(model_name, cache_dir, dim=dim, validate=True)
