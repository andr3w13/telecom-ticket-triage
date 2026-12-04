"""Dense (bi-encoder) retrieval with sentence-transformers.

Heavy imports (torch, sentence_transformers) are done lazily inside methods so that the
module can be imported on a machine without them. Run encoding on GPU (Colab); on CPU the
KB (~100 articles) is still encoded in seconds at load time, and a query takes ~10-50 ms.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from triage.retrieval.kb import resolve_path

logger = logging.getLogger(__name__)


def dense_available() -> bool:
    """True if sentence-transformers (and torch) can be imported."""
    try:
        import sentence_transformers  # noqa: F401
    except Exception:  # ImportError, or broken torch install
        return False
    return True


class DenseEncoder:
    """Wrapper around ``SentenceTransformer`` with query/passage prefixes and caching.

    * KB embeddings are cached in ``cache_dir`` as ``.npy`` keyed by model name and a hash
      of the article texts, so a KB change automatically invalidates the cache.
    * Query embeddings are cached in memory (useful for evaluation sweeps).
    * Embeddings are L2-normalized, so the dot product is the cosine similarity.
    """

    def __init__(self, cfg: dict[str, Any]):
        from sentence_transformers import SentenceTransformer  # lazy

        self.cfg = cfg
        self.model_name = cfg.get("model", "BAAI/bge-base-en-v1.5")
        self.query_instruction = cfg.get("query_instruction", "") or ""
        self.passage_prefix = cfg.get("passage_prefix", "") or ""
        self.batch_size = int(cfg.get("batch_size", 32))
        device = cfg.get("device")
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = SentenceTransformer(self.model_name, device=device)
        if cfg.get("max_seq_length"):
            self.model.max_seq_length = int(cfg["max_seq_length"])
        self._query_cache: dict[str, np.ndarray] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Encode article texts, using the on-disk cache when possible."""
        key = hashlib.sha1(
            ("\x1e".join([self.model_name, self.passage_prefix, *texts])).encode("utf-8")
        ).hexdigest()[:16]
        cache_dir = self.cfg.get("cache_dir")
        path: Path | None = None
        if cache_dir:
            safe = self.model_name.replace("/", "__")
            path = resolve_path(cache_dir) / f"kb_emb_{safe}_{key}.npy"
            if path.exists():
                return np.load(path)
        emb = self._encode([self.passage_prefix + t for t in texts])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
            logger.info("Saved KB embeddings to %s", path)
        return emb

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """Encode queries (with the model's query instruction), cached in memory."""
        missing = [q for q in dict.fromkeys(queries) if q not in self._query_cache]
        if missing:
            emb = self._encode([self.query_instruction + q for q in missing])
            self._query_cache.update(zip(missing, emb))
        return np.stack([self._query_cache[q] for q in queries])
