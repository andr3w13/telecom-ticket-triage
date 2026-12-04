"""Cross-encoder reranker (e.g. ``BAAI/bge-reranker-base``). Lazy heavy imports.

The reranker reads the query and the article text together, so it is much more accurate
than BM25/bi-encoders but slower: use it only on the top-N candidates of the first stage.
Scores are returned as probabilities in [0, 1] (sigmoid of the logit).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class CrossEncoderReranker:
    def __init__(self, cfg: dict[str, Any]):
        from sentence_transformers import CrossEncoder  # lazy

        self.cfg = cfg
        self.model_name = cfg.get("model", "BAAI/bge-reranker-base")
        self.batch_size = int(cfg.get("batch_size", 32))
        device = cfg.get("device")
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(self.model_name, max_length=int(cfg.get("max_length", 512)), device=device)
        # Make predict() return raw logits in every sentence-transformers version
        # (v2/v3 use `default_activation_function`, v4+ uses `activation_fn`);
        # the sigmoid is then applied here, always exactly once.
        import torch

        for attr in ("default_activation_function", "activation_fn"):
            if hasattr(self.model, attr):
                setattr(self.model, attr, torch.nn.Identity())
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Relevance probability for each (query, passage) pair, cached in memory."""
        missing = [p for p in dict.fromkeys(passages) if (query, p) not in self._cache]
        if missing:
            raw = np.asarray(
                self.model.predict([(query, p) for p in missing], batch_size=self.batch_size, show_progress_bar=False),
                dtype=float,
            ).reshape(-1)
            raw = _sigmoid(raw)
            for p, s in zip(missing, raw):
                self._cache[(query, p)] = float(s)
        return np.asarray([self._cache[(query, p)] for p in passages], dtype=float)
