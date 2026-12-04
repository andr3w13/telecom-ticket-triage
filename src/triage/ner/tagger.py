"""``NERTagger`` — the single NER entry point used by the pipeline.

Usage::

    from triage.ner import NERTagger
    from triage.utils import load_config

    tagger = NERTagger.load(load_config("models/ner"))   # backend from config
    tagger.predict("my iphone 13 has no 5G since monday")
"""

from __future__ import annotations

import logging

from triage.ner.data import resolve_path
from triage.ner.rules import DEFAULT_GAZETTEERS, RuleNER
from triage.schemas import Entity

logger = logging.getLogger(__name__)

BACKENDS = ("rules", "model", "gliner")


class NERTagger:
    """Facade over the three backends: ``rules`` | ``model`` | ``gliner``.

    If ``fallback_to_rules`` is true (default) and the model backend cannot
    be loaded (no trained weights, no torch), the tagger falls back to rules
    and logs a warning, so the demo never breaks because of NER.
    """

    def __init__(self, backend: str, impl) -> None:
        self.backend = backend
        self._impl = impl

    @classmethod
    def load(cls, cfg: dict | None = None) -> "NERTagger":
        cfg = cfg or {}
        backend = cfg.get("backend", "rules")
        if backend not in BACKENDS:
            raise ValueError(f"Unknown NER backend {backend!r}; expected one of {BACKENDS}")
        if backend == "rules":
            return cls("rules", RuleNER.from_yaml(cfg.get("gazetteers", DEFAULT_GAZETTEERS)))
        try:
            if backend == "model":
                from triage.ner.model import TransformerNER

                model_dir = resolve_path(cfg.get("model_dir", "models/ner"))
                if not (model_dir / "config.json").exists():
                    raise FileNotFoundError(f"No trained NER model in {model_dir}")
                impl = TransformerNER(model_dir, device=cfg.get("device", "auto"),
                                      max_length=cfg.get("max_length"))
            else:
                from triage.ner.model import GlinerNER

                g = cfg.get("gliner") or {}
                impl = GlinerNER(
                    g.get("model_name", "urchade/gliner_medium-v2.1"),
                    labels=g.get("labels") or {t: t.lower() for t in cfg.get("entity_types", [])},
                    threshold=float(g.get("threshold", 0.5)),
                    device=cfg.get("device", "auto"),
                )
            return cls(backend, impl)
        except (ImportError, OSError, FileNotFoundError) as exc:
            if not cfg.get("fallback_to_rules", True):
                raise
            logger.warning("NER backend %r unavailable (%s); falling back to rules", backend, exc)
            return cls("rules", RuleNER.from_yaml(cfg.get("gazetteers", DEFAULT_GAZETTEERS)))

    def predict(self, text: str) -> list[Entity]:
        """Extract entities as char spans over ``text``."""
        if not text or not text.strip():
            return []
        return self._impl.predict(text)

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[list[Entity]]:
        """Batched prediction (fast for the transformer backend)."""
        if hasattr(self._impl, "predict_batch"):
            return self._impl.predict_batch(texts, batch_size=batch_size)
        return [self.predict(t) for t in texts]
