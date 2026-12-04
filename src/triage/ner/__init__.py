"""NER: rule baseline, transformer token classification, GLiNER zero-shot. Owner: P3.

Public API: ``NERTagger.load(cfg).predict(text) -> list[Entity]``.
"""

from triage.ner.tagger import NERTagger

__all__ = ["NERTagger"]
