"""Generation: LLM client, grounded draft replies, groundedness check, refusal. Owner: P5.

Public API::

    from triage.generation import DraftGenerator, LLMClient, check

    generator = DraftGenerator.from_config()          # configs/llm.yaml + configs/generation.yaml
    draft = generator.generate(text, context, articles, retrieval_scores, intent=intent_prediction)

No torch/transformers imports at module level: everything works on CPU with
the ``mock`` backend and the ``lexical`` groundedness method.
"""

from triage.generation.draft import REFUSAL_CODES, DraftGenerator
from triage.generation.groundedness import check
from triage.generation.llm import LLMClient, LLMUnavailableError

__all__ = ["DraftGenerator", "LLMClient", "LLMUnavailableError", "REFUSAL_CODES", "check"]
