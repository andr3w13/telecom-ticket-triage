"""Generation: LLM client, grounded draft replies, groundedness check, refusal. Owner: P5.

Public API::

    from p5_generation_demo import DraftGenerator, LLMClient, check

    generator = DraftGenerator.from_config()          # llm.yaml + generation.yaml
    draft = generator.generate(text, context, articles, retrieval_scores, intent=intent_prediction)

No torch/transformers imports at module level: everything works on CPU with
the ``mock`` backend and the ``lexical`` groundedness method.
"""

from p5_generation_demo.draft import REFUSAL_CODES, DraftGenerator
from p5_generation_demo.groundedness import check
from p5_generation_demo.llm import LLMClient, LLMUnavailableError

__all__ = ["DraftGenerator", "LLMClient", "LLMUnavailableError", "REFUSAL_CODES", "check"]
