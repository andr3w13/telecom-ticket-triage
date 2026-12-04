"""KB + retrieval module (owner: P4).

Public API::

    from triage.retrieval import Retriever, load_kb, build_query
    retriever = Retriever.load(load_config("retrieval"))
    hits = retriever.search(query, intent="mobile_data", k=5)   # list[ArticleHit], score in [0, 1]

CLI hooks (wired into ``triage.cli`` by P1): ``run_build_kb`` (``build-kb``) and
``run_eval_retrieval`` (``eval-retrieval``).
"""

from triage.retrieval.kb import load_kb, run_build_kb
from triage.retrieval.retriever import Retriever
from triage.retrieval.text import build_query


def run_eval_retrieval(*args, **kwargs):
    """CLI hook for ``eval-retrieval`` (see :func:`triage.retrieval.evaluate.run_eval_retrieval`)."""
    from triage.retrieval.evaluate import run_eval_retrieval as _run

    return _run(*args, **kwargs)


__all__ = ["Retriever", "load_kb", "build_query", "run_build_kb", "run_eval_retrieval"]
