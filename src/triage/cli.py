"""Single entry point: python -m triage.cli <command> [options].

Imports are lazy, so the CLI starts without torch. Commands marked (GPU) are
meant for Colab; see the notebooks in notebooks/.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable


def _print(result: Any) -> None:
    if result is None:
        return
    if hasattr(result, "model_dump_json"):
        print(result.model_dump_json(indent=2))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


# ---------- P1: data and labeling ----------
def _data(a):
    from triage.data.io import run_data
    return run_data(download=a.download, force=a.force)


def _eda(a):
    from triage.data.eda import run_eda
    return run_eda(n_conversations=a.n_conversations)


def _sample(a):
    from triage.data.sample import run_sample
    return run_sample(force=a.force)


def _label(a):
    from triage.labeling.llm_label import run_label
    return run_label(limit=a.limit, backend=a.backend)


def _gold_export(a):
    from triage.labeling.gold import run_annotation_export
    return run_annotation_export(blind_overlap=not a.no_blind)


def _gold_import(a):
    from triage.labeling.gold import run_gold_import
    return run_gold_import(strict=not a.no_strict)


def _gold_assisted(a):
    from pathlib import Path

    from triage.labeling.gold import run_gold_assisted
    return run_gold_assisted(Path(a.human_sheet), a.human_rows, Path(a.assistant))


def _split(a):
    from triage.data.split import run_split
    return run_split(provisional_test=not a.final)


# ---------- P2: classification ----------
def _train_baseline(a):
    from triage.classification.commands import run_train_baseline
    return run_train_baseline()


def _train_intent(a):
    from triage.classification.commands import run_train_intent
    return run_train_intent()


def _error_analysis(a):
    from triage.classification.commands import run_error_analysis
    return run_error_analysis(split=a.split)


# ---------- P3: attributes and NER ----------
def _train_attributes(a):
    from triage.attributes.train import run_train_attributes
    return run_train_attributes(model=a.model)


def _eval_attributes(a):
    from triage.attributes.train import run_attributes_ablation
    return run_attributes_ablation(split=a.split)


def _train_ner(a):
    from triage.ner.train import run_train_ner
    return run_train_ner()


def _eval_ner(a):
    from triage.ner.train import run_eval_ner
    return run_eval_ner(backend=a.backend)


# ---------- P4: KB and retrieval ----------
def _build_kb(a):
    from triage.retrieval import run_build_kb
    return run_build_kb(check_only=a.check)


def _eval_retrieval(a):
    from triage.retrieval import run_eval_retrieval
    return run_eval_retrieval()


# ---------- P5: generation ----------
def _eval_generation(a):
    from triage.generation.evaluate import run_eval_generation
    return run_eval_generation()


# ---------- integration ----------
def _eval_all(a):
    from triage.classification.commands import run_summary
    return run_summary()


def _demo(a):
    from triage.pipeline import TriagePipeline
    pipeline = TriagePipeline()
    print(json.dumps({"component_status": pipeline.status}, indent=2), file=sys.stderr)
    return pipeline.run(a.text)


Setup = Callable[[argparse.ArgumentParser], None]
COMMANDS: dict[str, tuple[Callable[[argparse.Namespace], Any], str, Setup | None]] = {
    "data": (_data, "convert raw CSV to parquet (--download to fetch from HF)",
             lambda p: (p.add_argument("--download", action="store_true"), p.add_argument("--force", action="store_true"))),
    "eda": (_eda, "exploratory analysis on a sample of conversations",
            lambda p: p.add_argument("--n-conversations", type=int, default=20000)),
    "sample": (_sample, "build the stratified labeling sample", lambda p: p.add_argument("--force", action="store_true")),
    "label": (_label, "(GPU) LLM silver labeling",
              lambda p: (p.add_argument("--limit", type=int), p.add_argument("--backend"))),
    "gold-export": (_gold_export, "write annotation sheets for the team",
                    lambda p: p.add_argument("--no-blind", action="store_true", help="prefill overlap rows with LLM labels")),
    "gold-import": (_gold_import, "import filled sheets, compute kappa, write gold",
                    lambda p: p.add_argument("--no-strict", action="store_true")),
    "gold-assisted": (_gold_assisted, "gold from a partial human sheet + a second LLM annotator",
                      lambda p: (p.add_argument("--human-sheet", required=True),
                                 p.add_argument("--human-rows", type=int, required=True),
                                 p.add_argument("--assistant", default="data/annotation/claude_labels.jsonl"))),
    "split": (_split, "write train/val/test splits",
              lambda p: p.add_argument("--final", action="store_true", help="use gold as test (after gold-import)")),
    "train-baseline": (_train_baseline, "TF-IDF baselines for intent/sub-intent", None),
    "train-intent": (_train_intent, "(GPU) transformer for intent/sub-intent", None),
    "error-analysis": (_error_analysis, "confusion matrices and top errors",
                       lambda p: p.add_argument("--split", default="test")),
    "train-attributes": (_train_attributes, "sentiment/urgency models",
                         lambda p: p.add_argument("--model", default="tfidf", choices=["tfidf", "transformer"])),
    "eval-attributes": (_eval_attributes, "urgency rules ablation", lambda p: p.add_argument("--split", default="val")),
    "train-ner": (_train_ner, "(GPU) token-classification NER", None),
    "eval-ner": (_eval_ner, "entity-level F1",
                 lambda p: p.add_argument("--backend", default="rules", choices=["rules", "model", "gliner"])),
    "build-kb": (_build_kb, "build and validate kb/kb.jsonl", lambda p: p.add_argument("--check", action="store_true")),
    "eval-retrieval": (_eval_retrieval, "Recall@k / MRR on the retrieval dev set", None),
    "eval-generation": (_eval_generation, "groundedness, citations, refusal metrics", None),
    "eval-all": (_eval_all, "summary table of reports/metrics", None),
    "demo": (_demo, "run the full pipeline on one message",
             lambda p: p.add_argument("--text", default="My internet has been very slow since Monday on my iPhone 13")),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="triage")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text, setup) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if setup:
            setup(p)
    args = parser.parse_args(argv)
    _print(COMMANDS[args.command][0](args))


if __name__ == "__main__":
    main()
