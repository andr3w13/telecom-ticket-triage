"""Knowledge base: loading, validation and the ``python -m p4_retrieval`` command.

Source of truth is human-editable YAML in ``kb/source/*.yaml`` (one file per intent).
``python -m p4_retrieval`` validates it and writes ``kb/kb.jsonl`` (the contract file used by the
pipeline) and ``kb/COVERAGE.md`` (generated coverage report).

Source articles may contain one extra key, ``basis`` (``corpus`` | ``general``), that
records whether the article is based on real conversations from the corpus. It is used
only for the coverage report and is dropped from ``kb.jsonl`` (schema ``KBArticle``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from p4_retrieval.schemas import KBArticle
from p4_retrieval.utils import ROOT, load_config

KB_ID_RE = re.compile(r"^KB-\d{3}$")
KB_REF_RE = re.compile(r"\bKB-\d{3}\b")
URL_RE = re.compile(r"https?://|www\.|\.com\b|\.org\b", re.IGNORECASE)
PHONE_RE = re.compile(r"\b1-8\d\d\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b|\b\d{3}-\d{4}\b")
SOURCE_ONLY_KEYS = {"basis"}
BASIS_VALUES = {"corpus", "general"}
NOT_COVERED_FILE = "not_covered.yaml"

# Length limits (characters / list sizes). Keep articles short enough for an LLM prompt.
LIMITS = {
    "title": (10, 100),
    "symptom": (10, 200),
    "step": (15, 350),
    "symptoms_count": (2, 6),
    "steps_count": (3, 8),
    "preconditions": (4, 600),  # "None." is allowed
    "escalation": (20, 600),
    "kb_size": (80, 120),
}


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root (absolute paths are kept)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_kb(path: str | Path = "kb/kb.jsonl") -> list[KBArticle]:
    """Load ``kb/kb.jsonl`` into a list of :class:`KBArticle` (file order is kept)."""
    articles: list[KBArticle] = []
    with resolve_path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                articles.append(KBArticle(**json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as e:
                raise ValueError(f"{path}:{line_no}: invalid KB article: {e}") from e
    return articles


def load_kb_source(source_dir: str | Path = "kb/source") -> list[dict[str, Any]]:
    """Read all ``*.yaml`` article files (except ``not_covered.yaml``) as raw dicts."""
    records: list[dict[str, Any]] = []
    for file in sorted(resolve_path(source_dir).glob("*.yaml")):
        if file.name == NOT_COVERED_FILE:
            continue
        with file.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or []
        if not isinstance(data, list):
            raise ValueError(f"{file}: expected a YAML list of articles")
        for rec in data:
            rec = dict(rec)
            rec["_file"] = file.name
            records.append(rec)
    return records


def load_not_covered(source_dir: str | Path = "kb/source") -> list[dict[str, Any]]:
    """Topics deliberately absent from the KB (used for refusal evaluation)."""
    path = resolve_path(source_dir) / NOT_COVERED_FILE
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or []


def _check_len(errors: list[str], where: str, value: str, limits: tuple[int, int]) -> None:
    lo, hi = limits
    if not lo <= len(value) <= hi:
        errors.append(f"{where}: length {len(value)} not in [{lo}, {hi}]")


def validate_kb(records: list[dict[str, Any]], taxonomy: dict[str, list[str]]) -> dict[str, Any]:
    """Validate raw article records against the schema and the taxonomy.

    Args:
        records: raw dicts (from YAML source or from kb.jsonl).
        taxonomy: ``{intent: [sub_intent, ...]}`` from ``../p1_data/taxonomy/taxonomy.yaml``.

    Returns:
        ``{"errors": [...], "warnings": [...], "articles": [KBArticle], "basis": {kb_id: basis},
        "coverage": {"intent/sub_intent": [kb_id, ...]}}``. The KB is valid if ``errors`` is empty.
    """
    errors: list[str] = []
    warnings: list[str] = []
    articles: list[KBArticle] = []
    basis: dict[str, str] = {}
    seen: set[str] = set()

    for i, raw in enumerate(records):
        rec = {k: v for k, v in raw.items() if k != "_file"}
        where = f"{raw.get('_file', 'kb')}#{i} {rec.get('kb_id', '?')}"
        extra = set(rec) - set(KBArticle.model_fields) - SOURCE_ONLY_KEYS
        if extra:
            errors.append(f"{where}: unknown keys {sorted(extra)}")
        b = rec.pop("basis", None)
        if b is not None and b not in BASIS_VALUES:
            errors.append(f"{where}: basis must be one of {sorted(BASIS_VALUES)}")
        rec.setdefault("source", "synthetic")
        try:
            art = KBArticle(**{k: v for k, v in rec.items() if k in KBArticle.model_fields})
        except ValidationError as e:
            errors.append(f"{where}: schema error: {e}")
            continue

        if not KB_ID_RE.match(art.kb_id):
            errors.append(f"{where}: kb_id must look like KB-001")
        if art.kb_id in seen:
            errors.append(f"{where}: duplicate kb_id")
        seen.add(art.kb_id)
        if art.source != "synthetic":
            errors.append(f"{where}: source must be 'synthetic'")
        if art.intent not in taxonomy or art.intent == "other":
            errors.append(f"{where}: intent '{art.intent}' is not a taxonomy intent (or is 'other')")
        elif not art.sub_intents:
            errors.append(f"{where}: sub_intents is empty")
        else:
            bad = [s for s in art.sub_intents if s not in taxonomy[art.intent]]
            if bad:
                errors.append(f"{where}: sub_intents {bad} not in taxonomy[{art.intent}]")

        _check_len(errors, f"{where} title", art.title, LIMITS["title"])
        lo, hi = LIMITS["symptoms_count"]
        if not lo <= len(art.symptoms) <= hi:
            errors.append(f"{where}: {len(art.symptoms)} symptoms, expected {lo}-{hi}")
        lo, hi = LIMITS["steps_count"]
        if not lo <= len(art.steps) <= hi:
            errors.append(f"{where}: {len(art.steps)} steps, expected {lo}-{hi}")
        for j, s in enumerate(art.symptoms):
            _check_len(errors, f"{where} symptom {j}", s, LIMITS["symptom"])
        for j, s in enumerate(art.steps):
            _check_len(errors, f"{where} step {j}", s, LIMITS["step"])
        _check_len(errors, f"{where} preconditions", art.preconditions, LIMITS["preconditions"])
        _check_len(errors, f"{where} escalation", art.escalation, LIMITS["escalation"])

        text = " ".join([art.title, *art.symptoms, *art.steps, art.preconditions, art.escalation])
        if URL_RE.search(text):
            errors.append(f"{where}: contains a URL/domain (use 'Union Mobile app' / menu paths instead)")
        if PHONE_RE.search(text):
            errors.append(f"{where}: contains a phone-number-like string")
        if b is None:
            warnings.append(f"{where}: no 'basis' (corpus/general)")
        basis[art.kb_id] = b or "unknown"
        articles.append(art)

    # Cross references must point to existing articles.
    ids = {a.kb_id for a in articles}
    for art in articles:
        text = " ".join([*art.steps, *art.symptoms, art.preconditions, art.escalation])
        for ref in set(KB_REF_RE.findall(text)):
            if ref not in ids:
                errors.append(f"{art.kb_id}: references missing article {ref}")
            elif ref == art.kb_id:
                warnings.append(f"{art.kb_id}: references itself")

    coverage: dict[str, list[str]] = {}
    for intent, subs in taxonomy.items():
        if intent == "other":
            continue
        for sub in subs:
            key = f"{intent}/{sub}"
            coverage[key] = [a.kb_id for a in articles if a.intent == intent and sub in a.sub_intents]
            if not coverage[key]:
                errors.append(f"coverage: no article for {key}")

    lo, hi = LIMITS["kb_size"]
    if not lo <= len(articles) <= hi:
        warnings.append(f"KB has {len(articles)} articles, target is {lo}-{hi}")
    # Source files are grouped by intent, so kb_ids need not be in order there; kb.jsonl is sorted on write.

    return {"errors": errors, "warnings": warnings, "articles": articles, "basis": basis, "coverage": coverage}


def write_kb_jsonl(articles: list[KBArticle], path: str | Path) -> Path:
    """Write articles (sorted by kb_id) to JSONL, one article per line."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for art in sorted(articles, key=lambda a: a.kb_id):
            f.write(json.dumps(art.model_dump(), ensure_ascii=False) + "\n")
    return out


def render_coverage_md(report: dict[str, Any], not_covered: list[dict[str, Any]]) -> str:
    """Render ``kb/COVERAGE.md`` (Russian, generated - do not edit by hand)."""
    arts: list[KBArticle] = report["articles"]
    by_id = {a.kb_id: a for a in arts}
    basis = report["basis"]
    n_corpus = sum(1 for a in arts if basis.get(a.kb_id) == "corpus")
    lines = [
        "# Покрытие базы знаний (KB)",
        "",
        "> Файл сгенерирован командой `python -m p4_retrieval` из `kb/source/*.yaml`. Не редактируйте его вручную:",
        "> правьте YAML и перезапустите `python -m p4_retrieval` (или `run_build_kb()`).",
        "",
        f"- Статей: **{len(arts)}**; опираются на корпус (`basis: corpus`): **{n_corpus}**, "
        f"на общие знания (`basis: general`): **{len(arts) - n_corpus}**.",
        f"- Покрыто sub-intent: **{sum(1 for v in report['coverage'].values() if v)} / {len(report['coverage'])}** "
        "(все, кроме `other/*`)"
        + (f"; таксономия **v{report['taxonomy_version']}**." if "taxonomy_version" in report else "."),
        "- `basis: corpus` — симптомы и шаги взяты из реальных реплик клиентов и советов агентов корпуса "
        "talkmap (без PII); `general` — общие знания о поддержке мобильной связи.",
        "",
        "## Таблица sub-intent → статьи",
        "",
        "| intent | sub_intent | статьи |",
        "|---|---|---|",
    ]
    for key, ids in report["coverage"].items():
        intent, sub = key.split("/")
        cell = "<br>".join(f"{i} {by_id[i].title}" for i in ids) or "**нет**"
        lines.append(f"| `{intent}` | `{sub}` | {cell} |")

    lines += ["", "## Все статьи", "", "| kb_id | title | intent | sub_intents | basis |", "|---|---|---|---|---|"]
    for a in sorted(arts, key=lambda x: x.kb_id):
        lines.append(f"| {a.kb_id} | {a.title} | `{a.intent}` | {', '.join(a.sub_intents)} | {basis.get(a.kb_id)} |")

    lines += [
        "",
        "## Темы, которых в KB специально НЕТ",
        "",
        "На такие вопросы генератор должен **отказывать** и рекомендовать эскалацию на L2. "
        "Источник: `kb/source/not_covered.yaml` (большинство тем реально встречаются в корпусе). "
        "`nearest_intent` — какой intent, скорее всего, предскажет классификатор: retrieval найдёт статью "
        "этого intent, но она не отвечает на вопрос (hard negative для порога отказа).",
        "",
        "| тема | nearest_intent | почему нет в KB | примеры запросов |",
        "|---|---|---|---|",
    ]
    for t in not_covered:
        ex = "<br>".join(f"«{e}»" for e in t.get("examples", []))
        lines.append(f"| {t['topic']} | `{t.get('nearest_intent', '-')}` | {t.get('reason', '')} | {ex} |")
    lines.append("")
    return "\n".join(lines)


def load_taxonomy(path: str | Path = "../p1_data/taxonomy/taxonomy.yaml") -> dict[str, Any]:
    """Read a taxonomy file: ``{"version": int, "intents": {intent: [sub_intent, ...]}, ...}``.

    A file without ``version`` is treated as v0.
    """
    with resolve_path(path).open(encoding="utf-8") as f:
        tax = yaml.safe_load(f) or {}
    if not isinstance(tax.get("intents"), dict):
        raise ValueError(f"{path}: taxonomy file has no 'intents' mapping")
    tax.setdefault("version", 0)
    return tax


def run_build_kb(
    config_name: str = "retrieval",
    check_only: bool = False,
    strict: bool = True,
    taxonomy_path: str | Path | None = None,
) -> dict[str, Any]:
    """CLI hook for ``python -m p4_retrieval``: validate ``kb/source`` and write ``kb/kb.jsonl`` + ``kb/COVERAGE.md``.

    Args:
        config_name: retrieval config name (keys ``kb_path``, ``kb_source_dir``, ``coverage_path``,
            ``taxonomy_path``, ``kb_taxonomy_version``).
        check_only: only validate the existing ``kb.jsonl`` (no source, nothing is written).
        strict: raise ``ValueError`` if validation finds errors.
        taxonomy_path: override of ``cfg["taxonomy_path"]`` (default ``../p1_data/taxonomy/taxonomy.yaml``).

    Returns:
        The validation report (see :func:`validate_kb`) plus ``written`` paths and ``taxonomy_version``.
    """
    cfg = load_config(config_name)
    tax_path = taxonomy_path or cfg.get("taxonomy_path", "../p1_data/taxonomy/taxonomy.yaml")
    tax = load_taxonomy(tax_path)
    kb_path = cfg.get("kb_path", "kb/kb.jsonl")
    source_dir = cfg.get("kb_source_dir", "kb/source")

    if check_only:
        records = [a.model_dump() for a in load_kb(kb_path)]
    else:
        records = load_kb_source(source_dir)
    report = validate_kb(records, tax["intents"])
    report["taxonomy_version"] = tax["version"]
    expected = cfg.get("kb_taxonomy_version")
    if expected is not None and tax["version"] != expected:
        report["errors"].insert(
            0,
            f"taxonomy: {tax_path} is v{tax['version']}, but the KB is labeled for v{expected}; "
            "use the matching taxonomy file (taxonomy_path=...) or relabel kb/source",
        )
    for w in report["warnings"]:
        print(f"[build-kb] WARNING {w}")
    for e in report["errors"]:
        print(f"[build-kb] ERROR {e}")
    if report["errors"] and strict:
        raise ValueError(f"KB validation failed with {len(report['errors'])} error(s)")

    report["written"] = []
    if not check_only and not report["errors"]:
        report["written"].append(str(write_kb_jsonl(report["articles"], kb_path)))
        cov_path = resolve_path(cfg.get("coverage_path", "kb/COVERAGE.md"))
        with cov_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(render_coverage_md(report, load_not_covered(source_dir)))
        report["written"].append(str(cov_path))

    n_cov = sum(1 for v in report["coverage"].values() if v)
    print(
        f"[build-kb] taxonomy=v{tax['version']}  articles={len(report['articles'])} "
        f"sub_intents covered={n_cov}/{len(report['coverage'])} "
        f"errors={len(report['errors'])} warnings={len(report['warnings'])}"
    )
    for p in report["written"]:
        print(f"[build-kb] wrote {Path(p).name}")
    return report
