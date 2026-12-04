"""Demo UI. Owner: P5.

Run from the repo root:
    streamlit run app/streamlit_app.py

Offline mode (no GPU, no internet): choose LLM backend "mock" or "cache" in the
sidebar. The backend is passed to the pipeline via TRIAGE_LLM_BACKEND, which
triage.generation.LLMClient.from_config reads.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for ui_helpers when run from another dir

from ui_helpers import (  # noqa: E402
    PRESETS,
    explain_refusal,
    highlight_entities,
    load_kb_index,
    parse_history,
    render_draft_html,
)

from triage.api.validation import InputError, validate_context, validate_text  # noqa: E402
from triage.utils import load_config  # noqa: E402

BACKEND_LABELS = {
    "mock": "mock — offline, экстрактивный ответ без LLM",
    "cache": "cache — offline, ответы реальной LLM из кеша",
    "transformers": "transformers — реальная LLM (нужен GPU)",
}

st.set_page_config(page_title="Telecom Ticket Triage", layout="wide")


@st.cache_resource(show_spinner="Загружаем модели...")
def get_pipeline(backend: str, profile: str):
    """One pipeline per (backend, profile). Env vars are read by LLMClient.from_config."""
    os.environ["TRIAGE_LLM_BACKEND"] = backend
    if profile:
        os.environ["TRIAGE_LLM_PROFILE"] = profile
    else:
        os.environ.pop("TRIAGE_LLM_PROFILE", None)
    from triage.pipeline import TriagePipeline

    return TriagePipeline()


@st.cache_data
def get_kb_index() -> dict:
    gen_cfg = load_config("generation")
    retrieval_cfg = load_config("retrieval")
    paths = [retrieval_cfg.get("kb_path", "kb/kb.jsonl"), gen_cfg.get("eval", {}).get("kb_path", "")]
    return {k: v.model_dump() for k, v in load_kb_index([p for p in paths if p]).items()}


def apply_preset() -> None:
    preset = next((p for p in PRESETS if p["name"] == st.session_state["preset"]), None)
    if preset:
        st.session_state["text"] = preset["text"]
        st.session_state["history"] = preset["history"]


# ------------------------------------------------------------------ sidebar
llm_cfg = load_config("llm")
api_limits = load_config("generation").get("api", {})
default_backend = os.environ.get("TRIAGE_LLM_BACKEND", llm_cfg.get("backend", "mock"))

with st.sidebar:
    st.header("Настройки")
    backend = st.radio(
        "LLM для черновика",
        list(BACKEND_LABELS),
        index=list(BACKEND_LABELS).index(default_backend) if default_backend in BACKEND_LABELS else 0,
        format_func=BACKEND_LABELS.get,
    )
    profiles = [""] + sorted((llm_cfg.get("profiles") or {}).keys())
    profile = st.selectbox("Профиль модели", profiles, format_func=lambda p: p or "по умолчанию")
    model_id = (llm_cfg.get("profiles") or {}).get(profile, {}).get("model_id", llm_cfg.get("model_id"))
    st.caption(f"Модель: `{model_id if backend != 'mock' else 'mock'}`")
    if backend == "mock":
        st.info("Offline-режим: черновик собирается из шагов статьи без LLM.")
    elif backend == "cache":
        st.info("Offline-режим: ответы LLM берутся из data/cache/llm (заполняется прогоном в Colab).")
    show_json = st.checkbox("Показать сырой JSON", value=False)

# --------------------------------------------------------------------- input
st.title("Telecom Support Ticket Triage")
st.caption("Сообщение клиента → тема, срочность, сущности, маршрут, статьи базы знаний и черновик ответа агенту.")

if "text" not in st.session_state:
    st.session_state["text"] = PRESETS[0]["text"]
    st.session_state["history"] = PRESETS[0]["history"]

st.selectbox("Пример для демо", [p["name"] for p in PRESETS], key="preset", on_change=apply_preset)
col_in, col_hist = st.columns([3, 2])
with col_in:
    st.text_area("Сообщение клиента (на английском)", key="text", height=120)
with col_hist:
    st.text_area(
        "История диалога (необязательно)", key="history", height=120,
        help="Одна реплика на строку: `agent: ...` или `client: ...`, от старых к новым.",
    )

if not st.button("Обработать", type="primary"):
    st.stop()

try:
    text = validate_text(st.session_state["text"], api_limits)
    context = validate_context(parse_history(st.session_state["history"]), api_limits)
except InputError as e:
    st.error(f"Некорректный ввод ({e.code}): {e.message}")
    st.stop()

try:
    pipeline = get_pipeline(backend, profile)
    t0 = time.perf_counter()
    r = pipeline.run(text, context)
    wall_ms = (time.perf_counter() - t0) * 1000
except Exception as e:  # noqa: BLE001 - show the error instead of a stack trace
    st.error(f"Ошибка пайплайна: {type(e).__name__}: {e}")
    st.stop()

# -------------------------------------------------------------------- output
c1, c2, c3, c4 = st.columns(4)
c1.metric("Intent", r.intent.label, f"conf {r.intent.confidence:.2f}", delta_color="off")
c2.metric("Sub-intent", r.sub_intent.label, f"conf {r.sub_intent.confidence:.2f}", delta_color="off")
c3.metric("Urgency", r.urgency.label, f"conf {r.urgency.confidence:.2f}", delta_color="off")
c4.metric("Sentiment", r.sentiment.label, f"conf {r.sentiment.confidence:.2f}", delta_color="off")

st.subheader("Маршрут")
st.markdown(
    f"Очередь **{r.route.queue}** · приоритет **{r.route.priority}** · SLA **{r.route.sla_minutes} мин**"
)

st.subheader("Сообщение и сущности")
st.markdown(highlight_entities(text, r.entities), unsafe_allow_html=True)
if not r.entities:
    st.caption("Сущности не найдены.")

left, right = st.columns([2, 3])
with left:
    st.subheader("Статьи базы знаний")
    kb_index = get_kb_index()
    if not r.articles:
        st.caption("Статьи не найдены.")
    for a in r.articles:
        with st.expander(f"{a.kb_id} — {a.title}  (score {a.score:.3f})"):
            article = kb_index.get(a.kb_id)
            if article:
                if article.get("preconditions"):
                    st.markdown(f"*Условия:* {article['preconditions']}")
                for i, step in enumerate(article.get("steps", []), start=1):
                    st.markdown(f"{i}. {step}")
                if article.get("escalation"):
                    st.markdown(f"*Эскалация:* {article['escalation']}")
            else:
                st.caption("Текст статьи недоступен локально.")

with right:
    st.subheader("Черновик ответа агенту")
    d = r.draft
    if d.refused:
        st.warning(
            f"**Черновик не сформирован:** {explain_refusal(d.refusal_reason)}.\n\n"
            "Рекомендуется эскалация на **L2**."
        )
    else:
        st.markdown(render_draft_html(d.text), unsafe_allow_html=True)
        if d.citations:
            st.caption("Источники: " + ", ".join(d.citations))
        if d.grounded:
            st.success("Все утверждения подтверждены статьями базы знаний.")
    if d.unsupported_sentences:
        title = "Удалены неподтверждённые предложения" if not d.refused else "Неподтверждённые предложения"
        with st.expander(f"{title}: {len(d.unsupported_sentences)}", expanded=not d.refused):
            for s in d.unsupported_sentences:
                st.markdown(f"- {s}")

st.subheader("Задержка")
latency = {k: round(v, 1) for k, v in r.latency_ms.items()}
latency.setdefault("total_wall", round(wall_ms, 1))
st.write(latency)

if show_json:
    st.code(json.dumps(r.model_dump(), indent=2, ensure_ascii=False), language="json")
