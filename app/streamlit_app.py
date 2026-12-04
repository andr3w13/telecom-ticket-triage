"""Demo UI. Run: streamlit run app/streamlit_app.py. Owner: P5."""

import streamlit as st

from triage.pipeline import TriagePipeline

st.set_page_config(page_title="Telecom Ticket Triage", layout="wide")
st.title("Telecom Support Ticket Triage")


@st.cache_resource
def get_pipeline() -> TriagePipeline:
    return TriagePipeline()


text = st.text_area("Сообщение клиента", "My internet has been very slow since Monday on my iPhone 13")
if st.button("Обработать") and text.strip():
    r = get_pipeline().run(text)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Intent", r.intent.label, f"{r.intent.confidence:.2f}")
    c2.metric("Sub-intent", r.sub_intent.label)
    c3.metric("Urgency", r.urgency.label)
    c4.metric("Sentiment", r.sentiment.label)
    st.subheader("Маршрут")
    st.write(f"{r.route.queue} · {r.route.priority} · SLA {r.route.sla_minutes} мин")
    st.subheader("Сущности")
    st.write(r.entities or "—")
    st.subheader("Статьи KB")
    for a in r.articles:
        st.write(f"**{a.kb_id}** {a.title} ({a.score:.2f})")
    st.subheader("Черновик ответа")
    if r.draft.refused:
        st.warning(f"Отказ: {r.draft.refusal_reason}. Рекомендуется эскалация на L2.")
    else:
        st.write(r.draft.text)
