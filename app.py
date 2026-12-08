"""Streamlit entry point for the cancer genomics research workbench."""

import hashlib
from pathlib import Path
import re

import streamlit as st

from genomics import cohort, evidence, ui

st.set_page_config(page_title="Cancer Genomics Workbench", page_icon="🧬", layout="wide")

PAGES = ("Research chat", "Cohort explorer", "Model lab", "Embeddings", "Evidence library")
PROMPTS = (
    "How does scGPT learn single-cell embeddings?",
    "How many samples are in COAD?",
    "Compare mut_KRAS in COAD vs LUAD",
)

st.markdown("""
<style>
    .block-container {max-width: 1180px; padding-top: 2.8rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(18,133,120,.18);}
    [data-testid="stMetric"] {
        border: 1px solid rgba(18,133,120,.23);
        background: rgba(18,133,120,.045);
        padding: 1rem 1.15rem;
        border-radius: .85rem;
    }
    .workbench-heading {
        border-left: 4px solid #128578;
        padding: .2rem 0 .2rem 1rem;
        margin-bottom: 1.65rem;
        font-family: Inter, system-ui, sans-serif;
    }
    .workbench-heading h1 {font-size: clamp(1.8rem, 4vw, 2.8rem); padding: 0; margin: 0;}
    .workbench-heading p {margin: .35rem 0 0; opacity: .8;}
</style>
<div class="workbench-heading">
    <h1>Cancer Genomics Workbench</h1>
    <p>Research literature, cohort statistics, and multi-omics models</p>
</div>
""", unsafe_allow_html=True)


@st.cache_data
def demo_data():
    return cohort.demo_cohort()


def local_csvs():
    downloads = Path.home() / "Downloads"
    readable = {}
    for path in downloads.glob("*.csv"):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as stream:
                stream.read(1)
            readable[path.name] = path
        except OSError:
            continue
    return readable


def dataset_selector():
    st.sidebar.markdown("**Active cohort**")
    local_files = local_csvs()
    source_options = ["Synthetic demo", "Upload CSV"]
    if local_files:
        source_options.append("CSV from Downloads")
    source = st.sidebar.radio("Data source", source_options,
                              label_visibility="collapsed")
    demo = demo_data()
    if source == "Synthetic demo":
        frame, key, label = demo, "demo", "Synthetic demo cohort"
    elif source == "Upload CSV":
        label = "Uploaded research cohort"
        frame, key = None, "empty"
        uploaded = st.sidebar.file_uploader("Cohort CSV", type="csv", key="cohort_csv")
        if uploaded is not None:
            content = uploaded.getvalue()
            try:
                frame = cohort.read_any_csv(content)
                key = hashlib.sha256(content).hexdigest()
            except ValueError as error:
                st.sidebar.error(str(error))
    else:
        selected = st.sidebar.selectbox("Choose a CSV", sorted(local_files))
        path = local_files[selected]
        try:
            content = path.read_bytes()
            frame = cohort.read_any_csv(content)
            key = hashlib.sha256(content).hexdigest()
            label = f"Local CSV · {selected}"
        except (OSError, ValueError) as error:
            frame, key, label = None, "empty", "Local CSV"
            st.sidebar.error(str(error))
    st.sidebar.download_button(
        "Download demo cohort", demo.to_csv(index=False).encode("utf-8"),
        "synthetic_cohort.csv", "text/csv",
    )
    st.sidebar.caption("For research and education. Use synthetic or de-identified data.")
    return frame, key, label


def answer(prompt, topic, frame, label):
    if re.search(r"\b(my|this) (?:patient|tumou?r|diagnosis)\b|\bshould i (?:take|use|start)\b",
                 prompt, flags=re.IGNORECASE):
        return {"text": "This workspace answers research questions about literature and cohort data. "
                        "Ask about a published study, a pathway, or the active cohort."}
    if frame is not None and "cancer_type" in frame.columns:
        try:
            result = cohort.cohort_question(prompt, frame)
        except ValueError as error:
            return {"text": str(error)}
        if result:
            text, table = result
            return {"text": text, "table": table, "label": label}
    if frame is not None:
        try:
            result = cohort.tabular_question(prompt, frame, label)
        except ValueError as error:
            return {"text": str(error)}
        if result:
            text, table = result
            return {"text": text, "table": table, "label": label}
    sources = evidence.retrieve(prompt, topic)
    if not sources:
        return {"text": "The selected evidence library has no close match for that question. "
                        "Try a paper name, a gene symbol, or another topic filter."}
    model = evidence.local_model()
    claims = evidence.synthesize(prompt, sources, model) if model else None
    if claims == ():
        return {"text": "The local model found insufficient evidence for a direct answer.",
                "sources": sources}
    return {"sources": sources, "claims": claims,
            "text": "Local model synthesis. Check each statement against its source." if claims
                    else "Retrieved evidence"}


def render_answer(message):
    if message.get("label"):
        st.caption(message["label"])
    st.text(message["text"])
    if message.get("table") is not None:
        st.dataframe(message["table"], use_container_width=True)
    sources = message.get("sources", ())
    if claims := message.get("claims"):
        by_id = {item.id: item for item in sources}
        for statement, ident in claims:
            st.text(statement)
            st.markdown(f"[{ident} · {by_id[ident].title}]({by_id[ident].url})")
    for item in sources:
        ui.source_card(item)


def chat_view(frame, key, label):
    st.header("Research chat")
    st.caption("Ask about the 12 research papers, curated genes and variants, or the active cohort.")
    active_model = evidence.local_model()
    st.caption(f"Optional synthesis model · {active_model}" if active_model else "Local evidence retrieval")
    with st.expander("Supported cohort questions"):
        st.text("Count samples by cancer type")
        st.text("How many samples are in COAD?")
        st.text("Compare survival for BRCA vs LUAD")
        st.text("Compare mut_KRAS in COAD vs LUAD")
    topics = ["All topics", *sorted({item.topic for item in evidence.library()
                                    + evidence.graph_evidence()})]
    topic = st.selectbox("Evidence topic", topics)
    if st.session_state.get("chat_scope") != key:
        st.session_state.chat_scope = key
        st.session_state.history = []
    transcript = st.session_state.history
    if transcript and st.button("Clear conversation"):
        transcript.clear()
    prompt = None
    if not transcript:
        for column, example in zip(st.columns(3), PROMPTS):
            if column.button(example, use_container_width=True):
                prompt = example
    for question, response in transcript:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            render_answer(response)
    typed = st.chat_input("Ask a research question", max_chars=500)
    prompt = (typed or prompt or "").strip()
    if prompt:
        with st.chat_message("user"):
            st.text(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Checking sources…"):
                response = answer(prompt, topic, frame, label)
            render_answer(response)
        transcript.append((prompt, response))


st.sidebar.title("Genomics Workbench")
page = st.sidebar.radio("Workspace", PAGES)
frame, data_key, dataset_label = dataset_selector()
if frame is not None and (dataset_label == "Uploaded research cohort" or
                          dataset_label.startswith("Local CSV")):
    with st.expander("Uploaded CSV input data", expanded=True):
        st.caption(f"{len(frame):,} rows × {len(frame.columns):,} columns. This table is the active input for analysis and training.")
        st.dataframe(frame.head(100), use_container_width=True, hide_index=True)
if page == "Research chat":
    chat_view(frame, data_key, dataset_label)
elif page == "Evidence library":
    ui.library_view()
elif page == "Embeddings":
    ui.embeddings_view()
elif frame is None:
    st.info("Upload a valid cohort CSV or choose the synthetic demo in the sidebar.")
elif page == "Cohort explorer":
    if "cancer_type" in frame.columns:
        ui.cohort_view(frame, dataset_label)
    else:
        st.info("Cohort explorer needs a cancer_type column. Use Model lab for arbitrary CSV classification.")
elif page == "Model lab":
    ui.models_view(frame, data_key)
