"""Streamlit chat interface for the local pipeline or FastAPI server."""
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import streamlit as st
from ragkit.indexing import load_or_build_index
from ragkit.pipeline import RAGPipeline

st.set_page_config(page_title="포트폴리오 RAG")
st.title("포트폴리오 질의응답")
with st.sidebar:
    candidate = st.selectbox("지원자", ["전체", "이도윤", "한서진"])
    search_only = st.toggle("검색만")
    top_k = st.slider("검색 근거 수", 1, 10, 5)
    mode = st.radio("실행 방식", ["로컬 직접 실행", "FastAPI"])
    url = st.text_input("FastAPI URL", "http://localhost:8000") if mode == "FastAPI" else ""

@st.cache_resource
def local_pipeline():
    return RAGPipeline(load_or_build_index())

if "messages" not in st.session_state:
    st.session_state.messages = []
examples = ["이도윤의 주요 프로젝트는 무엇인가요?", "한서진의 RAG 경험은 무엇인가요?", "두 지원자의 프로젝트 경험을 비교해 주세요.", "두 지원자의 출생지는 어디인가요?"]
cols = st.columns(4)
selected = None
for col, question in zip(cols, examples):
    if col.button(question):
        selected = question
question = st.chat_input("질문을 입력하세요") or selected
if question:
    payload = {"question": question, "candidate": {"전체": "all", "이도윤": "lee_doyoon", "한서진": "han_seojin"}[candidate], "top_k": top_k, "search_only": search_only}
    try:
        if mode == "FastAPI":
            req = Request(url.rstrip("/") + "/ask", json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
            with urlopen(req, timeout=90) as response:
                result = json.load(response)
        else:
            result = local_pipeline().run(**payload)
        st.session_state.messages.append((question, result))
    except Exception as exc:
        st.error(f"요청을 처리하지 못했습니다: {type(exc).__name__}")
for question, result in st.session_state.messages:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(result["answer"])
        st.caption(f"{result['latency_ms']} ms")
        with st.expander("검색 근거"):
            for citation in result["citations"]:
                st.markdown(f"**{citation['source_doc']} · {citation['section']}** (점수 {citation['score']:.4f})")
                st.write(citation["snippet"])
