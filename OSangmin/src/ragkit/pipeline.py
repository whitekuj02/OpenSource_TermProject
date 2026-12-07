"""Retrieval, prompt construction and generation with optional LangGraph."""
from time import perf_counter
from typing import TypedDict
from .llm import LLMConfig, generate_answer


class RAGState(TypedDict, total=False):
    question: str
    candidate: str
    top_k: int
    contexts: list
    prompt: str
    answer: str
    citations: list
    latency_ms: float
    mode: str


class RAGPipeline:
    def __init__(self, index, config=None):
        self.index = index
        self.config = config or LLMConfig.from_env()
        self.graph = None
        try:
            from langgraph.graph import StateGraph, END
        except ImportError:
            pass
        else:
            graph = StateGraph(RAGState)
            graph.add_node("retrieve", self._retrieve)
            graph.add_node("build_prompt", self._build_prompt)
            graph.add_node("generate", self._generate)
            graph.set_entry_point("retrieve")
            graph.add_edge("retrieve", "build_prompt")
            graph.add_edge("build_prompt", "generate")
            graph.add_edge("generate", END)
            self.graph = graph.compile()

    def _retrieve(self, state):
        candidate = state.get("candidate")
        hits = self.index.search(state["question"], state["top_k"], None if candidate in (None, "all") else candidate)
        # Zero-similarity results are not evidence.
        hits = [h for h in hits if h["score"] > 0]
        citations = [{"source_doc": h["source_doc"], "section": h["section"], "score": h["score"], "chunk_id": h["chunk_id"], "snippet": h["text"], "candidate": h["candidate"]} for h in hits]
        return {"contexts": hits, "citations": citations}

    def _build_prompt(self, state):
        evidence = "\n\n".join(f"[{i}] {c['source_doc']} | {c['section']}\n{c['text']}" for i, c in enumerate(state["contexts"], 1))
        return {"prompt": f"[근거]\n{evidence or '검색된 근거가 없습니다.'}\n\n[질문]\n{state['question']}"}

    def _generate(self, state):
        if not state["contexts"]:
            answer = "검색된 근거가 없어 답변할 수 없습니다."
        elif state["mode"] == "search_only":
            answer = "검색된 근거 문단입니다.\n\n" + "\n\n".join(c["text"] for c in state["contexts"])
        else:
            answer = generate_answer(state["prompt"], "제공된 근거만 사용하여 한국어로 답하고, 근거가 부족하면 모른다고 말하세요. 관련 근거 번호를 표시하세요.", self.config)
        return {"answer": answer}

    def run(self, question, candidate="all", top_k=5, search_only=False):
        start = perf_counter()
        state = {"question": question, "candidate": candidate, "top_k": top_k, "contexts": [], "prompt": "", "answer": "", "citations": [], "latency_ms": 0.0, "mode": "search_only" if search_only else "answer"}
        if self.graph is not None:
            state = self.graph.invoke(state)
        else:
            for step in (self._retrieve, self._build_prompt, self._generate):
                state.update(step(state))
        state.update(latency_ms=round((perf_counter() - start) * 1000, 2), provider="openai_compat" if self.config.base_url and self.config.provider != "mock" else self.config.provider, model=self.config.model, search_only=search_only)
        return state

    invoke = run

