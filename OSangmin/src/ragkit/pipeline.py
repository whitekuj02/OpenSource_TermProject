"""Retrieval, prompt construction and generation with optional LangGraph."""
from time import perf_counter
from typing import TypedDict
from .llm import LLMConfig, generate_answer
from .guardrails import check_input_safety, should_abstain, verify_citations, GUARDED_SYSTEM_PROMPT, REFUSAL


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

    def run(self, question, candidate="all", top_k=5, search_only=False, enable_guardrails=True, vector_index=None):
        start = perf_counter()
        state = {"question": question, "candidate": candidate, "top_k": top_k, "contexts": [], "prompt": "", "answer": "", "citations": [], "mode": "search_only" if search_only else "answer"}
        safe, reason = check_input_safety(question) if enable_guardrails else (True, "")
        state.update(abstained=not safe, abstain_reason=reason)
        if safe:
            state.update(self._retrieve(state))
            vector = vector_index or getattr(self.index, "vector_index", None)
            if vector is None and hasattr(self.index, "vectors"):
                vector = self.index
            if vector is None and hasattr(self.index, "base_retriever"):
                vector = getattr(self.index.base_retriever, "vector_index", None)
            vector_hits = vector.search(question, top_k=1, candidate=None if candidate in (None, "all") else candidate) if vector is not None and enable_guardrails else []
            score = vector_hits[0]["score"] if vector_hits else (0.0 if vector is not None else None)
            abstain, reason = should_abstain(question, state["contexts"], score) if enable_guardrails else (False, "")
            state.update(abstained=abstain, abstain_reason=reason)
            if not abstain:
                state.update(self._build_prompt(state))
                if search_only:
                    state["answer"] = "검색된 근거 문단입니다.\n\n" + "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(state["contexts"], 1))
                elif enable_guardrails:
                    state["answer"] = generate_answer(state["prompt"], GUARDED_SYSTEM_PROMPT, self.config)
                else:
                    state.update(self._generate(state))
        if state["abstained"]:
            state["answer"] = REFUSAL
        state.update(citation_check=verify_citations(state["answer"], len(state["contexts"])), latency_ms=round((perf_counter() - start) * 1000, 2), provider="openai_compat" if self.config.base_url and self.config.provider != "mock" else self.config.provider, model=self.config.model, search_only=search_only)
        return state

    ask = run
    invoke = run
