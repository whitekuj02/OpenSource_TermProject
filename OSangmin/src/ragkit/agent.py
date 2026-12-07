"""Deterministic tool routing for portfolio questions."""
from .pipeline import RAGPipeline
from .llm import LLMConfig
from .guardrails import check_input_safety, verify_citations, REFUSAL
from .documents import CANDIDATES


class PortfolioAgent:
    def __init__(self, vector_index, hybrid_retriever, llm_config=None):
        self.vector_index, self.hybrid_retriever, self.llm_config = vector_index, hybrid_retriever, llm_config

    def search_portfolio(self, query, candidate=None, top_k=5):
        return self.hybrid_retriever.search(query, top_k=top_k, candidate=None if candidate in (None, "all") else candidate)

    def compare_candidates(self, topic, top_k_per_candidate=3):
        groups = [self.search_portfolio(topic, c, top_k_per_candidate) for c in CANDIDATES]
        return [group[i] for i in range(top_k_per_candidate) for group in groups if i < len(group)]

    def list_projects(self, candidate=None):
        if candidate not in (None, "all") and candidate not in CANDIDATES:
            raise ValueError(f"Unknown candidate: {candidate}")
        projects = {}
        for chunk in self.vector_index.chunks:
            if chunk.get("doc_type") != "project" or (candidate not in (None, "all") and chunk.get("candidate") != candidate):
                continue
            path = chunk["source_doc"]
            if path not in projects:
                projects[path] = {"title": chunk.get("section", "").split(" > ")[0], "path": path,
                                  "summary": chunk.get("text", ""), "candidate": chunk["candidate"]}
        return list(projects.values())

    def run(self, question, candidate=None, search_only=False):
        candidate = None if candidate in (None, "", "all") else candidate
        safe, reason = check_input_safety(question)
        if not safe:
            config = self.llm_config or LLMConfig.from_env()
            return {"question": question, "candidate": candidate, "answer": REFUSAL,
                    "abstained": True, "abstain_reason": reason,
                    "tool_trace": [{"tool": "input_guard", "blocked": True, "reason": reason}],
                    "citations": [], "contexts": [], "search_only": search_only,
                    "top_k": 5, "prompt": "", "mode": "search_only" if search_only else "answer",
                    "latency_ms": 0.0,
                    "provider": "openai_compat" if config.base_url and config.provider != "mock" else config.provider,
                    "model": config.model,
                    "citation_check": verify_citations(REFUSAL, 0)}
        trace = []
        hits = []
        projects = []
        if safe:
            if any(word in question for word in ("비교", "차이", "둘 다", "두 사람", "이도윤과 한서진")):
                name, args = "compare_candidates", {"topic": question, "top_k_per_candidate": 3}
                hits = self.compare_candidates(**args)
            elif any(word in question for word in ("프로젝트 목록", "어떤 프로젝트", "프로젝트들")):
                name, args = "list_projects", {"candidate": candidate}
                projects = self.list_projects(**args)
                paths = {p["path"] for p in projects}
                hits = [dict(c, score=1.0) for c in self.vector_index.chunks if c.get("source_doc") in paths]
                # One representative chunk per project.
                hits = list({c["source_doc"]: c for c in reversed(hits)}.values())[::-1]
            else:
                name, args = "search_portfolio", {"query": question, "candidate": candidate, "top_k": 5}
                hits = self.search_portfolio(**args)
            trace.append({"tool": name, "arguments": args, "count": len(projects) if name == "list_projects" else len(hits)})
        class Results:
            def search(self, query, top_k=5, candidate=None):
                return hits
        pipeline = RAGPipeline(Results(), self.llm_config)
        # Comparisons and listings intentionally cover both candidates when requested.
        filter_candidate = None if trace and trace[0]["tool"] == "compare_candidates" else candidate
        result = pipeline.run(question, filter_candidate, max(5, len(hits)), search_only, vector_index=self.vector_index)
        result["tool_trace"] = trace
        if projects:
            result["projects"] = projects
        return result
