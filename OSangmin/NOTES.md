# 실험 및 설계 기록 (`NOTES.md`)

## v0 (2026-12-07): 검색만 모드 + 30문항 골든셋 기준선
- **Markdown 전용 입력**: 한국어 PDF 파싱 깨짐·표 손실 위험을 줄이고 평가·개선 사이클에 집중하기 위해 `.md` 문서만 사용.
- **2인물 가상 데이터(A+B, 총 14문서)**: `lee_doyoon`(NVIDIA Nemotron-Personas-Korea CC BY 4.0 가공)과 `han_seojin`(신규 가상 작성)으로 인물 필터링 및 비교 실험 구성. `SOURCE.md`는 인덱싱 제외.
- **첫 개선(헤더-only 청크 제거)**: 초기 84청크에서 제목 1줄짜리 청크 6개가 L2 정규화 점수를 가로채던 문제를 수정(84 → 78청크) → 인물 필터 적용 기준 `hit@1 0.120 → 0.560`, `MRR@5 0.250 → 0.645`, `unanswerable top1 0.2844 → 0.1385`.

## v1 (2026-12-07): Gemini API + FastAPI + Streamlit
- `.env`로 `LLM_PROVIDER`(`gemini` / `openai_compat` / `mock`), `LLM_MODEL`, `LLM_BASE_URL`을 분리해 Gemini API와 향후 로컬 GPU(Ollama/vLLM) 모델을 코드 수정 없이 교체 가능하게 구현.
- `google-genai` SDK 및 표준 라이브러리 `urllib.request` REST 폴백을 모두 지원하며, `search_only=True` 모드로 API 키 없이도 근거 검색 동작을 보장.
- `app/api.py`(FastAPI)와 `app/ui.py`(Streamlit) 분리 구현 및 단위 테스트 4건 통과.

## v2 · v3 (2026-12-07): BM25 + 벡터 하이브리드(RRF) vs 리랭커 비교
- `src/ragkit/hybrid.py`: 한국어 조사 제거 토크나이저(`kiwipiepy` 자동 연동 + 경량 폴백), Okapi BM25(`k1=1.5, b=0.75`), RRF(`k=60`) 직접 구현.
- `src/ragkit/rerank.py`: 경량 `LexicalOverlapReranker`와 지연 로딩 `CrossEncoderReranker`(`dragonkue/bge-reranker-v2-m3-ko`) 구현.
- **정량 비교 결과 (`scripts/eval_compare.py`, 인물 필터 적용)**:
  - `v0_vector`: `hit@1 0.560`, `hit@3 0.720`, `hit@5 0.800`, `MRR@5 0.645`, `0.30ms`
  - `v2_bm25`: `hit@1 0.640`, `hit@3 0.720`, `hit@5 0.800`, `MRR@5 0.689`, `0.13ms`
  - **`v2_hybrid_rrf`**: `hit@1 0.600`, **`hit@3 0.760`**, `hit@5 0.800`, `MRR@5 0.681`, `0.45ms` → **기본 검색기로 채택**
  - `v3_hybrid_rerank`(경량 어휘 리랭커): `hit@1 0.360`, `hit@3 0.640`, `MRR@5 0.503`, `1.55ms` → **기각** (IDF 없는 단순 단어 겹침이 RRF 순위를 훼손하고 지연만 3.5배 증가; 실제 CrossEncoder는 선택 옵션으로 분리).

## v4 (2026-12-07): 가드레일 + 작은 에이전트 + 오류 분석
- **가드레일(`src/ragkit/guardrails.py`)**: 프롬프트 인젝션 차단, `should_abstain` 사전 거절, `[번호]` 인용 강제 시스템 프롬프트 및 `verify_citations` 검증 추가.
- **작은 에이전트(`src/ragkit/agent.py`)**: `search_portfolio`, `compare_candidates`, `list_projects` 3개 도구 라우팅 + `tool_trace` 기록 + `POST /agent` API 연동.
- **오류 분석(`scripts/error_analysis.py`)**:
  - `v2_hybrid_rrf` 실패 5건은 전부 `multi_hop`(`q21~q25`) 인물 비교 질문. 단일 문서 20문항은 `hit@5 = 1.000`.
  - `PortfolioAgent` 적용 시 `q21~q24` 4건에서 `compare_candidates`가 자동 선택되어 양쪽 지원자 근거를 3건씩 균형 회수 (`q25`는 "각각" 단독 패턴이라 미트리거 — 향후 라우터 확장 포인트).
  - 가드레일 사전 거절: 오거절률(FP) `0.0%` (0/25), 답 없음 사전 거절률(TP) `20.0%` (1/5).
- **전체 단위 테스트**: `v0~v4` 총 18개 테스트 함수 전부 PASS.
