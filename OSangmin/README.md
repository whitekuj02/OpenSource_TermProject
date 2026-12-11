# 가상 지원자 포트폴리오·이력서 Q&A RAG 챗봇 (`OSangmin`)

> 오픈소스 SW 텀프로젝트 — 데이터 교체형 포트폴리오 RAG 파이프라인 (v0 → v4 단계적 개선 및 정량 평가)

## 1. 프로젝트 개요
지원자의 이력서·자기소개서·프로젝트 문서를 Markdown(`.md`) 형태로 입력받아, 근거 기반으로 질문에 답하고 검색·답변·안전성 품질을 정량 평가하는 RAG 애플리케이션입니다.
공개 저장소에는 **100% 가상 지원자 데이터만** 사용하며, 추후 문서를 교체해 개인 포트폴리오 챗봇으로 재활용할 수 있도록 데이터와 파이프라인을 분리했습니다.

### 핵심 구현 기능 (v0 → v4)
- **v0 (검색·평가 기준선)**: 커스텀 패키지(`src/ragkit/`), Markdown 헤더 인지 청킹(헤더-only 청크 제거), 30문항 골든셋(`hit@1/3/5`, `MRR@5`), 오프라인 TF-IDF + `SentenceTransformer`(`KURE-v1`) 확장 구조
- **v1 (LLM 앱·웹 서빙)**: `.env` 기반 설정 분리(**Gemini API** + **OpenAI 호환 엔드포인트**로 로컬 Ollama/vLLM 교체 가능), LangGraph 호환 `RAGPipeline`, **FastAPI** 백엔드(`app/api.py`), **Streamlit** 웹 UI(`app/ui.py`), 검색만 모드(`search_only`)
- **v2 (하이브리드 검색)**: 한국어 조사 제거 `BM25Index` + 벡터 검색을 **RRF(k=60)**로 융합한 `HybridRetriever`
- **v3 (리랭킹 실험 및 트레이드오프 분석)**: 경량 어휘 리랭커(`LexicalOverlapReranker`)와 `CrossEncoderReranker`(`bge-reranker-v2-m3-ko`) 구현 후 정량 비교 → 단순 어휘 리랭커는 `hit@1` 하락 및 지연 증가를 확인해 기본값에서 기각하고 **`hybrid`(RRF)를 기본 검색기로 채택**
- **v4 (가드레일·작은 에이전트·오류 분석)**: 프롬프트 인젝션 차단, 유사도·어휘 겹침 기반 **답 없음 거절(`should_abstain`)**, `[번호]` 인용 검증(`verify_citations`), 도구 3개(`search_portfolio`, `compare_candidates`, `list_projects`) 라우팅 에이전트(`PortfolioAgent`), `POST /agent` 엔드포인트, 실패 사례 자동 분석(`scripts/error_analysis.py`)

---

## 2. 가상 데모 데이터 구성 및 출처·라이선스
실제 개인정보는 포함하지 않으며, 서로 다른 직무 배경의 가상 지원자 2명(총 14개 Markdown 문서)으로 구성해 **인물 메타데이터 필터링**과 **인물 간 비교(에이전트)** 실험이 가능하도록 했습니다.

| 인물 ID | 이름 (가상) | 지망 직무 | 문서 수 | 출처 및 라이선스 |
|---|---|---|---:|---|
| `lee_doyoon` | 이도윤 | 공공기관 IT·네트워크 | 7개 | NVIDIA `Nemotron-Personas-Korea` 1행(CC BY 4.0) 기반 가공 ([SOURCE.md](data/docs/lee_doyoon/SOURCE.md)) |
| `han_seojin` | 한서진 | AI 서비스·LLM 앱 개발 | 7개 | 프로젝트용 신규 가상 작성 ([SOURCE.md](data/docs/han_seojin/SOURCE.md)) |

> 각 인물 폴더는 `resume.md`, `cover_letter.md`, `skills_timeline.md`, `projects/p1~p4.md` 7개 문서와 출처 안내용 `SOURCE.md`(인덱싱 제외)로 구성됩니다.

---

## 3. 디렉터리 구조
```text
OSangmin/
├── README.md
├── NOTES.md                        # 단계별 설계 결정·실패 분석·버린 기법 기록
├── .env.example                    # LLM/임베딩 환경변수 템플릿 (.env는 git 제외)
├── pyproject.toml
├── requirements.txt                # 최소 의존성 (오프라인/경량 실행용)
├── requirements-full.txt           # 전체 확장 의존성 (FastAPI/Streamlit/LangGraph/KURE-v1)
├── app/
│   ├── api.py                      # FastAPI 백엔드 (/health, /candidates, /search, /ask, /agent)
│   └── ui.py                       # Streamlit 웹 인터페이스
├── data/
│   ├── docs/
│   │   ├── lee_doyoon/             # 가상 지원자 A (7문서 + SOURCE.md)
│   │   └── han_seojin/             # 가상 지원자 B (7문서 + SOURCE.md)
│   └── eval/
│       └── questions.csv           # 30문항 골든셋 (fact/numeric/project/multi_hop/unanswerable)
├── src/ragkit/                     # 커스텀 패키지
│   ├── config.py                   # 경로·청킹·.env 로더
│   ├── documents.py                # Markdown 로더 및 메타데이터 태깅
│   ├── chunking.py                 # 헤더 인지 + 슬라이딩 윈도우 청킹
│   ├── embed.py                    # TfidfEmbedder(오프라인) + SentenceTransformerEmbedder
│   ├── indexing.py                 # 인덱스 자동 로드/빌드 헬퍼
│   ├── retrieve.py                 # numpy 코사인 유사도 벡터 검색 + candidate 필터링
│   ├── hybrid.py                   # 한국어 토크나이저, Okapi BM25, RRF(k=60) 하이브리드
│   ├── rerank.py                   # LexicalOverlapReranker + CrossEncoderReranker
│   ├── llm.py                      # Gemini API / OpenAI 호환(Ollama·vLLM) / mock 클라이언트
│   ├── guardrails.py               # 입력 안전성, 답 없음 거절, 근거 인용 강제·검증
│   ├── pipeline.py                 # RAGPipeline (LangGraph 호환 워크플로우)
│   ├── agent.py                    # PortfolioAgent (도구 3개 라우팅 + tool_trace)
│   └── eval.py                     # hit@k, MRR@5, 유형별·필터 전후 평가
├── scripts/
│   ├── build_index.py              # 문서 → 청크 → 인덱스 저장
│   ├── search.py                   # CLI 검색만 모드
│   ├── ask.py                      # CLI 질의응답 (mock / gemini / openai_compat)
│   ├── eval_retrieval.py           # v0 검색 평가
│   ├── eval_compare.py             # v0~v3 4가지 검색기 정확도·지연 비교
│   └── error_analysis.py           # v4 실패 문항·가드레일 거절률·에이전트 라우팅 분석
└── tests/
    ├── test_ragkit.py              # v0 문서·청킹·인덱스·골든셋 원문 일치 테스트 (5건)
    ├── test_v1_pipeline.py         # v1 LLM 설정·파이프라인·API 라우트 테스트 (4건)
    ├── test_v2_v3_hybrid.py        # v2·v3 BM25·RRF·리랭커 테스트 (4건)
    └── test_v4_guardrails_agent.py # v4 가드레일·에이전트·/agent API 테스트 (5건)
```

---

## 4. 사용 패키지 버전 및 설치·실행 방법

### 1) 검증 환경 및 주요 패키지 버전
| 패키지 | 검증 버전 (또는 요구 범위) | 용도 | 라이선스 |
|---|---|---|---|
| Python | `3.11.9` (`>=3.11`) | 런타임 | PSF |
| `numpy` | `2.2.6` (`>=1.24,<3`) | TF-IDF·코사인 유사도 벡터 검색 | BSD-3-Clause |
| `fastapi` | `0.124.0` (`>=0.115,<1`) | REST API 백엔드 (`app/api.py`) | MIT |
| `uvicorn` | `0.38.0` (`>=0.30,<1`) | ASGI 서버 | BSD-3-Clause |
| `google-genai` | `1.54.0` (`>=1.0,<2`) | Gemini API (`gemini-3.5-flash-lite`) 연동 | Apache-2.0 |
| `streamlit` | `>=1.38,<2` (선택) | 웹 채팅 UI (`app/ui.py`) | Apache-2.0 |
| `sentence-transformers` | `>=3,<6` (선택) | 밀집 임베딩(`KURE-v1`) · CrossEncoder 리랭커 | Apache-2.0 |
| `kiwipiepy` / `rank-bm25` | `>=0.18` / `>=0.2.2` (선택) | 한국어 형태소 분석 · BM25 (미설치 시 자체 폴백) | LGPL-3.0 / Apache-2.0 |
| `langchain` / `langgraph` | `>=0.3` / `>=0.2` (선택) | 워크플로우 그래프 실행 (미설치 시 자체 폴백) | MIT |

### 2) 설치 및 환경 설정
- 최소 실행(검색·평가·테스트): `pip install -r requirements.txt`
- 웹 UI·밀집 임베딩 포함 전체 실행: `pip install -r requirements-full.txt`
- `.env` 설정 (실제 Gemini API 사용 시):
```bash
cp .env.example .env
# .env 파일에 GEMINI_API_KEY 입력 (미입력 시 검색만 모드 / mock으로 안전 동작, .env는 .gitignore 제외)
```

### 2) 인덱스 생성 및 CLI 실행
```bash
# 1. 인덱스 생성 (오프라인 TF-IDF / 또는 --backend st --model nlpai-lab/KURE-v1)
python scripts/build_index.py --backend tfidf

# 2. 검색만 모드 (LLM 없이 근거 문단 확인)
python scripts/search.py "한서진이 RAG 프로젝트에서 사용한 평가 지표는?" --candidate han_seojin

# 3. RAG 질의응답 (Gemini API 또는 --provider mock)
python scripts/ask.py "한서진이 RAG 프로젝트에서 사용한 평가 지표는?" --candidate han_seojin --provider gemini
```

### 3) FastAPI 백엔드 & Streamlit 웹 UI 실행
```bash
# 터미널 1: FastAPI 서버 (Swagger 문서: http://127.0.0.1:8000/docs)
uvicorn app.api:app --reload --port 8000

# 터미널 2: Streamlit 웹 UI
streamlit run app/ui.py
```

### 4) 평가·오류 분석·단위 테스트
```bash
python scripts/eval_compare.py     # v0~v3 4종 검색기 정확도·지연 비교표
python scripts/error_analysis.py   # 실패 문항·가드레일 거절률·에이전트 라우팅 분석
python -m pytest -v                # 전체 18개 단위 테스트 실행
```

---

## 5. 데모 및 단계별 정량 평가 결과 (`data/eval/questions.csv`, 30문항)

### 실제 Gemini API Q&A · 가드레일 · 에이전트 실행 예시
![실제 Gemini Q&A 및 가드레일 실행 예시](docs/demo_qa_example.png)

### 단계별 검색기 정량 평가 비교 차트
![검색기 단계별 평가 비교](docs/eval_comparison.png)

- 평가셋: 답변 가능 25문항(`fact` 8, `numeric` 6, `project` 6, `multi_hop` 5) + 답변 불가 5문항(`unanswerable`)
- 판정 기준: `evidence_or_keywords` (원문 근거 구절 포함 또는 지정 문서 내 핵심 키워드 과반 포함)

| 단계 / 검색기 | 필터 | hit@1 | hit@3 | hit@5 | MRR@5 | 평균 지연 (ms) | 비고 |
|---|---|---:|---:|---:|---:|---:|---|
| v0-init (TF-IDF, 84청크) | 적용 | 0.1200 | 0.1600 | 0.6400 | 0.2500 | - | 헤더-only 청크가 상위 점수 가로챔 |
| v0_vector (TF-IDF, 78청크) | 미적용 | 0.4800 | 0.6800 | 0.8000 | 0.6013 | 0.42 | 헤더-only 청크 제거로 hit@1 +36%p |
| v0_vector (TF-IDF, 78청크) | 적용 | 0.5600 | 0.7200 | 0.8000 | 0.6447 | 0.30 | 인물 필터링으로 hit@1 +8%p |
| **v2_bm25 (Okapi BM25)** | **적용** | **0.6400** | 0.7200 | 0.8000 | **0.6893** | **0.13** | 한국어 조사 제거로 hit@1·MRR 최고 |
| **v2_hybrid_rrf (RRF k=60)** | **적용** | 0.6000 | **0.7600** | **0.8000** | 0.6813 | 0.45 | **hit@3 최고, 기본 검색기로 채택** |
| v3_hybrid_rerank (어휘 리랭커) | 적용 | 0.3600 | 0.6400 | 0.7600 | 0.5033 | 1.55 | **기각**: 단순 어휘 겹침이 RRF 순위 훼손 |

### v4 오류 분석 및 에이전트 관찰 (`scripts/error_analysis.py`)
- **단일 문서 질문 20문항(`fact`/`numeric`/`project`)**: `hit@5 = 1.000` (100% 회수).
- **실패 문항 5건(`q21~q25`)**: 전부 두 지원자를 동시에 비교하는 `multi_hop`(`both`) 문항.
- **에이전트 보완 (`PortfolioAgent`)**: `q21~q24` 4건에서 `compare_candidates` 도구가 자동 선택되어 두 지원자(`han_seojin`, `lee_doyoon`)의 근거를 3건씩 균형 회수.
- **가드레일 (`should_abstain`)**: 오거절률(FP) **0.0%** (25문항 전부 통과), 답 없음 거절률(TP) **20.0%** (5문항 중 1문항 사전 거절 — 나머지 4문항은 강화된 `GUARDED_SYSTEM_PROMPT`로 LLM 단계에서 2차 거절).

---

## 6. 라이선스 및 참고 자료
- **코드 라이선스**: [MIT License](LICENSE) (오픈소스 자유 이용·수정 가능)
- **데모 데이터 라이선스**: `lee_doyoon`은 NVIDIA `Nemotron-Personas-Korea`(CC BY 4.0) 가공, `han_seojin`은 프로젝트용 신규 가상 작성
- Anthropic, *Contextual Retrieval* (2024) — BM25 + 벡터 하이브리드 및 RRF 설계 참고
- Anthropic, *Building Effective Agents* (2024) — 단순 워크플로우 우선, 최소 도구 에이전트 설계 참고
- NVIDIA `Nemotron-Personas-Korea` (CC BY 4.0) — 가상 지원자 A(`lee_doyoon`) 가공 원천
- Allganize `RAG-Evaluation-Dataset-KO` / AutoRAG — 골든셋 스키마 및 검색·답변 분리 평가 참고
