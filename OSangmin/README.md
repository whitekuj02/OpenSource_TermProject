# 가상 지원자 포트폴리오·이력서 Q&A RAG 챗봇 (`OSangmin`)

> 오픈소스 SW 텀프로젝트 — 데이터 교체형 포트폴리오 RAG 파이프라인 (v0 검색·평가 기준선)

## 1. 프로젝트 개요
지원자의 이력서·자기소개서·프로젝트 문서를 Markdown(`.md`) 형태로 입력받아, 근거 기반으로 질문에 답하고 검색·답변 품질을 정량 평가하는 RAG 파이프라인입니다.
공개 저장소에는 **100% 가상 지원자 데이터만** 사용하며, 추후 문서를 교체해 개인 포트폴리오 챗봇으로 재활용할 수 있도록 데이터와 파이프라인을 분리했습니다.

### 핵심 목표
- **신입 LLM 앱 개발 기본기**: 커스텀 패키지(`ragkit`), Markdown 청킹, 벡터 검색, FastAPI + Streamlit, LangChain/LangGraph 연동
- **품질 평가·개선 실험**: 30문항 골든셋(`hit@1/3/5`, `MRR@5`), 인물 메타데이터 필터링, 하이브리드 검색(BM25+벡터 RRF), 리랭커, 가드레일(근거 인용·답 없음 거절), 로컬 LLM vs Gemini API 비교

---

## 2. 가상 데모 데이터 구성 및 출처·라이선스
실제 개인정보는 포함하지 않으며, 서로 다른 직무 배경의 가상 지원자 2명(총 14개 Markdown 문서)으로 구성해 **인물 메타데이터 필터링 실험**이 가능하도록 했습니다.

| 인물 ID | 이름 (가상) | 지망 직무 | 문서 수 | 출처 및 라이선스 |
|---|---|---|---:|---|
| `lee_doyoon` | 이도윤 | 공공기관 IT·네트워크 | 7개 | NVIDIA `Nemotron-Personas-Korea` 1행(CC BY 4.0) 기반 가공 (`data/docs/lee_doyoon/SOURCE.md` 참조) |
| `han_seojin` | 한서진 | AI 서비스·LLM 앱 개발 | 7개 | 프로젝트용 신규 가상 작성 (`data/docs/han_seojin/SOURCE.md` 참조) |

> 각 인물 폴더는 `resume.md`, `cover_letter.md`, `skills_timeline.md`, `projects/p1~p4.md` 7개 문서와 출처 안내용 `SOURCE.md`(인덱싱 제외)로 구성됩니다.

---

## 3. 디렉터리 구조
```text
OSangmin/
├── README.md
├── NOTES.md                  # 단계별 설계 결정 및 실험 수치 기록
├── .env.example              # LLM/임베딩 설정 템플릿 (.env는 git 제외)
├── pyproject.toml
├── requirements.txt          # v0 최소 의존성 (오프라인/경량 실행용)
├── requirements-full.txt     # v1~v4 전체 확장 의존성
├── data/
│   ├── docs/
│   │   ├── lee_doyoon/       # 가상 지원자 A (7문서 + SOURCE.md)
│   │   └── han_seojin/       # 가상 지원자 B (7문서 + SOURCE.md)
│   └── eval/
│       └── questions.csv     # 30문항 골든셋 (fact/numeric/project/multi_hop/unanswerable)
├── src/ragkit/               # 커스텀 패키지
│   ├── config.py             # 경로·청킹·.env 설정
│   ├── documents.py          # Markdown 로더 및 메타데이터 태깅
│   ├── chunking.py           # 헤더 인지 + 슬라이딩 윈도우 청킹
│   ├── embed.py              # TfidfEmbedder(오프라인) + SentenceTransformerEmbedder(KURE-v1 등)
│   ├── retrieve.py           # numpy 코사인 유사도 검색 + candidate 필터링
│   └── eval.py               # hit@k, MRR@5, 유형별·필터 전후 평가
├── scripts/
│   ├── build_index.py        # 문서 → 청크 → 인덱스 저장
│   ├── search.py             # CLI 검색만 모드 (LLM 없이 근거 문단 확인)
│   └── eval_retrieval.py     # 골든셋 30문항 검색 평가 실행
└── tests/
    └── test_ragkit.py        # 문서·청킹·인덱스·골든셋 원문 일치 단위 테스트
```

---

## 4. 설치 및 실행 방법 (v0: 검색만 모드)

### 환경 요구사항
- Python 3.11+
- 최소 의존성: `numpy`, `pytest` (`requirements.txt`)
- 한국어 밀집 임베딩(`KURE-v1`) 및 v1+ 기능 사용 시: `requirements-full.txt`

```bash
pip install -r requirements.txt
```

### 1) 인덱스 생성
```bash
# 오프라인/경량 TF-IDF 베이스라인 (모델 다운로드 불필요)
python scripts/build_index.py --backend tfidf

# 한국어 임베딩 모델 사용 시 (sentence-transformers 설치 필요)
python scripts/build_index.py --backend st --model nlpai-lab/KURE-v1
```

### 2) 질문 검색 (검색만 모드)
```bash
python scripts/search.py "한서진이 RAG 프로젝트에서 사용한 평가 지표는?" --candidate han_seojin --top-k 5
```

### 3) 골든셋 30문항 검색 평가
```bash
python scripts/eval_retrieval.py
```

### 4) 단위 테스트
```bash
python -m pytest -v
```

---

## 5. 단계별 검색 평가 결과 (`data/eval/questions.csv`, 30문항)
- 평가 대상: 답변 가능 25문항(`fact` 8, `numeric` 6, `project` 6, `multi_hop` 5) + 답변 불가 5문항(`unanswerable`)
- 판정 기준: `evidence_or_keywords` (정규화된 원문 근거 구절 포함 또는 지정 문서 내 핵심 키워드 과반 포함)

| 단계 | 설정 | 청크 수 | 인물 필터 | hit@1 | hit@3 | hit@5 | MRR@5 | 답 없음 top1 평균 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| v0-init | TF-IDF (헤더-only 청크 포함) | 84 | 미적용 | 0.120 | 0.160 | 0.640 | 0.246 | 0.2887 |
| v0-init | TF-IDF (헤더-only 청크 포함) | 84 | 적용 | 0.120 | 0.160 | 0.640 | 0.250 | 0.2844 |
| **v0** | **TF-IDF (헤더-only 청크 제거)** | **78** | **미적용** | **0.480** | **0.680** | **0.800** | **0.601** | **0.1658** |
| **v0** | **TF-IDF (헤더-only 청크 제거)** | **78** | **적용** | **0.560** | **0.720** | **0.800** | **0.645** | **0.1385** |

### v0 유형별 요약 (`evidence_or_keywords`, 인물 필터 적용)
- `fact` (8문항): hit@1 **0.875**, hit@5 **1.000**, MRR **0.906**
- `numeric` (6문항): hit@1 **0.667**, hit@5 **1.000**, MRR **0.833**
- `project` (6문항): hit@1 **0.500**, hit@5 **1.000**, MRR **0.644**
- `multi_hop` (5문항): hit@1 **0.000**, hit@5 **0.000**, MRR **0.000** → *복합 질문 검색 한계 확인, v2(하이브리드+밀집 임베딩) 및 v4(에이전트/멀티쿼리)에서 개선 예정*

---

## 6. 향후 단계 계획
- **v1**: Gemini API 연동(LangChain/LangGraph, `.env` 설정 분리) + FastAPI 백엔드 + Streamlit UI
- **v2**: `KURE-v1` 밀집 임베딩 + `kiwipiepy`/`rank_bm25` 하이브리드 검색(RRF)
- **v3**: 리랭커(`bge-reranker-v2-m3-ko`) 적용 및 정확도·지연 트레이드오프 측정
- **v4**: 가드레일(근거 인용 강제·답 없음 거절) + 작은 에이전트 + 로컬 LLM(RTX 4070) vs Gemini API 비교 + Mac mini 배포

## v1: 질의응답 실행

`.env.example`을 참고해 `.env`에서 `LLM_PROVIDER`, `LLM_MODEL`, `GEMINI_API_KEY`, `LLM_BASE_URL`을 설정합니다. 환경 변수가 `.env`보다 우선합니다. 키가 없는 Gemini 또는 `mock`은 검색 근거를 그대로 반환합니다. OpenAI 호환 서버는 `LLM_PROVIDER=openai_compat`과 `/v1`까지 포함한 `LLM_BASE_URL`을 설정합니다. 로컬 서버는 키 없이도 사용할 수 있습니다. Gemini의 키 필수 동작은 `LLM_ALLOW_FALLBACK=false`로 설정합니다.

```bash
python scripts/ask.py "한서진의 RAG 경험은?" --candidate han_seojin --top-k 5 --provider mock
python scripts/ask.py "이도윤의 프로젝트는?" --search-only
uvicorn app.api:app --reload
streamlit run app/ui.py
```

FastAPI, Streamlit, LangGraph 및 Gemini SDK는 선택 의존성입니다 (`requirements-full.txt` 참고). SDK 없이도 Gemini REST 호출을 지원하며, LangGraph가 없으면 같은 단계를 순차 실행합니다. API와 UI를 실행하려면 각각 FastAPI/uvicorn과 Streamlit이 필요합니다. 인덱스가 없으면 처음 실행할 때 `data/docs`에서 TF-IDF 인덱스를 생성합니다. 검색 점수는 관련성의 보장이 아니므로 근거를 확인하세요.
