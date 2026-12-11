# PARK JUHO

# KnowledgeGPT (PDF/문서 기반 RAG 질의응답 앱)

`OpenSource_TermProject`의 개인 파트(`parkjuho`) 프로젝트입니다.  
사용자가 PDF, DOCX, TXT 문서를 업로드하면 텍스트를 파싱·청킹하고, 벡터 임베딩과 LLM을 결합해 출처와 함께 답변을 생성하는 RAG(Retrieval-Augmented Generation) 웹 애플리케이션입니다.

## 주요 기능
- **다중 문서 파싱:** PDF, DOCX, TXT 파일 업로드 및 텍스트 추출 (`core/parsing.py`)
- **청킹 및 벡터 검색:** 문서를 청크 단위로 분할하고 FAISS 기반 임베딩 검색 수행 (`core/chunking.py`, `core/embedding.py`)
- **출처 기반 QA:** LLM을 활용해 문서 내용에 근거한 답변 및 참고 출처 제공 (`core/qa.py`)
- **웹 인터페이스:** Streamlit 기반의 사이드바 API 키 설정, 질문 입력 및 결과 출력 UI (`main.py`, `components/`)

## 기술 스택
- **Language:** Python 3.10+
- **UI:** Streamlit
- **LLM / RAG:** LangChain, OpenAI API, FAISS
- **Dependency Management:** Poetry (`pyproject.toml`, `poetry.lock`)

## 폴더 구조
```text
parkjuho/
├── knowledge_gpt/
│   ├── components/      # 사이드바, FAQ 등 UI 컴포넌트
│   ├── core/            # 파싱, 청킹, 임베딩, QA, 캐싱 코어 모듈
│   ├── main.py          # Streamlit 실행 진입점
│   ├── prompts.py       # QA 프롬프트 템플릿
│   └── ui.py            # UI 유틸리티
├── tests/               # 단위 테스트
├── pyproject.toml       # 프로젝트 설정 및 의존성
├── LICENSE              # MIT 라이선스
└── README.md

