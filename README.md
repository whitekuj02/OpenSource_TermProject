# OpenSource_TermProject

### KimUijin - 단풍도서관 RAG

- FAISS와 Qwen3 기반 한국어 도서관 안내문 질의응답
- 임베딩 거리와 수치 대조로 문서 정제, 키워드 합의도와 IDF로 최종 답변 선택
- 방문객·사서·관장의 열람 권한에 따른 검색 결과 비교

[프로젝트 상세 설명](./KimUijin/README.md)

### ParkByeongmin - Linux System Monitor

- Python과 psutil 기반 시스템 자원 모니터링 프로그램
- CPU, RAM, 디스크, 프로세스 모니터링
- 임계치 경고, CSV 로깅, Linux /proc 파싱

[프로젝트 상세 설명](./ParkByeongmin/README.md)

### OSangmin — 가상 지원자 포트폴리오·이력서 Q&A RAG 챗봇

- Markdown 기반 포트폴리오 문서를 대상으로 BM25+벡터 하이브리드 검색(RRF)
- 30문항 골든셋 정량 평가
- 가드레일(근거 인용·답 없음 거절)
- 3도구 에이전트
- Gemini API·FastAPI·Streamlit 연동을 단계적으로 구현·검증한 RAG 애플리케이션

[프로젝트 상세 설명](./OSangmin/README.md)

### ParkJuho - KnowledgeGPT

- PDF·DOCX·TXT 문서를 업로드해 질문할 수 있는 Streamlit 웹 앱
- 문서에서 텍스트를 추출하고 청크로 나눈 뒤 FAISS로 관련 내용 검색
- LLM이 검색한 내용을 바탕으로 답변을 생성하고 참고 출처를 함께 표시

[프로젝트 상세 설명](./ParkJuho/README.md)
