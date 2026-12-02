# CLAUDE.md — QUIZ Core & MCP Development Guide

이 문서는 Claude Code 및 AI 에이전트가 `QUIZ` 도메인 모듈을 이해하고 수정·확장할 때 따라야 하는 핵심 규칙과 구조를 정의합니다.

## 1. 아키텍처 핵심 원칙

- **도메인 독립성**: `QUIZ` 코어(`QUIZ/mcp/quiz_mcp_server.py`, `QUIZ/router/quiz_tool_router.py`, `QUIZ/quiz_engine.py`, `QUIZ/quiz_json_dbms.py`, `QUIZ/hybrid_rag_store.py`)는 `NEWS` DB나 Slack UI에 직접 의존하지 않는 독립 모듈로 유지합니다.
- **외부 입력 우선 + 선택적 폴백**:
  - `texts`, `documents`, `json_payload`, `file_path`가 전달되면 외부 입력을 정규화하여 즉시 퀴즈 생성 또는 RAG 색인에 사용합니다.
  - 외부 입력이 없고 키워드/주제만 전달될 때만 `configure_quiz_mcp_runtime(articles_fetch_fn=...)`로 주입된 조회기 또는 기본 FAISS RAG 인덱스를 폴백으로 사용합니다.
- **QUIZ 전용 LLM 라우터 재사용**: 모든 LLM 호출은 `QUIZ/llmrouter`의 `invoke_llm_with_fallback`을 통해 수행합니다. 자체 LLM 클라이언트나 하드코딩된 API 호출을 새로 만들지 않습니다.

## 2. 디렉터리 구조 및 역할

```text
QUIZ/
├── CLAUDE.md                    # Claude Code 작업 지침 (현재 파일)
├── QUIZ_MCP_GUIDE.md            # 개발자용 MCP 도구/라우터 상세 명세
├── llm_router.py                # QUIZ 전용 LLM 라우터 (invoke_llm_with_fallback 등)
├── mcp/
│   └── quiz_mcp_server.py       # FastMCP 기반 Core QUIZ MCP 서버
├── router/
│   └── quiz_tool_router.py      # 자연어 요청 -> QUIZ 도구/인자 라우터
├── quiz_engine.py               # 퀴즈 생성·재생성 그래프 및 Slack 블록/채점 포맷터
├── quiz_json_dbms.py            # PROJECT/ JSON 저장소 CRUD 및 번들 내보내기
├── hybrid_rag_store.py          # FAISS / PostgreSQL 하이브리드 RAG 검색·색인
├── quiz_semantic_classifier.py  # 스레드 답안/반박 의도 분류기
├── types/                       # 문항 유형별 스펙(객관식, 서술형, 수능형 지문세트 등)
├── PROJECT/                     # 주제별 퀴즈 JSON 저장소
└── cookie/                      # FAISS 하이브리드 RAG 인덱스 디렉터리