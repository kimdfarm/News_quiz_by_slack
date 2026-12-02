[클라이언트 계층]
  ├─ Claude / 외부 MCP 클라이언트  ──▶ MCP 도구 직접 호출 (stdio / FastMCP)
  └─ Slack LLM Bot (slack_llm_bot_3.py) ─▶ quiz_handler.py (Slack UI·스레드·파일 어댑터)
                                                │
                                                ▼
[QUIZ CORE MCP 계층: QUIZ/mcp/quiz_mcp_server.py]
  ├─ 1) 입력 정규화 계층 (_load_external_inputs, _normalize_external_document)
  │     └─ texts / documents / json_payload / file_path -> 공통 문서 스키마 변환
  ├─ 2) 런타임 주입 & LLM 계층 (configure_quiz_mcp_runtime, _default_llm_call)
  │     └─ 외부 LLM 호출기/기사 조회기 주입 또는 OpenAI / Gemini / Ollama 폴백
  ├─ 3) RAG & 저장소 계층 (FAISSHybridRAGStore, sync_rag_index_standalone, QuizProjectDBMS)
  │     ├─ 네임스페이스별 FAISS 인덱스 분리 (_resolve_faiss_dir)
  │     └─ PROJECT/ JSON CRUD, 스키마 검증(_validate_record_for_import), 번들 내보내기
  └─ 4) 생성·재생성 엔진 계층 (generate_and_save_quiz_with_graph, regenerate_quiz_from_record)
        └─ LangGraph 파이프라인 실행 후 퀴즈 레코드 및 저장 경로 반환