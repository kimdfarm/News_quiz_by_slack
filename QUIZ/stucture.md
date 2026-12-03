```
QUIZ/
├── does/                        # 문서/가이드/명세 등 보조 자료 디렉터리
├── engine/                      # 퀴즈 생성 엔진 모듈 묶음
│   ├── engine_common.py         # 공통 상태(TypedDict), 상수, JSON/한국어/이력/유사도 헬퍼
│   ├── engine_essay.py          # 서술형 문항 정리, 루브릭 및 레코드 정규화
│   ├── engine_multiple_choice.py# 객관식 선지 수/정답 수 처리, 슬롯 기반 선지 생성·검증·정규화
│   └── quiz_engine_main.py      # LangGraph 생성 그래프 및 재생성 로직 통합 진입점
├── mcp/
│   └── quiz_mcp_server.py       # FastMCP 기반 Core QUIZ MCP 서버 (생성·색인·조회·관리 도구 노출)
├── rag/                         # 검색·의미 분류 모듈 묶음
│   ├── hybrid_rag_store.py      # FAISS / PostgreSQL 하이브리드 RAG 검색·색인 스토어
│   └── quiz_semantic_classifier.py# 지문 전개 흐름 분류 및 스레드 의도·반박 분류기
├── router/
│   └── quiz_tool_router.py      # 자연어 요청 -> QUIZ 도구/인자 라우팅
├── sources/
│   ├── __init__.py
│   └── base.py                  # QuizSourceProvider 규약 + 문서 정규화 + 소스 레지스트리
├── storage/                     # 저장·후처리·채점 모듈 묶음
│   ├── quiz_grader.py           # 객관식/서술형 채점 및 반박 논증 검증 코어
│   ├── quiz_json_dbms.py        # PROJECT/*.json 저장·조회·삭제·번들 내보내기 관리
│   └── quiz_postprocess.py      # 제목/파일명 정리, 출처 URL/발췌 보완, 서술형 출제 의도 보강
├── types/                       # 문항 유형별 스펙(객관식, 서술형, 수능형 지문세트 등)
├── llm_router.py                # QUIZ 전용 LLM 라우터 및 JSON 파싱/폴백 호출
├── quiz_workflow.py             # 전체 퀴즈 생성·채점·후속 처리 워크플로 조율
└── structure.md                 # QUIZ 코어 구조 문서
```