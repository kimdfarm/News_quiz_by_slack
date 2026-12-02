```text
News_quiz_by_slack/
├── slack/
│   ├── slack_llm_bot.py                 # Slack Bolt 앱 진입점 (@app.event, @app.action, @app.view 라우팅, !stop 처리, 백그라운드 스레드 실행, query_stored_news 피커 연동 및 UI 폴백)
│   ├── llm_router.py                    # 경량 Tool RAG 및 로컬/클라우드 LLM 기반 1차 도구 라우팅·인자 추출 (수동 RSS 선택 감지 및 SLACK_NEWS_MCP_REGISTRY 병합)
│   ├── quiz_handler.py                  # 퀴즈 출제, 스레드/UI 채점, 반박 논증, PROJECT DB 세부 의도 라우팅 및 문항 JSON 추출/재로딩
│   ├── storage_file_ops.py              # Slack 파일 첨부(.json/.sqlite) 검증·병합 및 저장소 백엔드 관리 핸들러
│   └── news_mcp/
│       ├── __init__.py
│       ├── schedule_worker.py           # 단발/주기적 뉴스 RSS 수집 스케줄링 워커 (기준시각·deadline 보정, 2-메시지 리포터, 안전 건수 추출, 동시성 락)
│       ├── progress_reporter.py         # Slack 단발 수집용 2-메시지(진행 중 chat.update + 완료 chat.postMessage) 리포터
│       ├── rss_picker_ui.py             # Slack 인터랙티브 RSS 수동 선택 및 커스텀 스케줄 UI (언론사/카테고리 전환, 개수 조절, 단발/주기 전환, 기간·주기 버튼 및 모달)
│       ├── rss_data_select_picker_ui.py # Slack 저장 뉴스(SQLite/PostgreSQL) 최신순 조회·선택 UI (< 표시필드 > 전환, 검색/조건 모달, < 페이지 > 및 ( n/최대수 ), 조회 한계 안내)
│       ├── slack_news_mcp_server.py     # Slack 런타임 컨텍스트(ContextVar) 관리, 수집·스케줄·저장뉴스 피커 MCP 진입점 및 재작성용 조회 도구
│       └── slack_news_mcp_tools.py      # Slack 전용 뉴스 MCP 도구 래퍼
│
├── QUIZ/
│   ├── quiz_workflow.py                 # LangGraph StateGraph 기반 퀴즈 생성 워크플로우(키워드/RAG 탐색 → 문항 생성 → 품질 검증·재시도) 및 DBMS 저장
│   ├── quiz_engine.py                   # LangGraph 기반 퀴즈 생성 그래프(RAG 탐색 → 설계 → 지문 → 문항 → 선지 → 검증) 및 재출제
│   ├── quiz_json_dbms.py                # PROJECT/<주제>.json 및 _index.json을 관리하는 원자적 JSON DBMS
│   ├── hybrid_rag_store.py              # PostgreSQL(pgvector) 및 로컬 FAISS + 키워드 하이브리드 RAG 저장소
│   ├── quiz_semantic_classifier.py      # 임베딩 기반 기사 전개 흐름 분류 및 사용자 반박 의도 판별
│   └── types/                           # 문제 유형별 플러그인 명세 (csat_passage_set, multi_perspective 등)
│
├── NEWS/                                # 독립 코어 뉴스 모듈 (Slack 의존성 분리, 외부 MCP 클라이언트/서버 연동 지원 구조)
│   ├── core/
│   │   ├── schedule_planner.py          # 정규식 우선 + LLM 보조 스케줄 파싱, reference_now 기준 ISO-8601 변환, 과거 deadline 보정 및 수집 대상 요약
│   │   ├── storage_state.py             # 저장소 모드 정규화, 상태 읽기/쓰기, 자연어 전환 의도 분석
│   │   └── storage_backend.py           # SQLite/PostgreSQL 조회, 조건부 삭제, 단방향 동기화, 스키마 검증·병합
│   ├── crawler/
│   │   ├── rss_sources.py               # RSS 소스 카탈로그, 접두사 확장, 수집 설정 빌드
│   │   ├── rss_base_crawler.py            # RSS 파싱, 본문 추출, LLM 요약/관점 분석, 다중 소스 수집
│   │   ├── plan_sources_from_request.py # 자연어 수집 요청 계획 수립 및 수집 실행 오케스트레이션
│   │   ├── sqlite_store.py              # SQLite 테이블 초기화, 기사/이슈 적재, 정리/유지보수
│   │   └── server_reader.py               # 이슈 및 기자별 관점(perspectives) 조회(SELECT)
│   ├── router/
│   │   └── tool_rag_router.py           # 도구 레지스트리 및 키워드/토큰/선택적 임베딩 기반 라우터 (코어 도구와 스케줄 도구 분리)
│   └── mcp/
│       └── news_mcp_server.py           # 순수 dict 반환 기반 Core 뉴스 MCP 진입점 (외부 MCP 연동 가능)
│
├── mcp/                                 # (기존 레거시/병행 MCP 모듈)
│   ├── news_mcp_server.py               # 뉴스 수집·조회, 저장소 통계/동기화/삭제, PROJECT JSON 조작 MCP 도구 서버
│   ├── tool_rag_router.py               # MCP 도구 카탈로그(MCP_TOOL_REGISTRY), 동의어·형태소 정규화, 의도 보정 규칙 및 Top-K Tool RAG 검색기
│   ├── project_quiz_mcp.py              # PROJECT/<주제>.json 조회·삭제·필드/레코드 추출 및 _index.json 동기화 핸들러
│   └── storage_backend.py               # 활성 저장소 상태 관리, SQLite/PostgreSQL 뉴스 조회·조건부 삭제 및 단방향 동기화/SQLite 스키마 검증·병합
│
├── SQLITE/
│   └── news_store.sqlite                # 기본 로컬 SQLite 뉴스 저장소 경로 (NEWS_SQLITE_PATH로 오버라이드 가능)
│
├── PROJECT/                             # 주제별 퀴즈 원본 및 역인덱스 저장소
│   ├── _index.json                      # Slack thread_ts 및 quiz_id 역인덱스
│   ├── AI.json                          # 주제별 퀴즈 레코드 저장 파일
│   └── ...
│
├── cookie/
│   ├── faiss_quiz_rag/                  # 로컬 FAISS 벡터 인덱스 저장 디렉터리
│   └── uploaded_quizzes/                # Slack으로 업로드된 퀴즈 JSON 임시 보관 경로
│
└── storage_mode_state.json              # 현재 활성화된 저장소 모드(sqlite / postgres) 상태 파일
```