## 2. 디렉터리 및 모듈 구조

```text
News_quiz_by_slack/
├── slack/
│   ├── slack_llm_bot.py           # Slack Bolt 앱 진입점 (@app.event, @app.action, @app.view 라우팅 및 !stop 처리)
│   ├── llm_router.py              # 경량 Tool RAG 및 로컬/클라우드 LLM 기반 1차 도구 라우팅·인자 추출
│   ├── quiz_handler.py            # 퀴즈 출제, 스레드/UI 채점, 반박 논증, PROJECT DB 세부 의도 라우팅 및 문항 JSON 추출/재로딩
│   ├── storage_file_ops.py        # Slack 파일 첨부(.json/.sqlite) 검증·병합 및 저장소 백엔드 관리 핸들러
│   └── schedule_worker.py         # 단발/주기적 뉴스 RSS 수집 스케줄링 워커 (Drift 보정 및 동시성 락 제어)
│
├── QUIZ/
│   ├── quiz_workflow.py           # LangGraph StateGraph 기반 퀴즈 생성 워크플로우(키워드/RAG 탐색 → 문항 생성 → 품질 검증·재시도) 및 DBMS 저장
│   ├── quiz_engine.py             # LangGraph 기반 퀴즈 생성 그래프(RAG 탐색 → 설계 → 지문 → 문항 → 선지 → 검증) 및 재출제
│   ├── quiz_json_dbms.py          # PROJECT/<주제>.json 및 _index.json을 관리하는 원자적 JSON DBMS
│   ├── hybrid_rag_store.py        # PostgreSQL(pgvector) 및 로컬 FAISS + 키워드 하이브리드 RAG 저장소
│   ├── quiz_semantic_classifier.py # 임베딩 기반 기사 전개 흐름 분류 및 사용자 반박 의도 판별
│   └── types/                     # 문제 유형별 플러그인 명세 (csat_passage_set, multi_perspective 등)
│
├── mcp/
│   ├── news_mcp_server.py         # 뉴스 수집·조회, 저장소 통계/동기화/삭제, PROJECT JSON 조작 MCP 도구 서버
│   ├── tool_rag_router.py         # MCP 도구 카탈로그(`MCP_TOOL_REGISTRY`), 동의어·형태소 정규화, 의도 보정 규칙 및 Top-K Tool RAG 검색기
│   ├── project_quiz_mcp.py        # `PROJECT/<주제>.json` 조회·삭제·필드/레코드 추출 및 `_index.json` 동기화 핸들러
│   └── storage_backend.py         # 활성 저장소 상태 관리, SQLite/PostgreSQL 뉴스 조회·조건부 삭제 및 단방향 동기화/SQLite 스키마 검증·병합
│
├── crawler/
│   ├── rss_base_crawler.py        # RSS 파싱, 본문 스크래핑, LLM 기사 분석, SQLite/PostgreSQL 저장 및 실패 백업
│   ├── sqlite_store.py            # SQLite(WAL 모드) 스키마 초기화, 2단계 중복 판별·이슈/관점 적재, 정리·VACUUM 관리
│   ├── server_reader.py           # SQLite / PostgreSQL 기반 이슈 및 기자별 관점(`perspectives`) 조회 모듈
│   └── news/
│       ├── plan_sources_from_request.py # 자연어 요청 기반 RSS 소스·분야·건수 LLM 플래닝, 실행(`execute_rss_request`) 및 도움말 가이드
│       ├── rss_sources.py         # 언론사·섹션별 기본 RSS 피드 카탈로그(`DEFAULT_PRESS_RSS_MAP`), 환경변수 병합 및 수집 설정 빌더
│       └── storage_mode_config.py # 저장소 모드(`postgres` / `sqlite`) 영속화(`storage_mode_state.json`) 및 자연어 모드 전환 의도 분류기
│
├── SQLITE/
│   └── news_store.sqlite          # 기본 로컬 SQLite 뉴스 저장소 경로 (NEWS_SQLITE_PATH로 오버라이드 가능)
│
├── PROJECT/                       # 주제별 퀴즈 원본 및 역인덱스 저장소
│   ├── _index.json                # Slack thread_ts 및 quiz_id 역인덱스
│   ├── AI.json                    # 주제별 퀴즈 레코드 저장 파일
│   └── ...
│
├── cookie/
│   ├── faiss_quiz_rag/            # 로컬 FAISS 벡터 인덱스 저장 디렉터리
│   └── uploaded_quizzes/          # Slack으로 업로드된 퀴즈 JSON 임시 보관 경로
│
└── storage_mode_state.json        # 현재 활성화된 저장소 모드(sqlite / postgres) 상태 파일