```
News_quiz_by_slack/
├── database.py                         # 통합 DB 매니저 (SQLite/PostgreSQL 병합·초기화)
│
├── slack/
│   ├── __init__.py
│   ├── llm_router.py                   # Tool RAG 및 LLM 기반 1차 도구 라우팅·인자 추출
│   ├── slack_llm_bot.py                # Slack Bolt 앱 진입점 및 이벤트·액션·모달 분기
│   ├── quiz_handler.py                 # 퀴즈 출제·채점·반박 및 PROJECT DB 의도 라우팅
│   ├── storage_file_ops.py             # Slack 첨부파일 처리 및 저장소 백엔드 핸들러
│   ├── news_mcp/
│   │   ├── __init__.py
│   │   ├── progress_reporter.py        # 단발 수집 2-메시지(진행/완료) 리포터
│   │   ├── rss_data_select_picker_ui.py# 저장 뉴스 조회·검색·페이지네이션 선택 UI
│   │   ├── rss_picker_ui.py            # 인터랙티브 RSS 수동 선택 및 스케줄 UI
│   │   ├── schedule_worker.py          # 단발/주기적 RSS 수집 스케줄링 워커
│   │   ├── slack_news_mcp_server.py    # Slack 뉴스 MCP 서버 및 Core MCP 실행 브리지
│   │   ├── slack_news_mcp_tools.py     # Slack 전용 뉴스 MCP 도구 래퍼
│   │   ├── sqlite_delete_confirm_ui.py # 뉴스 삭제 전 조건 요약 및 선택 확인 UI
│   │   ├── sqlite_export_confirm_ui.py # .sqlite 내보내기 확인 UI 및 파일명 모달
│   │   └── storage_file_ops.py         # 첨부파일(.sqlite/.json) 검증 및 중복 필터 적재
│   └── quiz_mcp/
│       ├── __init__.py
│       ├── index_submissions.py        # 스레드/채널 인덱스 관리, 제출 이력·채점 해설 및 title 기반 트레이싱 연동
│       ├── langsmith_feedback.py       # title 기반 LangSmith 프로젝트명 생성·트레이싱·피드백·데이터셋 기록
│       ├── quiz_news_fetcher.py        # 퀴즈 생성용 뉴스 기사 조회·수집 연계
│       ├── quiz_tools.py               # 퀴즈 생성·RAG·조회·삭제·번들 도구 및 포맷터
│       ├── registry.py                 # MCP 도구 레지스트리 매핑 및 디스패처
│       ├── runtime.py                  # LLM 호출기, DBMS 해석, 임베딩 유사도 매칭
│       ├── slack_handlers.py           # Slack Bolt 퀴즈 액션 및 주관식 모달 핸들러
│       ├── slack_quiz_mcp_server.py    # Slack 퀴즈 MCP 서버 경량 진입점
│       ├── thread_quiz_tools.py        # 스레드 도구 실행, 결과 조회 키워드 fallback 및 피드백/비평 title 연계
│       └── uikit/
│           ├── delete_ui.py            # 퀴즈 삭제 확인/선택 인터랙티브 UI
│           ├── Quiz_list.py            # 저장된 퀴즈 목록 조회·선택 UI
│           ├── search_making_quiz.py   # 선택 데이터 기반 커스텀 퀴즈 생성 파이프라인
│           └── slack_quiz_ui_kit.py    # Slack 퀴즈 Block Kit / 모달 컴포넌트
│
├── QUIZ/
│   ├── does/                           # 문서·가이드·명세 보조 디렉터리
│   ├── engine/
│   │   ├── engine_common.py            # 공통 상태(TypedDict)·상수·유사도 헬퍼
│   │   ├── engine_essay.py             # 서술형 문항·루브릭 정규화
│   │   ├── engine_fill_blank.py        # 빈칸 채우기 문항 생성·정규화
│   │   ├── engine_multi_perspective.py # 다관점 문항 생성·정규화
│   │   ├── engine_multiple_choice.py   # 객관식 선지·정답 수 처리 및 검증
│   │   ├── engine_ox.py                # OX 문항 생성·정규화
│   │   ├── engine_short_answer.py      # 단답형 문항 생성·정규화
│   │   └── quiz_engine_main.py         # LangGraph 생성/재생성 및 title 기반 LangSmith project_name·run_name 동기화
│   ├── mcp/
│   │   └── quiz_mcp_server.py          # FastMCP 기반 Core QUIZ MCP 서버
│   ├── rag/
│   │   ├── hybrid_rag_store.py         # FAISS/PostgreSQL 하이브리드 RAG 스토어
│   │   └── quiz_semantic_classifier.py # 지문 흐름 분류 및 스레드 의도·반박 분류기
│   ├── router/
│   │   ├── quiz_tool_router.py         # 자연어 요청 -> QUIZ 도구/인자 라우팅
│   │   └── thread_quiz_router.py       # 스레드 채점 결과 조회·오타(체점 결과 등) 포함 라우팅
│   ├── sources/
│   │   ├── __init__.py
│   │   └── base.py                     # QuizSourceProvider 규약 및 소스 레지스트리
│   ├── storage/
│   │   ├── quiz_grader.py              # 객관식/서술형 채점 및 반박 논증 검증
│   │   ├── quiz_json_dbms.py           # PROJECT/*.json 저장·조회·삭제·번들 관리
│   │   └── quiz_postprocess.py         # 제목·출처 URL·발췌·출제 의도 후처리
│   ├── types/                          # 문항 유형별 스펙 정의
│   ├── llm_router.py                   # QUIZ 전용 LLM 라우터 및 JSON 파싱/폴백
│   ├── quiz_workflow.py                # 전체 퀴즈 생성·채점·후속 처리 워크플로
│   └── structure.md                    # QUIZ 코어 구조 문서
│
├── NEWS/
│   ├── core/
│   │   ├── llm_router.py               # Groq/Ollama 호출, 429 쿨다운 및 우선순위 판별
│   │   ├── schedule_planner.py         # 정규식·LLM 스케줄 파싱 및 deadline 보정
│   │   ├── storage_state.py            # 저장소 모드 상태 관리 및 전환 의도 분석
│   │   └── storage_backend.py          # SQLite/PostgreSQL 조회·삭제·동기화·병합
│   ├── crawler/
│   │   ├── rss_sources.py              # RSS 소스 카탈로그 및 수집 설정 빌드
│   │   ├── rss_base_crawler.py         # RSS 파싱·본문 추출·LLM 요약·관점 분석
│   │   ├── plan_sources_from_request.py# 자연어 수집 계획 수립 및 실행 오케스트레이션
│   │   ├── sqlite_store.py             # SQLite 테이블 초기화 및 기사/이슈 적재
│   │   └── server_reader.py            # 이슈 및 기자별 관점 조회
│   ├── router/
│   │   └── tool_rag_router.py          # 코어/스케줄 도구 분리 및 Tool RAG 라우터
│   └── mcp/
│       └── news_mcp_server.py          # Core 뉴스 MCP 서버 진입점
│
├── mcp/                                # 레거시/병행 MCP 모듈
│   ├── news_mcp_server.py              # 뉴스·저장소·PROJECT JSON 조작 MCP 서버
│   ├── tool_rag_router.py              # MCP 도구 카탈로그 및 Top-K Tool RAG 검색기
│   ├── project_quiz_mcp.py             # PROJECT/<주제>.json 조작 및 인덱스 동기화
│   └── storage_backend.py            # 활성 저장소 상태 관리 및 DB 동기화/병합
│
├── SQLITE/
│   └── news_store.sqlite               # 기본 로컬 SQLite 뉴스 저장소
│
├── PROJECT/                            # 주제별 퀴즈 원본 및 역인덱스 저장소
│   ├── _index.json                     # Slack thread_ts 및 quiz_id 역인덱스
│   ├── submissions/                    # 퀴즈별 제출 답안 및 채점 이력 JSON
│   ├── AI.json                         # 주제별 퀴즈 레코드 파일
│   └── ...
│
└── cookie/
    ├── faiss_quiz_rag/                 # 로컬 FAISS 벡터 인덱스 디렉터리
    ├── uploaded_quizzes/               # 업로드된 퀴즈 JSON 임시 보관 경로
    └── storage_mode_state.json         # 활성 저장소 모드(sqlite/postgres) 상태 파일