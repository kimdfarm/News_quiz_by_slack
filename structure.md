```
News_quiz_by_slack/
├── database.py                          # 통합 DB 매니저(UnifiedDatabase: SQLite / PostgreSQL 스키마 초기화, 유사도·해시 기반 병합 적재, Neon 초기화)
│
├── slack/
│   ├── __init__.py
│   ├── llm_router.py                    # 경량 Tool RAG 및 로컬/클라우드 LLM 기반 1차 도구 라우팅·인자 추출 (수동 RSS 선택 감지 및 SLACK_NEWS_MCP_REGISTRY 병합)
│   ├── slack_llm_bot.py                 # Slack Bolt 앱 진입점 (@app.event, @app.action, @app.view 라우팅, !stop 처리, 삭제/추출 확인 UI·파일명 모달·피커 액션 분기)
│   ├── quiz_handler.py                  # (기존 구조 참고: 퀴즈 출제, 스레드/UI 채점, 반박 논증, PROJECT DB 세부 의도 라우팅 및 문항 JSON 추출/재로딩)
│   ├── storage_file_ops.py              # (기존 구조 참고: 레거시/상위 호환 Slack 파일 첨부 처리 및 저장소 백엔드 관리 핸들러)
│   ├── news_mcp/
│   │   ├── __init__.py
│   │   ├── progress_reporter.py         # Slack 단발 수집용 2-메시지(진행 중 chat.update + 완료 chat.postMessage) 리포터
│   │   ├── rss_data_select_picker_ui.py # Slack 저장 뉴스(SQLite/PostgreSQL) 최신순 조회·선택 UI (< 표시필드 > 전환, 검색/조건 모달, < 페이지 > 및 ( n/최대수 ), 피커 만료 처리)
│   │   ├── rss_picker_ui.py             # Slack 인터랙티브 RSS 수동 선택 및 커스텀 스케줄 UI (언론사/카테고리 전환, 개수 조절, 단발/주기 전환, 기간·주기 버튼 및 모달)
│   │   ├── schedule_worker.py           # 단발/주기적 뉴스 RSS 수집 스케줄링 워커 (기준시각·deadline 보정, 2-메시지 리포터, 안전 건수 추출, 동시성 락)
│   │   ├── slack_news_mcp_server.py     # Slack 런타임 컨텍스트(ContextVar) 관리, 삭제/추출 확인 UI 및 Core MCP 실행 브리지, 수집·스케줄·피커 MCP 진입점
│   │   ├── slack_news_mcp_tools.py      # Slack 전용 뉴스 MCP 도구 래퍼
│   │   ├── sqlite_delete_confirm_ui.py  # 뉴스 삭제 전 안전장치 확인 UI (요청 조건·삭제 건수 요약, [직접 고르기] 전체 DB 피커 연동, [삭제하기], [취소하기])
│   │   ├── sqlite_export_confirm_ui.py  # .sqlite 파일 추출 전 확인 UI (예/아니오, 파일명 커스텀 모달, 임시 SQLite 생성 및 미리보기 방지 업로드)
│   │   └── storage_file_ops.py          # Slack 첨부파일(.sqlite/.json) 다운로드·스키마 추출·로컬 SQLite 중복 필터 적재 유틸리티
│   └── quiz_mcp/
│       ├── delete_ui.py                 # 퀴즈 삭제 확인/선택 인터랙티브 UI 모듈
│       ├── Quiz_list.py                 # 생성된 퀴즈 목록 조회 및 선택 UI/로직 모듈
│       ├── quiz_news_fetcher.py         # 퀴즈 생성용 뉴스 기사 조회·수집 연계 모듈
│       ├── search_making_quiz.py        # 검색·주제 기반 퀴즈 생성 파이프라인 모듈
│       ├── slack_quiz_mcp_server.py     # Slack 퀴즈 MCP 서버 진입점 및 도구 핸들러
│       └── slack_quiz_ui_kit.py         # Slack 퀴즈 Block Kit / 모달 UI 컴포넌트 모음
│
├── QUIZ/
│   ├── does/                            # 문서/가이드/명세 등 보조 자료 디렉터리
│   ├── engine/                          # 퀴즈 생성 엔진 모듈 묶음
│   │   ├── engine_common.py             # 공통 상태(TypedDict), 상수, JSON/한국어/이력/유사도 헬퍼
│   │   ├── engine_essay.py              # 서술형 문항 정리, 루브릭 및 레코드 정규화
│   │   ├── engine_fill_blank.py         # 빈칸 채우기 문항 생성 및 정규화
│   │   ├── engine_multi_perspective.py  # 다관점 문항 생성 및 정규화
│   │   ├── engine_multiple_choice.py    # 객관식 선지 수/정답 수 처리, 슬롯 기반 선지 생성·검증·정규화
│   │   ├── engine_ox.py                 # OX 문항 생성 및 정규화
│   │   ├── engine_short_answer.py       # 단답형 문항 생성 및 정규화
│   │   └── quiz_engine_main.py          # LangGraph 생성 그래프 및 재생성 로직 통합 진입점
│   ├── mcp/
│   │   └── quiz_mcp_server.py           # FastMCP 기반 Core QUIZ MCP 서버 (생성·색인·조회·관리 도구 노출)
│   ├── rag/                             # 검색·의미 분류 모듈 묶음
│   │   ├── hybrid_rag_store.py          # FAISS / PostgreSQL 하이브리드 RAG 검색·색인 스토어
│   │   └── quiz_semantic_classifier.py  # 지문 전개 흐름 분류 및 스레드 의도·반박 분류기
│   ├── router/
│   │   └── quiz_tool_router.py          # 자연어 요청 -> QUIZ 도구/인자 라우팅
│   ├── sources/
│   │   ├── __init__.py
│   │   └── base.py                      # QuizSourceProvider 규약 + 문서 정규화 + 소스 레지스트리
│   ├── storage/                         # 저장·후처리·채점 모듈 묶음
│   │   ├── quiz_grader.py               # 객관식/서술형 채점 및 반박 논증 검증 코어
│   │   ├── quiz_json_dbms.py            # PROJECT/*.json 저장·조회·삭제·번들 내보내기 관리
│   │   └── quiz_postprocess.py          # 제목/파일명 정리, 출처 URL/발췌 보완, 서술형 출제 의도 보강
│   ├── types/                           # 문항 유형별 스펙(객관식, 서술형, 수능형 지문세트 등)
│   ├── llm_router.py                    # QUIZ 전용 LLM 라우터 및 JSON 파싱/폴백 호출
│   ├── quiz_workflow.py                 # 전체 퀴즈 생성·채점·후속 처리 워크플로 조율
│   └── structure.md                     # QUIZ 코어 구조 문서
│
├── NEWS/                                # 독립 코어 뉴스 모듈 (Slack 의존성 분리, 외부 MCP 클라이언트/서버 연동 지원 구조)
│   ├── core/
│   │   ├── llm_router.py                # 상용(Groq)/로컬(Ollama) 호출, 429 쿨다운·폴백, GPU/VRAM 기반 로컬 우선순위 판별
│   │   ├── schedule_planner.py          # 정규식 우선 + LLM 보조 스케줄 파싱, reference_now 기준 ISO-8601 변환, 과거 deadline 보정 및 수집 대상 요약
│   │   ├── storage_state.py             # 저장소 모드 정규화, 상태 읽기/쓰기, 자연어 전환 의도 분석
│   │   └── storage_backend.py           # SQLite/PostgreSQL 조회, 조건부·직접 선택(ID/URL) 삭제(delete_news_by_filter), 단방향 동기화, 스키마 검증·병합
│   ├── crawler/
│   │   ├── rss_sources.py               # RSS 소스 카탈로그, 접두사 확장, 수집 설정 빌드
│   │   ├── rss_base_crawler.py            # RSS 파싱, 본문 추출, LLM 요약/관점 분석, 다중 소스 수집
│   │   ├── plan_sources_from_request.py # 자연어 수집 요청 계획 수립 및 수집 실행 오케스트레이션
│   │   ├── sqlite_store.py              # SQLite 테이블 초기화, 기사/이슈 적재, 정리/유지보수
│   │   └── server_reader.py               # 이슈 및 기자별 관점(perspectives) 조회(SELECT)
│   ├── router/
│   │   └── tool_rag_router.py           # 도구 레지스트리 및 키워드/토큰/선택적 임베딩 기반 라우터 (코어 도구와 스케줄 도구 분리)
│   └── mcp/
│       └── news_mcp_server.py           # 순수 dict 반환 기반 Core 뉴스 MCP 진입점 (delete_news_records_tool 등 외부 MCP 연동 지원)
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
└── cookie/
    ├── faiss_quiz_rag/                  # 로컬 FAISS 벡터 인덱스 저장 디렉터리
    ├── uploaded_quizzes/                # Slack으로 업로드된 퀴즈 JSON 임시 보관 경로
    └── storage_mode_state.json          # 현재 활성화된 저장소 모드(sqlite / postgres) 상태 파일
