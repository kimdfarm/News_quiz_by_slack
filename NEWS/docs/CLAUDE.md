# CLAUDE.md — Core News MCP (`NEWS/`)

## 범위 및 목표
- 이 문서는 `NEWS/` 하위 파이프라인과 `NEWS/mcp/news_mcp_server.py` (`core-news-mcp`)를 사용하는 Claude Code 등 AI 에이전트 및 개발자를 위한 작업 규칙입니다.
- 실제 코드에 확인된 함수명, 파라미터, 저장소 동작, 라우팅 규칙만 기준으로 삼고 추측으로 스펙을 만들어 내지 마세요.

## 핵심 아키텍처 규칙
1. **독립 LLM 라우터 (`NEWS/core/llm_router.py`)**
   - `get_router_llm`, `invoke_llm_with_meta`, `invoke_llm_with_fallback`, `extract_json`, `get_last_used_model`을 제공합니다.
   - `prefer_local=None`을 전달하면 `PREFER_LOCAL_LLM` 환경변수 -> 전용 GPU/VRAM/모델 크기(`param_b * 1.3 + 1.5` GB 또는 기본 `8.0` GB) -> 상용(Groq) 쿨다운 상태 순으로 로컬/상용 우선순위를 결정합니다.
   - `llm_router.py`의 모델 필터링에서는 `qwen` 및 `deepseek` 계열이 제외됩니다.

2. **저장소 백엔드 및 상태 관리 (`storage_state.py`, `storage_mode_config.py`, `storage_backend.py`, `sqlite_store.py`)**
   - 지원 백엔드는 `postgres`와 `sqlite`입니다.
   - 활성 모드 조회 순서: `storage_mode_state.json` -> 환경변수 `STORAGE_BACKEND` -> 기본값(`postgres`)입니다.
   - `resolve_target_backend(target_backend)`는 명시적 값이 `None`, 빈 문자열, `|`, `null`, `none`, `auto`, `default`이면 저장된 활성 모드를 따릅니다.
   - `delete_news_by_filter`는 필터가 없고 `delete_all=False`이면 `rejected`를 반환하며, `delete_all=True`라도 다른 필터가 하나라도 있으면 해당 조건만 적용합니다.

3. **도구 라우팅 및 RSS 수집·크롤링 (`tool_rag_router.py`, `rss_sources.py`, `plan_sources_from_request.py`, `rss_base_crawler.py`, `server_reader.py`)**
   - `tool_rag_router.py`는 동의어 정규화(`SYNONYM_MAP`), 그룹 힌트(`storage` / `content` / `schedule`), 규칙 가중치, 선택적 임베딩 유사도로 `MCP_TOOL_REGISTRY` 후보를 선별합니다.
   - `rss_sources.py`는 기본 RSS 카탈로그(`DEFAULT_PRESS_RSS_MAP`)와 환경변수 `RSS_SOURCES_JSON`을 병합하고, `연합`/`경향` 같은 접두사 확장을 지원합니다.
   - `plan_sources_from_request`는 저장소 모드 변경 전용 요청(`is_mode_only_request`)이면 수집을 건너뛰고 `mode_updated=True`를 반환하며, 수집 요청이면 등록된 `source_name`과 `limit`(`null`이면 제한 없음) 계획을 구성합니다.
   - `rss_base_crawler.py`는 RSS 파싱(`feedparser` + XML 보조 파싱), 본문 추출(`trafilatura` + Arc Fusion JSON 폴백), 중복 URL 스킵, LLM 요약/관점/성향/키워드 분석, DB 저장 실패 시 `backup/failed_db_inserts.jsonl` 기록을 수행합니다.

4. **주기 RSS 수집 스케줄링 (`NEWS/core/schedule_planner.py`, `NEWS/crawler/schedule.py`)**
   - `schedule.py`는 Slack UI(`client`, `say`) 의존성이 없는 순수 코어 스케줄 엔진이며, `ensure_schedule_plan`, `plan_rss_schedule`, `start_core_rss_schedule`, `stop_core_rss_schedule`, `get_core_rss_schedule_status`를 제공합니다.
   - `ensure_schedule_plan`은 사전 `plan`이 없거나 불완전하더라도 `user_request`·`request_text`를 해석해 즉석에서 실행 가능한 `plan`을 생성합니다.
   - 백그라운드 루프는 `_CRAWL_LOCK`을 통해 단발/이전 회차 수집과 겹치지 않도록 보호하며, 최소 반복 주기는 `5.0`초 이상으로 정규화됩니다.
   - Slack 연동 계층(`slack/news_mcp/schedule_worker.py`)은 `schedule.py`의 콜백(`on_tick_event`, `on_finished`)을 구독해 진행 메시지를 업데이트하며, 코어 루프 로직을 중복 구현하지 않습니다.

5. **MCP 서버 호출 주의사항 (`news_mcp_server.py`)**
   - FastMCP 기반 `core-news-mcp` 서버이며 모든 도구가 순수 `dict`를 반환합니다.
   - `mcp.run()`(`stdio` 모드) 실행 시 표준출력(`stdout`) 오염을 피하기 위해 디버그·안내 출력은 `stderr`로만 내보내세요.
   - `import_sqlite_file_tool`은 `validate_sqlite_file_schema`로 SQLite 헤더 및 필수 테이블/컬럼을 검증한 뒤 `import_sqlite_file_data`로 병합합니다.

## MCP 도구 호출 가이드라인
- 조회(`query_stored_news_tool`, `query_issues_with_perspectives_tool`) 및 수집(`run_rss_by_request_tool`, `plan_rss_request_tool`) 시 사용자가 명시하지 않은 `limit`, `days`, `category`, `source`, `keyword`는 임의로 넣지 말고 `None`을 유지하세요.
- 전체 수집 의도에는 `limit=None`을 사용하고, 특정 개수 요청 시에만 양의 정수를 전달하세요.
- 스케줄 도구는 `tool_rag_router.py` 기준 이름(`plan_rss_schedule`, `start_rss_schedule`, `stop_rss_schedule`, `get_rss_schedule_status`)을 사용하며, `start_rss_schedule`은 단일 활성 스케줄만 허용하므로 이미 실행 중이면 `status: "already_active"`를 반환합니다.
- 데이터 삭제(`delete_news_records_tool`)나 동기화(`sync_sqlite_to_postgres_tool`, `sync_postgres_to_sqlite_tool`) 전에는 대상 백엔드(`sqlite` / `postgres`)와 필터 조건을 명확히 확인하세요.