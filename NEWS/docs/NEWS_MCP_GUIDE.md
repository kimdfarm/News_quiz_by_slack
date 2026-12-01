# Core News MCP 가이드

외부 개발자 및 AI 에이전트가 `NEWS/mcp/news_mcp_server.py` (`core-news-mcp`)를 연동하고, 저장소·RSS 수집·주기 스케줄링·도구 라우팅·LLM 라우팅을 구성하기 위한 상세 가이드입니다.

---

## 1. 모듈 구성 및 책임

| 파일 | 역할 |
| --- | --- |
| `NEWS/mcp/news_mcp_server.py` | `FastMCP("core-news-mcp")` 서버 진입점. 순수 `dict` 형태로 상태·수집·조회·동기화·삭제·병합·스케줄 결과를 반환 |
| `NEWS/core/llm_router.py` | 상용(Groq) 및 로컬(Ollama) 호출, 레이트리밋(`429`) 쿨다운·폴백, GPU/VRAM 기반 로컬 우선순위 판별, `RouterChatRunnable`, `extract_json` |
| `NEWS/core/storage_state.py` | `postgres` / `sqlite` 모드 정규화, `storage_mode_state.json` 상태 읽기/쓰기, 자연어 저장소 변경 의도 판별 |
| `NEWS/storage_mode_config.py` | 저장소 모드 영속화(`storage_mode_state.json`) 및 자연어 저장소 변경 의도 분석 헬퍼 |
| `NEWS/core/storage_backend.py` | SQLite/PostgreSQL 기사 조회(`fetch_recent_news`), 조건부 삭제(`delete_news_by_filter`), 단방향 동기화(`sync_*`), SQLite 스키마 검증 및 병합 |
| `NEWS/core/schedule_planner.py` | 정규식 + LLM 기반 시작/종료 시각, 반복 주기(`interval_sec`), 정제된 `request_text` 및 RSS 설정 요약 생성 |
| `NEWS/crawler/schedule.py` | Slack 의존성이 없는 순수 코어 주기 스케줄 엔진. 즉석 `plan` 생성(`ensure_schedule_plan`), 백그라운드 반복 실행·중단·상태 관리 및 진행 이벤트 콜백 제공 |
| `NEWS/router/tool_rag_router.py` | `MCP_TOOL_REGISTRY` 정의 및 동의어·그룹 힌트(`storage`/`content`/`schedule`)·규칙·선택적 임베딩 기반 도구 후보 검색(`retrieve_top_tools`) |
| `NEWS/crawler/rss_sources.py` | 기본 RSS 카탈로그(`DEFAULT_PRESS_RSS_MAP`), `RSS_SOURCES_JSON` 병합, 접두사 확장 및 수집 설정 빌드 |
| `NEWS/crawler/plan_sources_from_request.py` | 자연어 요청 분석, 저장소 전환 처리, 수집 계획 수립(`plan_sources_from_request`) 및 실행(`execute_rss_request`) |
| `NEWS/crawler/rss_base_crawler.py` | RSS XML 파싱, 본문 추출(`trafilatura` 및 Arc Fusion 폴백), 중복 체크, LLM 분석, 저장 및 실패 백업(`backup/failed_db_inserts.jsonl`) |
| `NEWS/crawler/sqlite_store.py` | SQLite DB 초기화(`init_sqlite_db`), 유사도/해시 기반 중복·이슈 연계 적재(`save_news_article_sqlite`), 정리 및 WAL 체크포인트 |
| `NEWS/crawler/server_reader.py` | SQLite/PostgreSQL에서 이슈(`news_issues`)와 기자별 관점(`news_perspectives`) 조회(`load_issues_with_perspectives`) |

---

## 2. 환경변수 설정

`.env` 또는 MCP 서버 실행 환경에 필요한 주요 환경변수입니다.

```env
# 1) 저장소 설정
STORAGE_BACKEND=postgres                  # 기본 백엔드 (postgres | sqlite)
NEWS_SQLITE_PATH=SQLITE/news_store.sqlite # SQLite 파일 경로 (미지정 시 <PROJECT_ROOT>/SQLITE/news_store.sqlite)
DATABASE_URL=postgresql://...             # PostgreSQL 연결 문자열

# 2) 상용 LLM (Groq)
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_MODELS=openai/gpt-oss-120b,llama-3.3-70b-versatile,openai/gpt-oss-20b
GROQ_COOLDOWN_SEC=60                      # 5~600초 범위 (기본 60초)
GROQ_STEP_DELAY_SEC=1.0                   # 0~15초 범위 (기본 1.0초)
GROQ_MAX_TOKENS=700

# 3) 로컬 LLM (Ollama)
USE_OLLAMA=true
OLLAMA_MODEL=gemma3:4b
OLLAMA_BASE_URL=http://localhost:11434
# OLLAMA_EMBED_MODEL=                     # 설정 시 tool_rag_router가 /api/embeddings로 의미 유사도 가산

# 4) 라우팅 우선순위 제어
# PREFER_LOCAL_LLM=true | false           # 미지정 시 GPU/VRAM 및 Groq 쿨다운 기준 자동 판별
# GPU_VRAM_GB=8                           # 자동 감지 대신 VRAM(GB) 수동 지정

# 5) 크롤링 / 플래너 옵션
MIN_LLM_CONTENT_CHARS=120
LLM_MAX_INPUT_CHARS=4000
PLAN_MAX_TOKENS=600                       # 최대 1000으로 상한 제한
# RSS_SOURCES_JSON={"커스텀/소스":{"urls":["https://..."],"category":"IT"}}