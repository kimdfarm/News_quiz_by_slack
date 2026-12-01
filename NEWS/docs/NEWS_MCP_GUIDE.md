# Core News MCP 가이드

외부 개발자 및 AI 에이전트가 `NEWS/mcp/news_mcp_server.py` (`core-news-mcp`)를 연동하고, 저장소·RSS 수집·도구 라우팅·LLM 라우팅을 구성하기 위한 상세 가이드입니다.

---

## 1. 모듈 구성 및 책임

| 파일 | 역할 |
| --- | --- |
| `NEWS/mcp/news_mcp_server.py` | `FastMCP("core-news-mcp")` 서버 진입점. 순수 `dict` 형태로 상태·수집·조회·동기화·삭제·병합 결과를 반환 |
| `NEWS/core/llm_router.py` | 상용(Groq) 및 로컬(Ollama) 호출, 레이트리밋(`429`) 쿨다운·폴백, GPU/VRAM 기반 로컬 우선순위 판별, `RouterChatRunnable`, `extract_json` |
| `NEWS/core/storage_state.py` | `postgres` / `sqlite` 모드 정규화, `storage_mode_state.json` 상태 읽기/쓰기, 자연어 저장소 변경 의도 판별 |
| `NEWS/storage_mode_config.py` | 저장소 모드 영속화(`storage_mode_state.json`) 및 자연어 저장소 변경 의도 분석 헬퍼 |
| `NEWS/core/storage_backend.py` | SQLite/PostgreSQL 기사 조회(`fetch_recent_news`), 조건부 삭제(`delete_news_by_filter`), 단방향 동기화(`sync_*`), SQLite 스키마 검증 및 병합 |
| `NEWS/core/schedule_planner.py` | 정규식 + LLM 기반 시작/종료 시각, 반복 주기(`interval_sec`), 정제된 `request_text` 및 RSS 설정 요약 생성 |
| `NEWS/router/tool_rag_router.py` | `MCP_TOOL_REGISTRY` 정의 및 동의어·그룹 힌트·규칙·선택적 임베딩 기반 도구 후보 검색(`retrieve_top_tools`) |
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
```

---

## 3. MCP 클라이언트 연동 예시

`NEWS/mcp/news_mcp_server.py`는 `mcp.run()`으로 실행됩니다.

```json
{
  "core-news-mcp": {
    "command": "python",
    "args": ["-m", "NEWS.mcp.news_mcp_server"],
    "cwd": "<PROJECT_ROOT>",
    "env": {
      "STORAGE_BACKEND": "sqlite",
      "GROQ_API_KEY": "your_groq_api_key",
      "USE_OLLAMA": "true",
      "OLLAMA_MODEL": "gemma3:4b",
      "OLLAMA_BASE_URL": "http://localhost:11434"
    }
  }
}
```

---

## 4. 제공 MCP 도구 레퍼런스

`NEWS/mcp/news_mcp_server.py`에 등록된 도구 목록입니다.

### 저장소 상태 및 통계
- `get_storage_status_tool(sqlite_path: Optional[str] = None)`
  - 현재 활성 저장소(`active_backend`)와 SQLite/PostgreSQL 각각의 존재 여부, 이슈/관점 건수, 언론사별·분야별 분포를 반환합니다.
- `set_storage_backend_tool(storage_backend: str)`
  - `'sqlite'` 또는 `'postgres'`(별칭 포함 정규화 가능)로 활성 백엔드를 변경하고 `storage_mode_state.json` 및 환경변수 `STORAGE_BACKEND`에 반영합니다.
- `get_storage_stats_tool(target_backend: Optional[str] = None, sqlite_path: Optional[str] = None)`
  - 지정한 백엔드(미지정 시 현재 활성 백엔드)의 통계를 조회합니다.
- `get_sqlite_file_info_tool(sqlite_path: Optional[str] = None)`
  - SQLite 파일 존재 여부, 파일 크기(`size_bytes`), 관점/이슈 건수를 반환합니다.

### RSS 수집 계획 및 실행
- `list_rss_sources_tool()`
  - 현재 등록된 RSS 소스(`source_name`, `category`, `urls`) 목록을 반환합니다.
- `plan_rss_request_tool(request_text: str, storage_mode: Optional[str] = None, sqlite_path: Optional[str] = None)`
  - 실제 크롤링 없이 자연어 요청에 대한 저장소 모드, `default_limit`, `configs`, `unsupported_items` 계획을 반환합니다.
- `run_rss_by_request_tool(request_text: str, storage_mode: Optional[str] = None, sqlite_path: Optional[str] = None)`
  - 요청 계획에 따라 RSS 피드를 수집·분석·저장하고 `processed_total`, `skipped_total`, `backup_total`, `sources`, `articles`를 반환합니다.

### 저장 데이터 조회, 동기화, 병합 및 삭제
- `query_stored_news_tool(category=None, keyword=None, source=None, days=None, limit=None, include_raw_content=True, include_uncompleted=True, storage_backend=None, sqlite_path=None)`
  - 저장된 뉴스 기사 목록(`title`, `facts`, `opinion`, `stance_type`, `url`, `author_name`, `keywords`, `source`, `category`, `published_at` 등)을 조회합니다.
- `query_issues_with_perspectives_tool(category=None, keyword=None, source=None, days=None, limit=None, include_raw_content=True, storage_backend=None, sqlite_path=None)`
  - 이슈별 요약·키워드와 각 이슈에 묶인 기자별 관점(`perspectives`) 목록을 반환합니다.
- `sync_sqlite_to_postgres_tool(limit: Optional[int] = None, sqlite_path: Optional[str] = None)`
  - 로컬 SQLite -> PostgreSQL 단방향 동기화(중복 URL/해시/제목 스킵)를 실행합니다.
- `sync_postgres_to_sqlite_tool(limit: Optional[int] = None, sqlite_path: Optional[str] = None)`
  - PostgreSQL -> 로컬 SQLite 단방향 동기화를 실행합니다.
- `import_sqlite_file_tool(uploaded_sqlite_path: str, target_sqlite_path: Optional[str] = None)`
  - 외부 SQLite 파일 헤더 및 필수 테이블/컬럼(`categories`, `sources`, `news_issues`, `news_perspectives`)을 검증한 뒤 대상 SQLite DB에 병합합니다.
- `delete_news_records_tool(source=None, category=None, keyword=None, days=None, limit=None, order="newest", delete_all=False, target_backend=None, sqlite_path=None)`
  - 조건에 따라 관점 레코드를 삭제하고 고아 이슈(`news_issues`)를 정리합니다.

### 도구 후보 검색
- `route_news_tools_tool(user_text: str, top_k: int = 4, min_score: float = 0.0)`
  - `tool_rag_router.retrieve_top_tools`를 통해 요청에 맞는 Core 뉴스 MCP 도구 후보를 반환합니다.

---

## 5. 운영 시 유의사항
- **중복·이슈 연계 적재:** `save_news_article_sqlite`는 `content_hash` 및 텍스트/임베딩 유사도(`CONTENT_SIMILARITY_THRESHOLD`)를 기준으로 기존 이슈와 중복 기사를 판별해 기자 관점을 연계합니다.
- **백업 로그:** RSS 수집 후 DB 저장 중 예외가 발생하면 `backup/failed_db_inserts.jsonl`에 레코드가 기록됩니다.
- **무조건 전체 삭제 방지:** `delete_news_records_tool` 호출 시 필터 없이 `delete_all=False`면 삭제를 거부(`status: "rejected"`)합니다.