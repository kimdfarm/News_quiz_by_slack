# QUIZ_MCP_GUIDE.md — Core QUIZ MCP 개발자 가이드

`QUIZ/mcp/quiz_mcp_server.py`는 외부 텍스트, 문서, JSON, 로컬 파일 및 `QUIZ/sources`·`QUIZ/rag` 인덱스를 기반으로 퀴즈를 생성·변형·색인·관리하는 FastMCP 서버입니다. 내부 흐름은 `QUIZ/quiz_workflow.py`를 중심으로 `engine/`, `rag/`, `storage/` 모듈과 연결됩니다.

---

## 1. 환경 변수 설정

| 변수명 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `QUIZ_PROJECT_DIR` | `QUIZ/PROJECT` | 주제별 퀴즈 JSON 및 번들이 저장되는 디렉터리 (`storage/quiz_json_dbms.py`) |
| `QUIZ_RAG_FAISS_DIR` | `QUIZ/cookie/faiss_quiz_rag` | 기본 FAISS 하이브리드 RAG 인덱스 경로 (`rag/hybrid_rag_store.py`) |
| `QUIZ_LLM_PROVIDER` | *(비어 있음 = 자동 폴백)* | `ollama` 지정 시 로컬 모델 우선, 미지정 시 `QUIZ/llm_router.py` 정책 따름 |

---

## 2. MCP 클라이언트 등록 (Claude Code / Claude Desktop)

프로젝트 루트 기준으로 MCP 설정(`.mcp.json` 또는 `claude_desktop_config.json`)에 아래 항목을 추가합니다.

```json
{
  "mcpServers": {
    "core-quiz-mcp": {
      "command": "python",
      "args": ["QUIZ/mcp/quiz_mcp_server.py"],
      "env": {
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

---

## 3. 제공 MCP 도구 명세 (`core-quiz-mcp`)

### 3.1 `route_quiz_tool_tool`
`QUIZ/router/quiz_tool_router.py`를 통해 자연어 요청과 선택적 컨텍스트를 분석하고, 가장 적합한 QUIZ MCP 도구와 추출된 인자를 JSON으로 반환합니다.
- **입력**:
  - `user_text` (`str`, 필수): 사용자 자연어 요청
  - `context` (`dict | null`): 추가 메타정보 (예: `{"has_files": true}`)
  - `top_k` (`int`, 기본 `4`): 후보 도구 검색 개수
- **반환**: `{"tool": "<도구명 또는 none>", ...추출된 인자}`

### 3.2 `generate_quiz_from_sources_tool`
외부 자료(`texts`, `documents`, `json_payload`, `file_path`)를 `QUIZ/sources/base.py`로 정규화하거나 기존 RAG/소스 프로바이더를 활용해 `quiz_workflow.py` -> `engine/quiz_engine_main.py`로 퀴즈를 생성하고, `storage/quiz_postprocess.py` 후처리를 거쳐 `PROJECT/`에 저장합니다.
- **입력**:
  - `user_text` (`str`, 필수): 출제 지시문 (예: `"반도체 공정 핵심 개념으로 4지선다 2문제 만들어줘"`)
  - `topic` (`str | null`): 저장할 주제명 (`PROJECT/<topic>.json`)
  - `texts` (`list[str] | null`): 원문 텍스트 리스트
  - `documents` (`list[dict] | null`): `title`, `content`, `source`, `category` 등을 포함한 문서 객체 리스트
  - `json_payload` (`any | null`): JSON 문자열, 객체 또는 배열
  - `file_path` (`str | null`): 로컬 `.txt`, `.md`, `.json`, `.jsonl` 파일 경로
  - `source_name` (`str`, 기본 `"external_source"`): 출처 표기명 (또는 등록된 `QuizSourceProvider` 식별자)
  - `question_type` (`str | null`): 문항 유형 (`multiple_choice`, `essay`, `csat_passage_set` 등 `QUIZ/types/` 스펙 참조)
  - `limit` (`int`, 기본 `4`): 참조할 소스 최대 개수
  - `num_choices` / `num_correct` (`int | null`): 객관식 선지 수 / 정답 수 (`engine/engine_multiple_choice.py` 전달)
  - `rag_namespace` (`str | null`): 외부 자료를 별도 FAISS 네임스페이스에 색인 후 검색할 때 지정
  - `llm_rule` (`str | null`) / `custom_rubric` (`list[str] | null`): 추가 출제 규칙 및 서술형 채점 기준 (`engine/engine_essay.py` 전달)
- **반환**: `{"status": "ok|aborted", "topic": ..., "quiz_id": ..., "saved_path": ..., "quiz_record": ...}`

### 3.3 `regenerate_quiz_tool`
`storage/quiz_json_dbms.py`로 `PROJECT/`에 저장된 기존 퀴즈를 불러온 뒤 `engine/quiz_engine_main.py`의 재생성 로직을 실행해 관점이나 형식을 바꾼 변형 퀴즈를 새로 생성·저장합니다.
- **입력**: `quiz_id` (`str | null`), `topic` (`str | null`), `user_text` (`str`), `target_format` (`"essay" | "multiple_choice" | null`), `question_type`, `num_choices`, `num_correct`
- **반환**: `{"status": "ok|not_found|aborted", "source_quiz_id": ..., "new_quiz_id": ..., "saved_path": ..., "quiz_record": ...}`

### 3.4 `index_external_documents_tool`
퀴즈를 바로 생성하지 않고 외부 텍스트/문서/JSON/파일을 `QUIZ/sources/base.py`로 정규화한 뒤 `QUIZ/rag/hybrid_rag_store.py`의 FAISS 하이브리드 RAG 인덱스에 미리 색인합니다.
- **입력**: `texts`, `documents`, `json_payload`, `file_path`, `source_name`, `category`, `rag_namespace`
- **반환**: `{"status": "ok|error", "index_dir": ..., "total_parsed": int, "newly_indexed": int, "skipped_existing": int}`

### 3.5 `sync_quiz_rag_index_tool`
SQLite 또는 PostgreSQL 저장소와 `QUIZ/rag/hybrid_rag_store.py`의 FAISS 퀴즈 RAG 인덱스를 동기화합니다.
- **입력**: `storage_mode` (`"sqlite" | "postgres"`), `rag_namespace` (`str | null`), `documents` (`list[dict] | null`)
- **반환**: `{"status": "ok", "index_dir": ..., "synced_count": int, ...}`

### 3.6 `list_quiz_topics_tool`
`PROJECT/` 디렉터리의 주제별 JSON 파일 목록과 문항 수를 조회합니다.
- **입력**: 없음
- **반환**: `{"status": "ok", "project_dir": ..., "topic_count": int, "topics": [...]}`

### 3.7 `query_quizzes_tool`
`topic`, `quiz_id`, `keyword` 조건으로 저장된 퀴즈 레코드를 검색합니다.
- **입력**: `topic` (`str | null`), `quiz_id` (`str | null`), `keyword` (`str | null`), `limit` (`int`, 기본 `20`)
- **반환**: `{"status": "ok", "count": int, "total_matched": int, "records": [...]}`

### 3.8 `import_quiz_records_tool`
외부에서 작성된 퀴즈 JSON을 스키마 검증 및 `storage/quiz_postprocess.py` 정규화 후 `PROJECT/`에 적재합니다.
- **입력**: `json_payload` (`any`, 필수), `fallback_topic` (`str | null`), `overwrite` (`bool`, 기본 `false`)
- **반환**: `{"status": "ok|rejected|no_change|error", "inserted_count": int, "inserted_ids": [...], "rejected": [...]}`

### 3.9 `delete_quiz_tool`
`quiz_id`, `topic`, 또는 전체 삭제(`delete_all=True`) 기준으로 저장된 퀴즈를 삭제합니다.
- **입력**: `quiz_id` (`str | null`), `topic` (`str | null`), `delete_all` (`bool`, 기본 `false`)
- **반환**: `{"status": "ok|not_found|error", "deleted_count": int}`

### 3.10 `export_quiz_bundle_tool`
`storage/quiz_json_dbms.py`를 통해 저장된 퀴즈들을 문제집 번들 JSON 파일로 묶어 내보냅니다.
- **입력**: `topics` (`list[str] | null`), `template_style` (`str`, 기본 `"csat_2col"`), `output_filename` (`str | null`)
- **반환**: `{"status": "ok", "exported_path": ..., "template_style": ...}`

---

## 4. Python 호스트 애플리케이션 연동 예시

Slack 봇 등 호스트 앱에서 커스텀 LLM 호출기나 외부 기사/문서 조회기를 연결할 때는 `configure_quiz_mcp_runtime()` 또는 `QUIZ/sources/base.py`의 소스 레지스트리를 사용합니다.

```python
from QUIZ.mcp.quiz_mcp_server import (
    configure_quiz_mcp_runtime,
    generate_quiz_from_sources_tool,
)
from QUIZ.router.quiz_tool_router import route_quiz_tool

# 1. 선택적 런타임 콜백 주입
configure_quiz_mcp_runtime(
    llm_call_fn=my_llm_fn,
    articles_fetch_fn=my_source_fetch_fn,
)

# 2. 자연어 요청 라우팅
decision = route_quiz_tool("첨부한 강의 요약본으로 서술형 1문제 만들어줘")

# 3. 직접 도구 호출
result = generate_quiz_from_sources_tool(
    user_text="핵심 개념 위주로 4지선다 1문제 출제해줘",
    topic="os_kernel",
    texts=["페이지 테이블은 가상 주소를 물리 주소로 매핑하는 자료구조다..."],
    rag_namespace="lecture_os",
)
```