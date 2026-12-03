# CLAUDE.md — QUIZ Core & MCP Development Guide

이 문서는 Claude Code 및 AI 에이전트가 `QUIZ` 도메인 모듈을 이해하고 수정·확장할 때 따라야 하는 핵심 규칙과 리팩토링된 패키지 구조를 정의합니다.

---

## 1. 아키텍처 핵심 원칙

- **도메인 독립성**: `QUIZ` 코어(`QUIZ/mcp/`, `QUIZ/router/`, `QUIZ/engine/`, `QUIZ/rag/`, `QUIZ/storage/`, `QUIZ/sources/`, `QUIZ/quiz_workflow.py`)는 외부 `NEWS` DB나 Slack UI에 직접 의존하지 않는 독립 모듈로 유지합니다.
- **소스 정규화 및 외부 입력 우선 + 선택적 폴백**:
  - `texts`, `documents`, `json_payload`, `file_path`가 전달되면 `QUIZ/sources/base.py`의 정규화 파이프라인을 거쳐 즉시 퀴즈 생성 또는 RAG 색인에 사용합니다.
  - 외부 입력이 없고 키워드/주제만 전달될 때만 `QuizSourceProvider` 레지스트리, `configure_quiz_mcp_runtime(articles_fetch_fn=...)`로 주입된 조회기, 또는 `QUIZ/rag/hybrid_rag_store.py`의 기본 FAISS RAG 인덱스를 폴백으로 사용합니다.
- **워크플로 및 LLM 라우터 일원화**:
  - 전체 퀴즈 생성·채점·후속 처리 흐름은 `QUIZ/quiz_workflow.py`를 통해 조율합니다.
  - 모든 LLM 호출은 `QUIZ/llm_router.py`의 `invoke_llm_with_fallback`을 통해 수행하며, 자체 LLM 클라이언트나 하드코딩된 API 호출을 새로 만들지 않습니다.

---

## 2. 디렉터리 구조 및 모듈별 역할

```text
QUIZ/
├── does/                                        # 문서/가이드/명세 디렉터리
│   ├── quiz_claude_md.md                        # Claude Code 작업 지침 (현재 파일)
│   ├── quiz_quiz_mcp_guide_md.md                # 개발자용 MCP 도구/라우터 상세 명세
│   └── quiz_news_fetcher_db_extension_guide.md  # 외부 DB 및 QuizSourceProvider 연동 가이드
├── engine/                                      # 퀴즈 생성 엔진 모듈 묶음
│   ├── engine_common.py                         # 공통 상태(TypedDict), 상수, JSON/한국어/이력/유사도 헬퍼
│   ├── engine_essay.py                          # 서술형 문항 정리, 루브릭 및 레코드 정규화
│   ├── engine_multiple_choice.py                # 객관식 선지 수/정답 수 처리, 슬롯 기반 선지 생성·검증·정규화
│   └── quiz_engine_main.py                      # LangGraph 생성 그래프 및 재생성 로직 통합 진입점
├── mcp/
│   └── quiz_mcp_server.py                       # FastMCP 기반 Core QUIZ MCP 서버 (생성·색인·조회·관리 도구 노출)
├── rag/                                         # 검색·의미 분류 모듈 묶음
│   ├── hybrid_rag_store.py                      # FAISS / PostgreSQL 하이브리드 RAG 검색·색인 스토어
│   └── quiz_semantic_classifier.py              # 지문 전개 흐름 분류 및 스레드 의도·반박 분류기
├── router/
│   └── quiz_tool_router.py                      # 자연어 요청 -> QUIZ 도구/인자 라우팅
├── sources/                                     # 외부 데이터 소스 어댑터 계층
│   ├── __init__.py
│   └── base.py                                  # QuizSourceProvider 규약 + 문서 정규화 + 소스 레지스트리
├── storage/                                     # 저장·후처리·채점 모듈 묶음
│   ├── quiz_grader.py                           # 객관식/서술형 채점 및 반박 논증 검증 코어
│   ├── quiz_json_dbms.py                        # PROJECT/*.json 저장·조회·삭제·번들 내보내기 관리
│   └── quiz_postprocess.py                      # 제목/파일명 정리, 출처 URL/발췌 보완, 서술형 출제 의도 보강
├── types/                                       # 문항 유형별 스펙(객관식, 서술형, 수능형 지문세트 등)
├── llm_router.py                                # QUIZ 전용 LLM 라우터 및 JSON 파싱/폴백 호출
├── quiz_workflow.py                             # 전체 퀴즈 생성·채점·후속 처리 워크플로 조율
├── structure.md                                 # QUIZ 코어 구조 문서
├── PROJECT/                                     # 주제별 퀴즈 JSON 저장소 (상위/루트 설정 경로 기준)
└── cookie/                                      # FAISS 하이브리드 RAG 인덱스 디렉터리
```

---

## 3. 작업 유형별 수정 위치 매핑 (Where to Edit)

| 작업 목표 | 수정/추가 대상 파일 | 건드리지 말아야 할 곳 |
| :--- | :--- | :--- |
| 새로운 외부 DB / API 데이터 소스 연결 | `QUIZ/sources/` 하위 신규 프로바이더 (또는 호스트 앱의 `*_fetcher.py`) + `QUIZ/sources/base.py` 레지스트리 등록 | `QUIZ/engine/*`, `QUIZ/mcp/quiz_mcp_server.py` 내부에 DB 쿼리 직접 작성 금지 |
| 새로운 문항 유형(Question Type) 추가 | `QUIZ/types/` 스펙 정의 -> `QUIZ/engine/` 전용 생성기 -> `quiz_engine_main.py` 분기 연결 -> `storage/quiz_postprocess.py` 정규화 | `mcp/quiz_mcp_server.py`에 문항 생성 프롬프트 직접 하드코딩 금지 |
| 객관식 선지 생성/검증 로직 개선 | `QUIZ/engine/engine_multiple_choice.py` | `engine_common.py`에 특정 문항 유형 전용 비즈니스 로직 혼합 금지 |
| 서술형 문항/루브릭 생성 로직 개선 | `QUIZ/engine/engine_essay.py` | `storage/quiz_grader.py`와 생성 프롬프트 중복 정의 금지 |
| 채점 기준·반박 논증 평가 수정 | `QUIZ/storage/quiz_grader.py` | `engine/*` 내부에서 채점 상태 직접 변경 금지 |
| RAG 색인/하이브리드 검색 로직 변경 | `QUIZ/rag/hybrid_rag_store.py` | `QUIZ/cookie/` 인덱스 바이너리 파일 수동 편집 금지 |
| 자연어 의도 -> MCP 도구 라우팅 규칙 추가 | `QUIZ/router/quiz_tool_router.py` | `quiz_mcp_server.py` 도구 핸들러 내부에 라우팅 분기 중복 구현 금지 |
| 신규 MCP 도구 노출 | `QUIZ/mcp/quiz_mcp_server.py` (실제 처리는 `quiz_workflow.py` 또는 `storage/` 위임) | MCP 핸들러 함수 안에 긴 비즈니스 로직 직접 작성 금지 |

---

## 4. 핵심 데이터 계약 (Data Contracts)

### 4.1 표준 입력 문서 스키마 (`QUIZ/sources/base.py`)
외부 소스나 DB 조회 결과를 `QUIZ` 엔진 또는 RAG 스토어로 전달할 때는 아래 필드로 정규화합니다.
- **필수/핵심 필드**: `title` (`str`), `content` (`str`), `summary` (`str`), `source` (`str`)
- **선택/메타 필드**: `press` (`str`), `category` (`str`), `facts` (`str`), `opinion` (`str`), `stance_type` (`str`, 기본 `"중립"`), `url` (`str`), `published_at` (`str`)

### 4.2 저장 퀴즈 레코드 스키마 (`QUIZ/PROJECT/<topic>.json`)
`storage/quiz_json_dbms.py`와 `storage/quiz_postprocess.py`를 통과하는 모든 퀴즈 레코드는 아래 구조를 유지해야 합니다.
- **공통 식별/메타**: `quiz_id` (`str`), `topic` (`str`), `question_type` (`"multiple_choice" | "essay" | ...`), `title` (`str`), `question` (`str`), `explanation` (`str`), `sources` (`list[dict]`), `created_at` (`str`)
- **객관식 전용**: `choices` (`list[str]`), `answer` (`int | list[int]`)
- **서술형 전용**: `model_answer` (`str`), `rubric` (`list[str]`), `intent` (`str`)

---

## 5. 절대 금지 사항 (Guardrails)

1. **`NEWS` 및 외부 서비스 직접 임포트 금지**: `QUIZ/` 내부 코드에서 `from NEWS...` 또는 `from slack...`을 직접 임포트하지 마세요. 외부 연동은 반드시 `QUIZ/sources/base.py` 또는 `configure_quiz_mcp_runtime()` 콜백 주입으로 처리합니다.
2. **`llm_router.py` 우회 금지**: OpenAI, Anthropic, Ollama SDK를 개별 모듈에서 직접 호출하지 말고 반드시 `QUIZ/llm_router.py`의 `invoke_llm_with_fallback`을 사용하세요.
3. **`PROJECT/*.json` 직접 파일 I/O 금지**: `open("QUIZ/PROJECT/...")`로 직접 읽고 쓰지 말고 `QUIZ/storage/quiz_json_dbms.py`의 CRUD 함수와 `quiz_postprocess.py`를 거치세요.
4. **환경 변수 하드코딩 금지**: 저장 경로와 인덱스 경로는 항상 `QUIZ_PROJECT_DIR`, `QUIZ_RAG_FAISS_DIR` 환경 변수 설정을 우선 따릅니다.

---

## 6. 코드 수정 후 검증 체크리스트

코드를 수정한 뒤에는 아래 순서로 모듈 임포트 및 기본 동작을 검증합니다.

```bash
# 1. 주요 패키지 순환 참조 및 문법 오류 확인
python -c "import QUIZ.llm_router, QUIZ.quiz_workflow, QUIZ.sources.base, QUIZ.engine.quiz_engine_main, QUIZ.mcp.quiz_mcp_server; print('ALL_IMPORTS_OK')"

# 2. 라우터 동작 스모크 테스트
python -c "from QUIZ.router.quiz_tool_router import route_quiz_tool; print(route_quiz_tool('운영체제 요약본으로 4지선다 1문제 만들어줘'))"

# 3. 저장소 토픽 목록 조회 확인
python -c "from QUIZ.mcp.quiz_mcp_server import list_quiz_topics_tool; print(list_quiz_topics_tool())"
```

---

## 7. 연관 문서 안내

- **MCP 서버 실행 및 10종 도구 상세 입출력 명세**: `QUIZ/does/quiz_quiz_mcp_guide_md.md`
- **외부 DB 연동(`QuizSourceProvider`) 및 Slack 뉴스 페처 패턴**: `QUIZ/does/quiz_news_fetcher_db_extension_guide.md`