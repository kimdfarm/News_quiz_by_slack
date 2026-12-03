# CONTEXT.md — 대상 문서 및 데이터 명세

## 1. 대상 문서 / 데이터 목록

| 구분 | 출처 | 형식 | 분량 / 규모 | 저장소 업로드 여부 |
| :--- | :--- | :--- | :--- | :--- |
| 경제·IT 뉴스 RSS 및 수집 기사 | 설정된 RSS 피드 카탈로그(`DEFAULT_PRESS_RSS_MAP` / `RSS_SOURCES_JSON`) | 텍스트 / JSON / SQLite·PostgreSQL 레코드 | 일일 수집 기준 10건 내외(최근 7일/슬라이딩 윈도우 기준 관리) | 공개 가능 범위만 관리(비공개·저작권 제한 원본 제외) |
| 퀴즈 데이터 및 역인덱스 | 봇 실행/퀴즈 생성 파이프라인(`QUIZ/`, `PROJECT/`) | JSON (`PROJECT/*.json`, `PROJECT/_index.json`) | 주제별 생성 문항 단위 | 필요 시 샘플/공개 가능 범위만 포함 |
| 벡터/하이브리드 RAG 인덱스 | 수집 문서 및 퀴즈 소스 색인 결과 | FAISS 인덱스 (`cookie/faiss_quiz_rag` 또는 `QUIZ_RAG_FAISS_DIR`) | 색인된 청크 단위 | 재생성 가능 시 제외 가능 |

## 2. 분할·메타데이터 설계

* **분할 방식:** 문서/기사 텍스트를 단락·구조 기준으로 분할하여 청크화(본문과 의견/관점 영역 구분 반영)
* **청크 파라미터:** `chunk_size: 500`, `overlap: 50` (기본 기준)
* **메타데이터 필드:**
  * `source` / `press`: 뉴스 출처 및 언론사
  * `category`: 분야(경제, IT 등)
  * `published_at` / 일련번호·페이지 정보: 발행 시점 및 위치 식별자
  * `opinion` / `stance_type`: 저자 의견 또는 관점 정보
  * `url`: 원문 링크

## 3. 처리 흐름

1. 슬랙 멘션(`@봇 ...`) 입력 → `slack/slack_llm_bot.py` 및 라우터(`slack/llm_router.py`, `NEWS/router/tool_rag_router.py`, `QUIZ/router/quiz_tool_router.py`)가 의도 및 도구를 선택
2. 저장소/RAG/MCP 계층(`NEWS/mcp/news_mcp_server.py`, `QUIZ/mcp/quiz_mcp_server.py`, `QUIZ/rag/hybrid_rag_store.py`)에서 관련 문서 검색 또는 도구 실행
3. 답변과 근거(`📚`)를 같은 슬랙 스레드(`thread_ts`)에 회신하고, 동일 스레드 내 후속 질문("그럼 …", "그거 …") 처리

## 4. 범위 밖 (안 하는 것)

* 대형 포털 사이트의 전체 실시간 대규모 무제한 크롤링
* 12B 이상 대형 모델의 로컬 8GB VRAM 직접 상시 구동
* `.env`, API 키, 슬랙 토큰(`xoxb-`, `xapp-`), 비공개 원본 자료, `venv/`, `__pycache__/`의 GitHub 업로드