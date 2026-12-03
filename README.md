# 뉴스 기반 시사 상식 퀴즈 슬랙 봇 (News Quiz Slack Bot)

## 1. 목적

매일 수집되는 경제·IT 분야 뉴스 및 데이터(본문·요약·관점/의견)를 바탕으로 퀴즈를 생성하고, 슬랙 채널 및 스레드에서 질문·퀴즈 출제·후속 질의응답을 통해 시사 상식 학습과 정보 탐색을 돕는 봇입니다.

## 2. 기능

* **기능 1 (데이터 수집·저장 및 RAG/MCP 연동):** 경제·IT 뉴스 RSS 및 저장소 데이터를 기반으로 검색·조회·퀴즈 생성 및 도구를 호출합니다.
* **기능 2 (슬랙 멘션 및 스레드 응답):** 슬랙에서 봇을 멘션(`@봇이름 ...`)하면 같은 스레드(`thread_ts`)에 답변과 근거(`📚`)를 제공하고, 이어 묻기("그럼 …", "그거 …")를 처리합니다.
* **예시 질문:**
  * `@봇이름 최근 IT 뉴스 핵심 내용 알려줘`
  * `@봇이름 경제 기사 바탕으로 4지선다 퀴즈 내줘`
  * `@봇이름 그럼 그 내용 요약해 줘`

## 3. 사용 모델과 선택 근거

* **생성 모델:** `gemma3:4b` (로컬 Ollama 구동, 필요 시 설정에 따른 폴백/모델 라우팅 적용)
* **임베딩 모델:** 경량 오픈소스/로컬 임베딩 모델 (8GB VRAM 제약 내 구동 기준)
* **근거 및 VRAM 계산:** 실습 환경(VRAM 8GB) 내에서 생성 모델과 임베딩 모델이 함께 올라가도 무리가 없도록 12B 미만의 경량 모델을 중심으로 구성했습니다(생성 모델 약 3~4.5GB 수준 + 임베딩/런타임 오버헤드 합산 8GB 이내 운용).

## 4. 사용 스택

* **Slack 연동:** Slack Bolt / Socket Mode (`slack/slack_llm_bot.py`)
* **라우팅 및 에이전트/워크플로:** `slack/llm_router.py`, `NEWS/router/tool_rag_router.py`, `QUIZ/router/quiz_tool_router.py`, `QUIZ/quiz_workflow.py`
* **RAG 및 저장소:** FAISS / PostgreSQL 하이브리드 RAG (`QUIZ/rag/hybrid_rag_store.py`), SQLite / PostgreSQL (`database.py`, `NEWS/core/storage_backend.py`, `PROJECT/*.json`)
* **MCP 서버 및 도구:** `NEWS/mcp/news_mcp_server.py`, `QUIZ/mcp/quiz_mcp_server.py`, `slack/news_mcp/`, `slack/quiz_mcp/`

## 5. 실행 방법

1. 저장소 클론 및 가상환경 생성·활성화 후 패키지 설치:
   ```bash
   git clone <내_GitHub_저장소_URL>
   cd <저장소_폴더명>
   python -m venv .venv
   # Windows (PowerShell): .venv\Scripts\Activate.ps1
   # Git Bash / macOS / Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. 환경변수 설정:
   * 루트에 `.env` 파일을 만들고 `.env.example`을 참고해 `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`, 저장소 설정(`STORAGE_BACKEND`, `DATABASE_URL` 또는 `NEWS_SQLITE_PATH`), LLM 설정(`OLLAMA_BASE_URL`, `OLLAMA_MODEL`)을 입력합니다.
   * `.env` 파일, API 키, 토큰(`xoxb-`, `xapp-`)은 GitHub에 절대 올리지 않습니다.
3. 로컬 모델 다운로드:
   ```bash
   ollama pull gemma3:4b
   ```
4. 인덱스/저장소 상태 확인 및 터미널 동작 확인:
   * 인덱스(청크 수·출처) 출력 및 터미널 실행 테스트로 검색/근거 표시/도구 호출 동작을 확인하고 `captures/`에 캡처를 남깁니다.
5. 슬랙 봇 실행:
   ```bash
   python slack/slack_llm_bot.py
   ```
   * 슬랙 채널에서 봇을 멘션하여 동일 스레드에서 대화합니다.

## 6. 한계와 개선 방향

* **실측 한계 및 오류 사례:**
  * **다국어(영어) 요청 시 의도와 다른 MCP 도구 선택 오류:**
  * **현상:** 슬랙에서 `@kimdfarm-20241496-Bot Please retrieve the RSS data.`처럼 영어로 RSS 데이터 조회를 요청했으나, 기존 저장 데이터를 조회하는 대신 수집 도구인 `run_rss_by_request`가 선택되어 실행되었습니다(`candidates=['run_rss_by_request(0.633)', ...]` → `tool=run_rss_by_request`, `request_text: None`)
  * **원인 추정:** 라우팅/도구 매칭 단계에서 한국어 중심 동의어·키워드 규칙과 임베딩 후보 점수(`paraphrase-multilingual-MiniLM-L12-v2` 기반)가 영어 입력의 "조회(retrieve)" 의도와 "수집/실행" 의도를 충분히 구분하지 못해 수집 MCP 도구가 우선 선택된 **라우팅·도구 선택 오류(검색·후보 선별 단계 문제)**로 추정됩니다
  * **개선 방향:** 영어 조회 표현(`retrieve`, `fetch`, `show`, `list`, `read`)에 대한 의도 매핑 규칙과 조회 도구 우선순위를 보완하고, `request_text` 등 핵심 인자가 비어 있을 때의 검증 로직을 강화할 필요가 있습니다.
* **개선 방향:**
  * 검색 쿼리/필터(출처, 카테고리, 기간) 정교화, 근거 기반 답변 검증 강화, 테스트 케이스 확대를 통한 회귀 점검.

## 7. 테스트표

| # | 질문 | 종류 | 봇의 답 (한 줄 요약) | 📚 근거 (봇이 보여 준 것) | 맞나 | 메모 |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | [내 자료 기반 질문 1] | 표준 | [답변 한 줄 요약] | [표시된 출처/근거] | ○ / × | [관찰 메모] |
| 2 | [내 자료 기반 질문 2] | 구어체 · 줄임말 | [답변 한 줄 요약] | [표시된 출처/근거] | ○ / × | [관찰 메모] |
| 3 | [3번 스레드에서 이어 묻는 질문] | 이어 묻기 («그럼 …») | [답변 한 줄 요약] | [표시된 출처/근거] | ○ / × | [같은 스레드 연속 질의 확인] |
| 4 | [내 자료 기반 질문 3] | 표준 | [답변 한 줄 요약] | [표시된 출처/근거] | ○ / × | [관찰 메모] |
| 5 | [내 자료에 없는 질문] | **자료에 없는 것** | [답변 한 줄 요약] | [표시된 출처/근거 또는 없음] | ○ / × | «찾지 못했습니다» 등 미확인 응답 여부 |