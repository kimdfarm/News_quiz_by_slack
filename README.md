# 뉴스 기반 시사 상식 퀴즈 및 RAG·MCP 슬랙 에이전트 봇 (News_quiz_by_slack)

## 1. 목적

직잡 수집하는 경제·IT 분야 뉴스 데이터(본문, 요약, 기자·매체별 관점/의견)를 구조화하여 저장하고, 슬랙(Slack) 환경에서 하이브리드 RAG 검색과 MCP(Model Context Protocol) 도구를 연계해 시사 상식 퀴즈 출제·채점·해설·후속 질의응답을 수행하는 에이전트 봇입니다.

* **단일 MCP 추상화 및 계층 분리:** 기존 단일 MCP 구조를 도메인 단위로 추상화해 슬랙과 독립된 코어 모듈(`NEWS/`, `QUIZ/mcp/quiz_mcp_server.py`, `QUIZ/sources/base.py`)을 분리 유지함으로써 웹·API 등 다른 애플리케이션에서도 재사용할 수 있도록 설계했습니다.
* **Slack Kit 전용 계층 분리:** 버튼·모달·선택 피커·페이지네이션·삭제/내보내기 확인 UI 등 슬랙 인터랙션 요소는 `slack/news_mcp/` 및 `slack/quiz_mcp/`의 Block Kit UI 키트로 분리했습니다.

## 2. 기능
* **기능 1 (뉴스 수집·저장 및 하이브리드 RAG/MCP 연동):** 경제·IT 뉴스 RSS 수집, SQLite/PostgreSQL 저장소 관리, FAISS·PostgreSQL 하이브리드 RAG 검색 및 도메인 분리형 MCP 도구를 호출합니다.
* **기능 2 (LangGraph 기반 6종 퀴즈 출제·검증 및 채점·해설):** 객관식, OX, 빈칸, 단답형, 서술형, 관점 비교 서술형 문항을 `StateGraph` 파이프라인(검색 → 적합성 판정 → 지문 합성 → 문항 생성 → 품질 검증/자료 감축 재구성)으로 생성하고, 채점 해설 및 반박 피드백을 LangSmith 트레이싱·데이터셋과 연동합니다.
* **기능 3 (슬랙 멘션·스레드 연속 질의 및 파일 입출력):** 슬랙 채널에서 봇을 멘션(`@봇이름 ...`)하면 동일 스레드(`thread_ts`)에 답변과 근거(`📚`)를 제공하고 이어 묻기("이 지문을 활용한 서술형 퀴즈로 재작성 해줘", "체점 결과 보여줘" 등)를 처리합니다. 첨부 파일 처리 및 내보내기 업로드를 위해 `files:read`, `files:write` 권한을 연동합니다.
* **예시 질문:**
  * `@kimdfarm-20241496-Bot IT 관련 RSS 언론 5개씩 수집해줘 / 1시간동안 (혹은 오전 11시까지) 5분마다 5개씩 수집해줘`
  * `@kimdfarm-20241496-Bot it 관련 ox 문제 만들어줘`
  * `@kimdfarm-20241496-Bot 이 지문을 활용한 서술형 퀴즈로 재작성 해줘`
  * `@kimdfarm-20241496-Bot 저장된 퀴즈 데이터 조회해 줘`

## 2-1. RSS 언론 수집 기능 및 사용 방법

경제·IT 분야 RSS 피드로부터 기사를 수집해 SQLite/PostgreSQL 저장소에 적재합니다. 자연어 명령뿐 아니라 슬랙 Block Kit UI를 통한 수동 선택과 주기적 스케줄 수집을 지원합니다.

* **주요 기능**
  * **단발 수집 및 진행 상태 리포트:** 지정한 언론사·카테고리·건수 기준으로 즉시 수집을 수행하며, 수집 진행 현황(`언론 (n/N) · RSS (n/N)`, 누적 저장 건수, 수집 회차)을 실시간으로 갱신합니다.
  * **인터랙티브 RSS 수동 선택 UI:** `카테고리` 모드와 언론사 `이름` 모드를 전환할 수 있고, 피드당 수집 개수 조절(`-` / `+` / `최대`) 및 실행 방식(`단발 수집` 등)을 버튼으로 고른 뒤 수집을 시작합니다.
  * **주기(스케줄) RSS 수집:** 종료 시각·간격(예: 오후 4시 30분까지 20분마다, 대상 언론/피드별 건수)을 설정해 주기적으로 수집을 돌리며, `시작 대기` → `스케줄 시작됨` → 회차(`1회`, `2회`...)별 저장 건수 및 누적 건수를 표시합니다.
* **사용 방법 (예시)**
  * **자연어 단발/주기 요청:** `@kimdfarm-20241496-Bot RSS IT언론 오후 4시 30분까지 20분 마다 5개씩 수집해줘`
  * **수동 선택 UI 호출:** `@kimdfarm-20241496-Bot RSS 언론 수집은 내가 직접 선택해줘` (카테고리/이름 및 수집 개수 선택 후 **선택 완료**로 실행)
![RSS 수동 수집 선택 UI](captures/cap12_rss_manual_picker_ui.png)

## 3. 사용 모델과 선택 근거

* **로컬 GPU 판별 우선 모델:** `ChatOllama` (`gemma3:4b` 등) — GPU VRAM 판별(`_detect_gpu_vram_gb`) 결과 사용 가능한 VRAM이 확보된 환경에서는 외부 API 의존 없이 로컬 모델만 단독 운용합니다.
* **클라우드 무료 티어 연동 모델:** `ChatGroq` (`openai/gpt-oss-120b` → `llama-3.3-70b-versatile` → `gpt-oss-20b` 체인) — LangChain(`ChatGroq`, `RouterChatRunnable`)을 통해 활용하며, 무료 티어 한도(RPM/RPD/TPM/TPD) 초과로 429 발생 시 60초 쿨다운 후 로컬 모델로 자동 전환합니다.
* **최후 안전망(GPU 미보유·대기 시):** `llama.cpp` (순수 CPU 모드) — 상용 API 한도 소진·대기 지연이 발생하고 별도 GPU가 없는 환경에서 최후 수단으로 CPU만으로 구동합니다.
* **임베딩 모델:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (CPU 구동 기반 도구 후보 탐색 및 유사도 판별)
* **근거 및 VRAM·토큰 운용 기준:** 실습 환경(8GB VRAM) 내에서는 12B 미만 경량 로컬 모델과 CPU 임베딩을 조합해 메모리 한도 내에서 안정적으로 동작하도록 구성했으며, 클라우드 무료 티어 호출 시에는 입력 기사 수(`display_article_count`)와 발췌 길이를 제어해 TPM/입력 길이 한도를 관리했습니다.

## 4. 사용 스택

* **Slack 연동:** Slack Bolt / Socket Mode (`slack/slack_llm_bot.py`, Block Kit UI)
* **LLM 추상화·라우팅 및 그래프:** LangChain (`ChatGroq`, `ChatOllama`, `RouterChatRunnable` — `slack/llm_router.py`), LangGraph (`StateGraph` — `QUIZ/engine/quiz_engine_main.py`), LangSmith (`slack/quiz_mcp/langsmith_feedback.py`)
* **RAG 및 저장소:** FAISS / PostgreSQL 하이브리드 RAG (`QUIZ/rag/hybrid_rag_store.py`), SQLite / PostgreSQL (`database.py`, `NEWS/core/storage_backend.py`), JSON DB (`PROJECT/*.json`, `PROJECT/_index.json`)
* **MCP 서버 및 도구:** FastMCP 기반 Core MCP (`NEWS/mcp/news_mcp_server.py`, `QUIZ/mcp/quiz_mcp_server.py`) 및 Slack 전용 MCP 계층 (`slack/news_mcp/`, `slack/quiz_mcp/`)

## 5. 실행 방법

1. 저장소 클론 및 가상환경 생성·활성화 후 패키지 설치:
   ```bash
   git clone https://github.com/kimdfarm/News_quiz_by_slack.git
   cd News_quiz_by_slack
   python -m venv .venv
   # Windows (PowerShell): .venv\Scripts\Activate.ps1
   # Git Bash / macOS / Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. 환경변수 및 Slack App 권한 설정:
   * 루트에 `.env` 파일을 생성하고 `.env.example`을 참고해 `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`, `GROQ_API_KEY`, `LANGSMITH_API_KEY`, 저장소 설정(`STORAGE_BACKEND`, `DATABASE_URL` 또는 `NEWS_SQLITE_PATH`), Ollama 설정(`OLLAMA_BASE_URL`, `OLLAMA_MODEL`)을 입력합니다. (`.env`, API 키, 토큰은 GitHub에 업로드하지 않습니다.)
   * Slack App의 **OAuth & Permissions**에서 기본 멘션·채팅 권한 외에 파일 입출력용 **`files:read`**, **`files:write`** 스코프를 반드시 활성화합니다.
3. 로컬 모델 다운로드:
   ```bash
   ollama pull gemma3:4b
   ```
4. 인덱스/저장소 상태 및 터미널 라우팅 동작 확인:
   * 터미널에서 봇을 실행하고 질의 시 CPU 임베딩 후보 탐색(`[FINAL_TOOL]`)과 최종 MCP 도구 선택·실행 로그(`captures/cap03_terminal_mcp_routing.png`) 및 `PROJECT/_index.json` 조회 출력(`captures/cap09_test4_saved_quiz_index.png`)을 확인합니다.
5. 슬랙 봇 실행:
   ```bash
   python slack/slack_llm_bot.py
   ```
   * 슬랙 채널에서 `@kimdfarm-20241496-Bot`을 멘션하여 퀴즈 출제·채점·스레드 이어 묻기를 실행합니다.

## 6. 한계와 개선 방향

* **실측 한계 및 오류 사례:**
  1. **다국어(영어) 요청 시 조회·수집 MCP 도구 오분류 오류:**
     * **현상:** 슬랙에서 `@kimdfarm-20241496-Bot Please retrieve the RSS data.`처럼 영어로 기존 데이터 조회를 요청했으나, 조회 도구 대신 수집 도구(`run_rss_by_request`)가 선택되었습니다(`candidates=['run_rss_by_request(0.633)']` → `tool=run_rss_by_request`, `request_text: None`).
     * **원인 추정:** 한국어 중심 동의어 규칙과 임베딩 유사도(`paraphrase-multilingual-MiniLM-L12-v2`)가 영어 `'retrieve'` 의도를 수집 동작과 연결하고, 필수 인자(`request_text`)가 비어 있을 때의 사전 차단 검증이 부족해 발생한 **라우팅·후보 선별 단계 오류**로 추정됩니다.
  2. **스레드 봇 및 피드백 MCP 명령 체계 분산:**
     * **현상:** 기존 채널 내 NEWS·QUIZ 봇 명령들과 스레드 기반 피드백·재작성(`rewrite_quiz_by_id`) MCP 명령 체계가 아직 완전히 일원화·정리되지 못해 일부 후속 질의 시 도구를 찾지 못하거나(`요청에 맞는 스레드 퀴즈 도구를 선택하지 못했습니다`) 새 `quiz_id` 생성 후 원본 메시지에 즉시 반영되지 않는 한계가 있습니다.
  3. **Groq 무료 티어 `gpt-oss-120b` 호출·입력 한계:**
     * **현상:** 무료 티어 환경에서 분당/일일 요청·토큰 상한(RPM/RPD/TPM/TPD) 및 입력 컨텍스트 길이 제한으로 인해 다단계 그래프 호출 시 429 대기·제한이 발생할 수 있습니다(현재 60초 쿨다운 후 로컬 전환 및 기사 수·발췌 길이 제한으로 완화 중).
* **향후 개선 방향:**
  * 영어 조회 표현(`retrieve`, `fetch`, `show`, `list`, `read`) 매핑 규칙 및 필수 인자(`request_text`) 사전 검증 보완
  * 채널 내 NEWS·QUIZ 명령과 스레드 피드백·재작성 MCP 명령 규약의 단일 정렬화 및 재작성 카드 즉시 업데이트 구현
  * Slack 외 타 애플리케이션에서의 `NEWS/`·`QUIZ/` 코어 MCP 호환성 점검 및 MCP 명세 기반 **Claude Code 자동 생성 테스트** 진행

## 7. 테스트표

| # | 질문 | 종류 | 봇의 답 (한 줄 요약) | 📚 근거 (봇이 보여 준 것) | 증빙 캡처 (`captures/`) | 맞나 | 메모 |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | 최근 수집된 IT 분야 주요 기사 핵심 내용 알려줘 | 표준 | Slackbot이 분야를 `IT`로 조회해 Slack Block Kit 기반 조회 UI를 출력함 | 로컬 SQLite 저장소 `분야: IT` 조건 직접 조회 결과 (`표시 건수: 0건`) | `cap06_test1_it_news_query.png` | ○ | 분야(`IT`) 직접 일치 0건으로 출력되어 추후 카테고리/키워드 검색 연동 보완 예정 |
| 2 | it 관련 ox 문제 만들어줘 | 구어체 · 유형 지정 | IT·디지털 기사 기반 비문학 지문과 참/거짓 판별형 OX 퀴즈 UI 출제 | 유형: `ox_quiz`, 저장 파일(`PROJECT/디지털.json`) 및 `① O (참)` / `② X (거짓)` 버튼 생성 | `cap07_test2_ox_quiz_gen.png` | ○ | `registry.py` 등록 및 `types`/프롬프트 보완 후 정상 동작 확인 |
| 3 | 이 지문을 활용한 서술형 퀴즈로 재작성 해줘 | 이어 묻기 («방금/그럼») | 같은 스레드에서 채점 해설 확인 후 피드백·재작성 도구가 호출되어 새 문항으로 재작성 완료 | 동일 스레드(`thread_ts`) 내 `rewrite_quiz_by_id` 호출 및 새 `quiz_id` 재작성 완료 로그 | `cap08_test3_thread_rewrite.png` | ○ | 새 `quiz_id` 재작성은 완료되나 원본 카드 본문 자동 갱신은 보완 예정 |
| 4 | 저장된 퀴즈 데이터 조회해 줘 | 표준 (MCP 도구) | QUIZ MCP 조회 도구가 호출되어 저장된 퀴즈 목록 선택 UI(총 10건) 출력 | `PROJECT/_index.json` 및 `<퀴즈>.json` 역인덱스 목록(1~5/10건) 조회 결과 | `cap09_test4_saved_quiz_index.png` | ○ | 도메인 분리된 QUIZ MCP 조회 도구 정상 호출 확인 |
| 5 | 2026년 화성 유인 탐사선 발사 일정 알려줘 | **자료에 없는 것** | 실행할 도구를 확정하지 못했다고 안내하며 사용 가능한 명령어 예시 제시 | 근거 없음 (도구 미확정 및 할루시네이션 차단 응답) | `cap10_test5_out_of_scope_guard.png` | ○ | 자료에 없는 정보에 대해 지어내지 않고 안전하게 안내함 |

## 8. 실행 및 검증 증빙 캡처 (`captures/`)

저장소의 `captures/` 폴더에는 아래 10종의 실행·테스트 증빙 이미지가 수록되어 있습니다.

### ① 필수 구현 증빙 3종
* **인덱스 및 저장 데이터 조회 출력 (`captures/cap09_test4_saved_quiz_index.png`)**
  ![저장된 퀴즈 인덱스 조회 화면](captures/cap09_test4_saved_quiz_index.png)
* **터미널 실행 및 MCP 도구 라우팅·호출 로그 (`captures/cap03_terminal_mcp_routing.png`)**
  ![터미널 MCP 도구 선택 및 실행 로그](captures/cap03_terminal_mcp_routing.png)
* **슬랙 대화 및 같은 스레드 이어 묻기 (`captures/cap08_test3_thread_rewrite.png`)**
  ![동일 스레드 채점 해설 및 서술형 퀴즈 재작성](captures/cap08_test3_thread_rewrite.png)

### ② 5문항 테스트 및 트러블슈팅 증빙 캡처
* `captures/cap01_multi_perspective_before.png`: 관점 비교 서술형 개선 전(지문·문항 대상 불일치) 화면
* `captures/cap02_multi_perspective_after.png`: 관점 비교 서술형 개선 후(3개 기업 사례 정합성 확보) 화면
* `captures/cap04_ox_quiz_mid_csat.png`: OX 퀴즈 유형 분기 수정 중간 단계(객관식 출력) 화면
* `captures/cap05_ox_quiz_fixed.png`: OX 퀴즈 유형 및 프롬프트 보완 후 정상 출제 화면
* `captures/cap06_test1_it_news_query.png`: 테스트 1 — IT 분야 뉴스 조회 실행 화면
* `captures/cap07_test2_ox_quiz_gen.png`: 테스트 2 — `it 관련 ox 문제 만들어줘` 실행 화면
* `captures/cap10_test5_out_of_scope_guard.png`: 테스트 5 — 자료에 없는 질문에 대한 안전 방어 화면
## 8. 실행 및 검증 증빙 캡처 (`captures/`)

저장소의 `captures/` 폴더에는 아래 10종의 실행·테스트 증빙 이미지가 수록되어 있습니다.

### ① 필수 구현 증빙 3종
* **인덱스 및 저장 데이터 조회 출력 (`captures/cap09_test4_saved_quiz_index.png`)**
  ![저장된 퀴즈 인덱스 조회 화면](captures/cap09_test4_saved_quiz_index.png)
* **터미널 실행 및 MCP 도구 라우팅·호출 로그 (`captures/cap03_terminal_mcp_routing.png`)**
  ![터미널 MCP 도구 선택 및 실행 로그](captures/cap03_terminal_mcp_routing.png)
* **슬랙 대화 및 같은 스레드 이어 묻기 (`captures/cap08_test3_thread_followup_rewrite.png`)**
  ![동일 스레드 채점 해설 및 서술형 퀴즈 재작성](captures/cap08_test3_thread_followup_rewrite.png)

### ② 5문항 테스트 및 트러블슈팅 증빙 캡처
* `captures/cap01_multi_perspective_before.png`: 관점 비교 서술형 개선 전(지문·문항 대상 불일치) 화면
* `captures/cap02_multi_perspective_after.png`: 관점 비교 서술형 개선 후(3개 기업 사례 정합성 확보) 화면
* `captures/cap04_ox_quiz_routing_mid.png`: OX 퀴즈 유형 분기 수정 중간 단계(객관식 출력) 화면
* `captures/cap05_ox_quiz_fixed_output.png`: OX 퀴즈 유형 및 프롬프트 보완 후 정상 출제 화면
* `captures/cap06_test1_it_news_query.png`: 테스트 1 — IT 분야 뉴스 조회 실행 화면
* `captures/cap07_test2_ox_quiz_generation.png`: 테스트 2 — `it 관련 ox 문제 만들어줘` 실행 화면
* `captures/cap10_test5_out_of_scope_guard.png`: 테스트 5 — 자료에 없는 질문에 대한 안전 방어 화면
* `captures/cap11_rss_single_progress.png` : 단발 수집 진행 상태(RSS 수집 중... — 언론 (1/46) · RSS (2/11) 연합/종합 [종합])
* `captures/cap12_rss_manual_picker_ui.png` — RSS 수동 수집 선택 UI (카테고리 모드, 산업_IT 선택, 수집 개수 3개, 단발 수집)
* `captures/cap13_rss_manual_selected.png` — RSS 수동 선택 완료 (대상: [산업_IT] / 수집량: 3개 / 방식: 단발 수집)   
* `captures/cap14_rss_manual_running.png` — 수동 선택 후 단발 수집 진행 화면 (언론 (1/2) · RSS (1/3) 연합/산업_IT [IT/산업])   
* `captures/cap15_rss_schedule_started.png` — 주기 RSS 수집 스케줄 시작 화면 (20분, 시작 대기 → 스케줄 시작됨)   
* `captures/cap16_rss_schedule_running.png` — 주기 RSS 수집 회차 진행 화면 (#1 수집 중, 회차: 1회 | 이번 저장 2건 | 누적 2건)   