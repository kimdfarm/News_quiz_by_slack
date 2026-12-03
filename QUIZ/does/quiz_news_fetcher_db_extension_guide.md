## 4. 다른 DB / 데이터 소스로 확장하기 (Claude Code & 개발자 가이드)

### 4.1 기본 원칙

1. **코어(`QUIZ/engine/`, `QUIZ/mcp/`, `QUIZ/quiz_workflow.py`) 침범 최소화**: 특정 외부 DB 쿼리나 접속 코드를 엔진이나 MCP 서버에 직접 넣지 않고, `QUIZ/sources/` 하위 프로바이더 또는 별도 `*_fetcher.py` 모듈로 분리합니다.
2. **공통 문서 스키마 및 `QUIZ/sources/base.py` 규약 유지**: 외부 DB 레코드는 아래 딕셔너리 형태로 정규화해 전달합니다.
   - `title`, `summary`, `facts`, `content`, `opinion`, `stance_type`, `source`, `press`, `category`, `url`, `published_at`
3. **연결 방식 선택**:
   - **소스 레지스트리 등록 (`QUIZ/sources/base.py`)**: `QuizSourceProvider` 규약을 구현하고 소스 레지스트리에 등록해 표준 데이터 소스로 확장합니다.
   - **런타임 주입 (`configure_quiz_mcp_runtime`)**: 키워드/주제 기반 자동 조회 시 커스텀 DB 조회 함수를 `articles_fetch_fn`으로 주입합니다.
   - **직접 전달 (`documents` / `texts`)**: 조회한 레코드를 `documents`로 변환해 `generate_quiz_from_sources_tool`에 직접 전달합니다.
   - **RAG 색인 후 출제 (`index_external_documents_tool` / `rag_namespace`)**: `QUIZ/rag/hybrid_rag_store.py`를 통해 외부 데이터를 네임스페이스별로 미리 색인한 뒤 퀴즈를 생성합니다.

### 4.2 커스텀 DB 페처 템플릿

```python
from typing import Any, Dict, List, Optional


def _to_quiz_doc(
    row: Dict[str, Any],
    default_source: str = "custom_db",
) -> Dict[str, Any]:
    title = str(row.get("title") or "").strip()
    body = str(
        row.get("content") or row.get("summary") or row.get("body") or ""
    ).strip()
    source = str(row.get("source") or default_source).strip()
    return {
        "title": title,
        "source": source,
        "press": source,
        "category": str(row.get("category") or "").strip(),
        "summary": str(row.get("summary") or body).strip(),
        "facts": str(row.get("summary") or body).strip(),
        "content": body,
        "opinion": str(row.get("opinion") or "").strip(),
        "stance_type": str(row.get("stance_type") or "중립").strip(),
        "url": str(row.get("url") or "").strip(),
        "published_at": str(row.get("published_at") or "").strip(),
    }


def fetch_from_custom_db(
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 20,
    **_: Any,
) -> List[Dict[str, Any]]:
    """외부 DB에서 조건에 맞는 데이터를 읽어 퀴즈용 문서 리스트로 반환합니다."""
    safe_limit = max(1, int(limit or 20))
    rows: List[Dict[str, Any]] = []

    # TODO: 외부 DB 연결 및 조회 로직 구현 (keyword, category 필터링)

    docs: List[Dict[str, Any]] = []
    for r in rows[:safe_limit]:
        if isinstance(r, dict):
            doc = _to_quiz_doc(r)
            if doc["title"] or doc["content"] or doc["summary"]:
                docs.append(doc)
    return docs
```

### 4.3 `configure_quiz_mcp_runtime` / `documents` 연동 예시

```python
from QUIZ.mcp.quiz_mcp_server import (
    configure_quiz_mcp_runtime,
    generate_quiz_from_sources_tool,
)

# 1) 키워드 기반 자동 조회 시 커스텀 DB 페처 주입
configure_quiz_mcp_runtime(
    articles_fetch_fn=lambda query, limit: fetch_from_custom_db(
        keyword=query,
        limit=limit,
    )
)

# 2) 조회 결과를 documents로 직접 전달해 출제
docs = fetch_from_custom_db(keyword="데이터베이스", category="전공", limit=5)
result = generate_quiz_from_sources_tool(
    user_text="제공된 자료를 바탕으로 서술형 1문제 만들어줘",
    topic="custom_db_topic",
    documents=docs,
    source_name="custom_db",
    limit=len(docs) or 1,
)
```