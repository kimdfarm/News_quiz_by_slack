# Slack Quiz News Fetcher & 다른 DB 연동 가이드

이 문서는 `slack\quiz_mcp\quiz_news_fetcher.py` 구현 코드, 퀴즈 엔진 및 Slack 봇 연결 방법, 그리고 향후 다른 DB/데이터 소스를 퀴즈에 연결할 때 참고할 Claude Code / 개발자 가이드를 정리한 파일입니다.

---

## 1. 아키텍처 요약

- **Core News MCP(`news_mcp_server.py`) 비침범**: 뉴스 저장소/RSS/스케줄 Core MCP는 그대로 유지하고, 퀴즈 출제용 뉴스 조회 로직은 `slack\quiz_mcp\quiz_news_fetcher.py`에 분리합니다.
- **다단계 조회 폴백**:
  1. 이슈·관점 데이터(`load_issues_with_perspectives`)를 우선 조회해 관점(`opinion`, `stance_type`)과 요약 정보를 확보합니다.
  2. 개수가 모자라면 저장된 뉴스 기사(`fetch_recent_news`)로 보충합니다.
  3. 필터 조건으로 결과가 없을 때 전체 최근 기사에서 폴백 조회합니다.
- **진입점 연결**:
  - `slack\quiz_mcp\quiz_news_fetcher.py` 안에 `patch_quiz_engine_fetcher()`를 제공해 `QUIZ.quiz_engine.generate_and_save_quiz_with_graph`가 기사를 조회할 때 빈 결과/예외 발생 시 `get_recent_news_for_quiz`로 폴백하도록 연결합니다.
  - 퀴즈 생성 시점(핸들러 내부) 또는 `slack_quiz_mcp_server.py` / `slack_llm_bot.py` 경로에서 연결해 사용할 수 있습니다.

---

## 2. `slack\quiz_mcp\quiz_news_fetcher.py` 코드

```python
from functools import wraps
import random
from typing import Any, Callable, Dict, List, Optional

from NEWS.core.storage_backend import _resolve_sqlite_path, fetch_recent_news
from NEWS.crawler.server_reader import load_issues_with_perspectives


def _normalize_quiz_article_item(
    item: Dict[str, Any],
    fallback_category: Optional[str] = None,
) -> Dict[str, Any]:
    title = str(item.get("title") or "").strip()
    source = str(item.get("source") or item.get("press") or "언론").strip()
    category = str(item.get("category") or fallback_category or "").strip()
    summary = str(
        item.get("summary") or item.get("facts") or item.get("content") or ""
    ).strip()
    opinion = str(item.get("opinion") or item.get("stance_summary") or "").strip()
    stance_type = str(item.get("stance_type") or "중립").strip()
    url = str(item.get("url") or item.get("link") or "").strip()
    published_at = str(item.get("published_at") or "").strip()

    return {
        "title": title,
        "source": source,
        "press": source,
        "category": category,
        "summary": summary,
        "facts": summary,
        "content": str(item.get("content") or summary).strip(),
        "opinion": opinion,
        "stance_type": stance_type,
        "url": url,
        "published_at": published_at,
    }


def get_recent_news_for_quiz(
    keyword: Optional[str] = None,
    category: Optional[str] = None,
    source: Optional[str] = None,
    days: Optional[int] = None,
    limit: int = 20,
    storage_backend: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    **_: Any,
) -> List[Dict[str, Any]]:
    """퀴즈 생성 엔진에서 사용할 최근 뉴스 기사 목록을 조회합니다."""
    safe_limit = max(1, int(limit or 20))
    kw = (str(keyword).strip() if keyword else "") or None
    cat = (str(category).strip() if category else "") or None
    src = (str(source).strip() if source else "") or None
    resolved_sqlite = sqlite_path or _resolve_sqlite_path(None)

    articles: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _append_normalized(raw_items: Any) -> None:
        if not isinstance(raw_items, list):
            return
        for row in raw_items:
            if not isinstance(row, dict):
                continue
            norm = _normalize_quiz_article_item(row, fallback_category=cat)
            if not norm["title"] and not norm["summary"] and not norm["opinion"]:
                continue
            dedup_key = norm["url"] or f"{norm['source']}::{norm['title']}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            articles.append(norm)
            if len(articles) >= safe_limit:
                break

    # 1차: 이슈·관점 구조 데이터 조회
    try:
        issues = load_issues_with_perspectives(
            limit=safe_limit,
            db_path=resolved_sqlite,
            storage_backend=storage_backend,
            category=cat,
            keyword=kw,
            source=src,
            days=days,
            include_raw_content=True,
        )
        for issue in issues or []:
            if not isinstance(issue, dict):
                continue
            issue_title = str(
                issue.get("title") or issue.get("issue_title") or ""
            ).strip()
            issue_summary = str(
                issue.get("summary") or issue.get("issue_summary") or ""
            ).strip()
            issue_cat = str(issue.get("category") or cat or "").strip()
            perspectives = issue.get("perspectives") or []

            if isinstance(perspectives, list) and perspectives:
                for p in perspectives:
                    if not isinstance(p, dict):
                        continue
                    _append_normalized({
                        "title": p.get("title") or issue_title,
                        "source": p.get("source") or p.get("press"),
                        "category": p.get("category") or issue_cat,
                        "summary": p.get("summary") or issue_summary,
                        "content": (
                            p.get("content")
                            or p.get("raw_content")
                            or p.get("summary")
                            or issue_summary
                        ),
                        "opinion": (
                            p.get("opinion")
                            or p.get("stance_summary")
                            or p.get("summary")
                            or ""
                        ),
                        "stance_type": p.get("stance_type") or p.get("stance") or "중립",
                        "url": p.get("url") or p.get("link") or issue.get("url") or "",
                        "published_at": (
                            p.get("published_at") or issue.get("published_at") or ""
                        ),
                    })
                    if len(articles) >= safe_limit:
                        break
            else:
                _append_normalized({
                    "title": issue_title,
                    "source": issue.get("source") or "언론",
                    "category": issue_cat,
                    "summary": issue_summary,
                    "content": issue_summary,
                    "opinion": "",
                    "stance_type": "중립",
                    "url": issue.get("url") or issue.get("link") or "",
                    "published_at": issue.get("published_at") or "",
                })
            if len(articles) >= safe_limit:
                break
    except Exception:
        pass

    # 2차: 저장된 뉴스 기사 조회로 보충
    if len(articles) < safe_limit:
        try:
            stored_res = fetch_recent_news(
                category=cat,
                limit=safe_limit,
                days=days,
                keyword=kw,
                source=src,
                include_raw_content=True,
                include_uncompleted=True,
                storage_backend=storage_backend,
                sqlite_path=resolved_sqlite,
            )
            rows = (
                stored_res
                if isinstance(stored_res, list)
                else (stored_res or {}).get("articles")
                or (stored_res or {}).get("items")
                or (stored_res or {}).get("news")
                or []
            )
            _append_normalized(rows)
        except Exception:
            pass

    # 3차: 필터 조건에 매칭된 기사가 없을 때 전체 최근 기사 폴백
    if not articles and (kw or cat):
        try:
            fallback_res = fetch_recent_news(
                category=None,
                limit=safe_limit,
                days=days,
                keyword=None,
                source=src,
                include_raw_content=True,
                include_uncompleted=True,
                storage_backend=storage_backend,
                sqlite_path=resolved_sqlite,
            )
            rows = (
                fallback_res
                if isinstance(fallback_res, list)
                else (fallback_res or {}).get("articles")
                or (fallback_res or {}).get("items")
                or (fallback_res or {}).get("news")
                or []
            )
            _append_normalized(rows)
        except Exception:
            pass

    return articles[:safe_limit]


def wrap_fetch_articles_fn(
    fetch_articles_fn: Optional[Callable[..., List[Dict[str, Any]]]],
    default_category: Optional[str] = None,
) -> Callable[[Optional[str], int], List[Dict[str, Any]]]:
    """기존 fetch_articles_fn을 감싸고 실패/빈 결과 시 get_recent_news_for_quiz로 폴백합니다."""

    def _wrapped(query: Optional[str], fetch_limit: int) -> List[Dict[str, Any]]:
        articles: List[Dict[str, Any]] = []
        if callable(fetch_articles_fn):
            try:
                res = fetch_articles_fn(query, fetch_limit)
                if isinstance(res, list):
                    articles = res
            except Exception:
                articles = []

        if not articles:
            articles = get_recent_news_for_quiz(
                keyword=query,
                category=default_category,
                limit=fetch_limit,
            )

        shuffled = list(articles or [])
        random.shuffle(shuffled)
        return shuffled

    return _wrapped


def patch_quiz_engine_fetcher() -> bool:
    """QUIZ.quiz_engine.generate_and_save_quiz_with_graph에 뉴스 조회 폴백을 연결합니다."""
    try:
        import QUIZ.quiz_engine as quiz_engine_mod
    except Exception:
        return False

    orig_fn = getattr(quiz_engine_mod, "generate_and_save_quiz_with_graph", None)
    if not callable(orig_fn) or getattr(orig_fn, "_quiz_news_fetcher_patched", False):
        return bool(getattr(orig_fn, "_quiz_news_fetcher_patched", False))

    @wraps(orig_fn)
    def _patched_generate_and_save_quiz_with_graph(
        user_text: str,
        fetch_articles_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        wrapped_fetcher = wrap_fetch_articles_fn(fetch_articles_fn)
        return orig_fn(
            user_text,
            wrapped_fetcher,
            *args,
            **kwargs,
        )

    setattr(_patched_generate_and_save_quiz_with_graph, "_quiz_news_fetcher_patched", True)
    quiz_engine_mod.generate_and_save_quiz_with_graph = (
        _patched_generate_and_save_quiz_with_graph
    )
    return True
```

---

## 3. `slack_quiz_mcp_server.py` 및 Slack LLM 봇 연결

### 3.1 퀴즈 생성 시점에만 연결하는 패턴

```python
from slack.quiz_mcp.quiz_news_fetcher import (
    get_recent_news_for_quiz,
    patch_quiz_engine_fetcher,
)


def run_quiz_generation_with_news_fetcher(*args, **kwargs):
    # 퀴즈를 생성할 때만 엔진 연결을 보장합니다.
    patch_quiz_engine_fetcher()
    ...
```

### 3.2 `slack_llm_bot.py`에서 `mcp_tools` 속성 보완

```python
from slack.quiz_mcp.quiz_news_fetcher import get_recent_news_for_quiz

if mcp_tools is not None and not hasattr(mcp_tools, "get_recent_news_for_quiz"):
    setattr(mcp_tools, "get_recent_news_for_quiz", get_recent_news_for_quiz)
```

---

## 4. 다른 DB / 데이터 소스로 확장하기 (Claude Code & 개발자 가이드)

### 4.1 기본 원칙
1. **코어(`QUIZ/`) 침범 최소화**: 특정 외부 DB 쿼리나 접속 코드를 `QUIZ/quiz_engine.py` 또는 `QUIZ/mcp/quiz_mcp_server.py`에 직접 넣지 않고 별도 `*_fetcher.py` 모듈로 분리합니다.
2. **공통 문서 스키마 유지**: 외부 DB 레코드를 아래 딕셔너리 형태로 정규화해 넘깁니다.
   - `title`, `summary`, `facts`, `content`, `opinion`, `stance_type`, `source`, `press`, `category`, `url`, `published_at`
3. **연결 방식 선택**:
   - **런타임 주입(`configure_quiz_mcp_runtime`)**: 키워드/주제 기반 자동 조회 시 커스텀 DB 조회 함수를 `articles_fetch_fn`으로 주입합니다.
   - **직접 전달(`documents` / `texts`)**: 조회한 레코드를 `documents`로 변환해 `generate_quiz_from_sources_tool`에 직접 전달합니다.
   - **RAG 색인 후 출제(`index_external_documents_tool` / `rag_namespace`)**: 외부 데이터를 네임스페이스별로 미리 색인한 뒤 퀴즈를 생성합니다.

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