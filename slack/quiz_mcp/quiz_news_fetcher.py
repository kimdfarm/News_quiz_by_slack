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
        import QUIZ.engine.quiz_engine_main as quiz_engine_mod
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