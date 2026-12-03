from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class QuizSourceProvider(Protocol):
    """QUIZ Core가 외부 데이터 소스(뉴스 RAG, 로컬 문서, DB, API 등)와 통신하는 표준 인터페이스."""

    source_name: str

    def fetch(
        self,
        *,
        keyword: Optional[str] = None,
        query_text: str = "",
        limit: int = 4,
        excluded_urls: Optional[set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """퀴즈 출제용 표준 문서 목록(title, source, category, url, pub_dt, facts, opinion, summary, content)을 반환합니다."""
        ...


def normalize_source_document(
    item: Any,
    *,
    default_source: str = "external_source",
    default_category: str = "일반",
    idx: int = 0,
) -> Optional[Dict[str, Any]]:
    """임의의 문자열/딕셔너리 데이터를 QUIZ Core 표준 문서 스키마로 정규화합니다."""
    if isinstance(item, str):
        text = item.strip()
        if not text:
            return None
        doc_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        first_line = text.splitlines()[0].strip()[:40]
        return {
            "id": f"doc_{idx}_{doc_hash}",
            "title": first_line or f"자료_{idx + 1}",
            "source": default_source,
            "category": default_category,
            "url": f"source://{default_source}/{doc_hash}",
            "pub_dt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "facts": text,
            "opinion": "",
            "summary": text[:500],
            "content": text,
        }

    if not isinstance(item, dict):
        return None

    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    raw_body = (
        item.get("content")
        or item.get("text")
        or item.get("body")
        or item.get("facts")
        or item.get("summary")
        or item.get("passage")
        or ""
    )
    if isinstance(raw_body, (list, dict)):
        raw_body = json.dumps(raw_body, ensure_ascii=False)
    text = str(raw_body or "").strip()
    if not text:
        return None

    title = str(
        item.get("title")
        or item.get("name")
        or item.get("heading")
        or f"자료_{idx + 1}"
    ).strip()
    source_name = str(
        item.get("source") or item.get("press") or item.get("origin") or default_source
    ).strip()
    category_name = str(
        item.get("category") or item.get("topic") or default_category
    ).strip()
    doc_hash = hashlib.sha1(f"{title}|{text}".encode("utf-8")).hexdigest()[:12]

    url_val = str(
        item.get("url")
        or item.get("link")
        or item.get("source_url")
        or item.get("article_url")
        or meta.get("url")
        or meta.get("link")
        or f"source://{source_name}/{doc_hash}"
    ).strip()

    facts_val = item.get("facts")
    facts_str = (
        "\n".join(str(x).strip() for x in facts_val if str(x).strip())
        if isinstance(facts_val, list)
        else str(facts_val or text).strip()
    )

    opinion_val = item.get("opinion")
    opinion_str = (
        "\n".join(str(x).strip() for x in opinion_val if str(x).strip())
        if isinstance(opinion_val, list)
        else str(opinion_val or "").strip()
    )

    return {
        "id": str(item.get("id") or item.get("doc_id") or f"doc_{idx}_{doc_hash}"),
        "title": title,
        "source": source_name,
        "category": category_name,
        "url": url_val,
        "pub_dt": str(
            item.get("pub_dt")
            or item.get("published_at")
            or datetime.now(timezone.utc).isoformat(timespec="seconds")
        ),
        "facts": facts_str,
        "opinion": opinion_str,
        "summary": str(item.get("summary") or text[:500]).strip(),
        "content": text,
    }


class CallableQuizSourceProvider:
    """기존 조회 함수(예: 뉴스 RAG fetcher, 외부 API 호출 함수)를 QuizSourceProvider로 감싸는 어댑터."""

    def __init__(
        self,
        source_name: str,
        fetch_fn: Callable[..., List[Dict[str, Any]]],
    ) -> None:
        self.source_name = source_name
        self._fetch_fn = fetch_fn

    def fetch(
        self,
        *,
        keyword: Optional[str] = None,
        query_text: str = "",
        limit: int = 4,
        excluded_urls: Optional[set[str]] = None,
    ) -> List[Dict[str, Any]]:
        try:
            raw_items = self._fetch_fn(
                keyword=keyword,
                query_text=query_text,
                limit=limit,
                excluded_urls=excluded_urls,
            )
        except TypeError:
            raw_items = self._fetch_fn(keyword, limit, query_text)

        out: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_items or []):
            norm = normalize_source_document(
                item,
                default_source=self.source_name,
                default_category=keyword or "일반",
                idx=idx,
            )
            if norm is None:
                continue
            if excluded_urls and norm.get("url") in excluded_urls:
                continue
            out.append(norm)
        return out[:limit]


_SOURCE_REGISTRY: Dict[str, QuizSourceProvider] = {}
_ACTIVE_SOURCE_NAME: str = "default"


def register_quiz_source(
    provider: QuizSourceProvider,
    *,
    set_active: bool = True,
) -> None:
    """QUIZ Core에 데이터 소스 프로바이더를 등록합니다."""
    _SOURCE_REGISTRY[provider.source_name] = provider
    if set_active:
        global _ACTIVE_SOURCE_NAME
        _ACTIVE_SOURCE_NAME = provider.source_name


def set_active_quiz_source(source_name: str) -> bool:
    if source_name not in _SOURCE_REGISTRY:
        return False
    global _ACTIVE_SOURCE_NAME
    _ACTIVE_SOURCE_NAME = source_name
    return True


def get_active_quiz_source(
    source_name: Optional[str] = None,
) -> Optional[QuizSourceProvider]:
    target = (source_name or _ACTIVE_SOURCE_NAME or "").strip()
    if target and target in _SOURCE_REGISTRY:
        return _SOURCE_REGISTRY[target]
    if _SOURCE_REGISTRY:
        return next(iter(_SOURCE_REGISTRY.values()))
    return None


def list_registered_quiz_sources() -> List[str]:
    return list(_SOURCE_REGISTRY.keys())