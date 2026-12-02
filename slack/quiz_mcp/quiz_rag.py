from __future__ import annotations

import json
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional

from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH, get_active_storage_backend
from QUIZ.hybrid_rag_store import (
    FAISSHybridRAGStore,
    PostgresHybridRAGStore,
    _article_doc_key,
    decide_index_sync_timing_with_llm,
)
from slack.quiz_mcp.quiz_common import (
    _PROJECT_DIR,
    _ROOT_DIR,
    collect_used_urls_from_project,
    get_mcp_tools_fallback,
    llm_for_quiz_graph,
    normalize_article_url,
)
def _parse_bundle_payload(payload: Any, list_key: str = "articles") -> Dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        return {list_key: payload}
    if isinstance(payload, (str, bytes, bytearray)) and payload:
        return json.loads(payload)
    return {}

def get_quiz_rag_faiss_dir() -> str:
    """FAISS 벡터 인덱스가 저장될 로컬 디렉터리 경로(기본: cookie/faiss_quiz_rag)를 반환합니다."""
    env_path = (
        os.getenv("QUIZ_RAG_FAISS_DIR") or os.getenv("QUIZ_RAG_SQLITE_PATH") or ""
    ).strip()
    if env_path:
        p = Path(env_path)
        if p.suffix:
            p = p.parent / "faiss_quiz_rag"
        return str(p if p.is_absolute() else (_ROOT_DIR / p))
    return str(_ROOT_DIR / "cookie" / "faiss_quiz_rag")


get_quiz_rag_sqlite_path = get_quiz_rag_faiss_dir


def read_storage_mode() -> str:
    """storage_mode_state.json의 storage_mode 값을 최우선으로 읽습니다."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(base_dir, "storage_mode_state.json"),
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "storage_mode_state.json"
        ),
        os.path.join(os.getcwd(), "storage_mode_state.json"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                mode = str((data or {}).get("storage_mode") or "").strip().lower()
                if mode:
                    return mode
            except Exception as e:
                print(f"[storage_mode_state.json 읽기 실패 ({path})]: {e}")

    try:
        return str(get_active_storage_backend() or "sqlite").strip().lower()
    except Exception:
        return "sqlite"


def _filter_unused_articles(
    articles: List[Dict[str, Any]],
    excluded_urls: set[str],
) -> List[Dict[str, Any]]:
    if not excluded_urls:
        return articles

    filtered: List[Dict[str, Any]] = []
    for art in articles or []:
        if not isinstance(art, dict):
            continue
        norm_art = normalize_article_url(art)
        art_url = str(norm_art.get("url") or "").strip()
        if art_url and art_url in excluded_urls:
            continue
        filtered.append(norm_art)
    return filtered


def _select_varied_articles(
    candidates: List[Dict[str, Any]],
    limit: int,
) -> List[Dict[str, Any]]:
    """상위 후보 풀에서 매번 다른 조합의 기사가 선택되도록 무작위성을 부여합니다."""
    if not candidates:
        return []
    norm_list = [normalize_article_url(a) for a in candidates if isinstance(a, dict)]
    if len(norm_list) <= limit:
        shuffled = list(norm_list)
        random.shuffle(shuffled)
        return shuffled

    pool_size = min(len(norm_list), max(limit * 3, 12))
    broad_pool = list(norm_list[:pool_size])
    random.shuffle(broad_pool)
    return broad_pool[:limit]


def fetch_articles_for_quiz(
    keyword: Optional[str],
    limit: int,
    mcp_tools: Any,
    user_text: str = "",
) -> List[Dict[str, Any]]:
    """
    storage_mode_state.json에 따라:
    - Neon(PostgreSQL): pgvector + pgvectorscale + FTS
    - SQLite/로컬: 원본 뉴스는 news_store.sqlite에서 읽고, 벡터 인덱스는 FAISS(cookie/faiss_quiz_rag)에 저장·검색
    - 후보 풀에서 무작위성을 반영해 매번 비슷한 상위 기사만 반복되지 않도록 반환합니다.
    """
    mode = read_storage_mode()
    used_urls = collect_used_urls_from_project(_PROJECT_DIR)
    top_k = max(limit * 6, 24)
    query_str = user_text or (keyword or "")

    if mode in ("postgres", "postgresql", "neon") and os.getenv("DATABASE_URL"):
        try:
            from database import get_db_connection

            store = PostgresHybridRAGStore()
            conn = get_db_connection()
            cur = conn.cursor()
            try:
                if store.ensure_schema(cur):
                    indexed_cnt, pending = store.get_status_and_pending(
                        cur, scan_limit=100
                    )
                    decision = decide_index_sync_timing_with_llm(
                        keyword=keyword,
                        user_text=query_str,
                        storage_mode="postgres(pgvector+pgvectorscale)",
                        indexed_count=indexed_cnt,
                        pending_articles=pending,
                        llm_call_fn=llm_for_quiz_graph,
                    )
                    if decision["action"] == "incremental_now" and pending:
                        store.upsert_articles(cur, pending)
                        conn.commit()
                    elif decision["action"] == "defer_sync":
                        print(f"[RAG 별도 동기화 권장 - Postgres]: {decision['reason']}")

                    hits = store.hybrid_search(
                        cur=cur,
                        query_text=query_str,
                        keyword=keyword,
                        top_k=top_k,
                    )
                    if hits:
                        norm_hits = [normalize_article_url(h) for h in hits]
                        unused_hits = _filter_unused_articles(norm_hits, used_urls)
                        chosen_pool = unused_hits if unused_hits else norm_hits
                        return _select_varied_articles(chosen_pool, limit)
            finally:
                cur.close()
                conn.close()
        except Exception as e:
            print(f"[Quiz Postgres 하이브리드 RAG 실패, 로컬 FAISS로 폴백]: {e}")

    tools_mod = get_mcp_tools_fallback(mcp_tools)
    raw_res = (
        tools_mod.get_recent_news_for_quiz(
            category="전체",
            limit=120,
            sqlite_path=DEFAULT_SQLITE_PATH,
        )
        if tools_mod is not None
        else "{}"
    )
    bundle = _parse_bundle_payload(raw_res, list_key="recent_articles")
    recent_articles = [normalize_article_url(a) for a in (bundle.get("articles") or [])]

    if keyword and keyword.strip() and tools_mod is not None:
        cat_res = tools_mod.get_recent_news_for_quiz(
            category=keyword,
            limit=60,
            sqlite_path=DEFAULT_SQLITE_PATH,
        )
        cat_bundle = _parse_bundle_payload(cat_res, list_key="articles")
        seen_keys = {_article_doc_key(a) for a in recent_articles}
        for raw_art in cat_bundle.get("articles") or []:
            art = normalize_article_url(raw_art)
            dk = _article_doc_key(art)
            if dk not in seen_keys:
                recent_articles.append(art)
                seen_keys.add(dk)

    faiss_dir = get_quiz_rag_faiss_dir()
    store = FAISSHybridRAGStore(index_dir=faiss_dir)
    store.ensure_schema()
    existing_keys = store.get_indexed_keys()
    pending = [
        a for a in recent_articles if _article_doc_key(a) not in existing_keys
    ]

    idx_label = "faiss+kw" if store._faiss_available else "numpy+kw"
    if len(existing_keys) == 0 and pending:
        store.upsert_articles(pending)
        pending = []
    elif pending:
        decision = decide_index_sync_timing_with_llm(
            keyword=keyword,
            user_text=query_str,
            storage_mode=f"local({Path(faiss_dir).name}:{idx_label})",
            indexed_count=len(existing_keys),
            pending_articles=pending,
            llm_call_fn=llm_for_quiz_graph,
        )
        if decision.get("action") == "incremental_now":
            store.upsert_articles(pending)
            pending = []
        elif decision.get("action") == "defer_sync":
            print(f"[RAG 별도 동기화 권장 - FAISS]: {decision.get('reason')}")

    hits = store.hybrid_search(
        query_text=query_str,
        keyword=keyword,
        top_k=top_k,
    )

    if not hits and pending:
        store.upsert_articles(pending)
        hits = store.hybrid_search(
            query_text=query_str,
            keyword=keyword,
            top_k=top_k,
        )

    url_by_key = {
        _article_doc_key(a): a.get("url")
        for a in recent_articles
        if a.get("url")
    }
    enriched_hits: List[Dict[str, Any]] = []
    for h in hits or []:
        nh = normalize_article_url(h)
        if not nh.get("url"):
            dk = _article_doc_key(nh)
            if dk in url_by_key:
                nh = dict(nh)
                nh["url"] = url_by_key[dk]
        enriched_hits.append(nh)

    candidates = enriched_hits or recent_articles
    unused_candidates = _filter_unused_articles(candidates, used_urls)
    final_pool = unused_candidates if unused_candidates else candidates
    return _select_varied_articles(final_pool, limit)