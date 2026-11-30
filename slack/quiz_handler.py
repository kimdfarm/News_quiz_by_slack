from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
import urllib.request

from langchain_core.messages import HumanMessage

from QUIZ.hybrid_rag_store import (
    DEFAULT_COOKIE_RAG_FAISS_DIR,
    FAISSHybridRAGStore,
    PostgresHybridRAGStore,
    _article_doc_key,
    decide_index_sync_timing_with_llm,
    sync_rag_index_standalone,
)
from QUIZ.quiz_engine import (
    build_quiz_slack_blocks,
    format_quiz_for_slack,
    generate_and_save_quiz_with_graph,
    regenerate_quiz_from_record,
)
from QUIZ.quiz_json_dbms import QuizProjectDBMS
from QUIZ.quiz_semantic_classifier import is_rebuttal_semantic
from QUIZ.types import get_quiz_type_spec
from slack.llm_router import (
    clean_str_arg,
    extract_json,
    invoke_llm_with_fallback,
    resolve_positive_int_with_llm,
    resolve_quiz_keyword_with_llm,
    unwrap_tool_args,
)
from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH, get_active_storage_backend

_ROOT_DIR = Path(__file__).resolve().parent.parent
_PROJECT_DIR = str(_ROOT_DIR / "PROJECT")
quiz_dbms = QuizProjectDBMS(base_dir=_PROJECT_DIR)

_RECENT_SUBMISSIONS: Dict[str, float] = {}
_DEDUP_WINDOW_SEC = 5.0

_RECENT_QUIZ_GEN: Dict[str, float] = {}
_QUIZ_GEN_DEDUP_SEC = 25.0
_QUIZ_GEN_LOCK = threading.Lock()


def _get_mcp_tools_fallback(mcp_tools: Any) -> Any:
    if mcp_tools is not None:
        return mcp_tools
    import importlib.util

    server_path = _ROOT_DIR / "mcp" / "news_mcp_server.py"
    if not server_path.is_file():
        server_path = _ROOT_DIR / "news_mcp_server.py"
    if not server_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("news_mcp_server", str(server_path))
    if not spec or not spec.loader:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_duplicate_submission(dedup_key: str) -> bool:
    """짧은 시간 내 동일 제출이 중복 수신되는 것을 막습니다."""
    now = time.monotonic()
    expired = [
        k for k, ts in _RECENT_SUBMISSIONS.items() if now - ts > _DEDUP_WINDOW_SEC
    ]
    for k in expired:
        _RECENT_SUBMISSIONS.pop(k, None)

    if dedup_key in _RECENT_SUBMISSIONS:
        return True
    _RECENT_SUBMISSIONS[dedup_key] = now
    return False


def _is_duplicate_quiz_generation(dedup_key: str) -> bool:
    """Slack 이벤트 재전송 및 연타로 인한 퀴즈 중복 생성을 스레드 안전하게 차단합니다."""
    with _QUIZ_GEN_LOCK:
        now = time.monotonic()
        expired = [
            k for k, ts in _RECENT_QUIZ_GEN.items() if now - ts > _QUIZ_GEN_DEDUP_SEC
        ]
        for k in expired:
            _RECENT_QUIZ_GEN.pop(k, None)

        if dedup_key in _RECENT_QUIZ_GEN:
            return True
        _RECENT_QUIZ_GEN[dedup_key] = now
        return False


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


def _parse_n_m(user_text: str) -> Tuple[int, int]:
    csat_spec = get_quiz_type_spec("csat_passage_set")
    parser = csat_spec.get("parse_n_m")
    if callable(parser):
        return parser(user_text, default_n=5, default_m=1)
    return 5, 1


def _llm_for_quiz_graph(prompt: str, max_tokens: int) -> Optional[str]:
    prefer_local = (
        os.getenv("QUIZ_LLM_PROVIDER") or ""
    ).strip().lower() == "ollama"
    return invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.45,
        max_tokens=max(3200, int(max_tokens or 3200)),
        prefer_local=prefer_local,
    )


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


def _normalize_article_url(art: Dict[str, Any]) -> Dict[str, Any]:
    """기사 객체의 여러 URL 후보 키를 최상위 'url' 필드로 정규화합니다."""
    if not isinstance(art, dict):
        return art
    meta = art.get("metadata") if isinstance(art.get("metadata"), dict) else {}
    url_val = (
        art.get("url")
        or art.get("link")
        or art.get("source_url")
        or art.get("article_url")
        or meta.get("url")
        or meta.get("link")
        or ""
    )
    clean_url = str(url_val).strip()
    if clean_url and art.get("url") != clean_url:
        copied = dict(art)
        copied["url"] = clean_url
        return copied
    return art


def _extract_urls_from_record(rec: Dict[str, Any]) -> List[str]:
    """퀴즈 레코드 1건에 포함된 모든 출처 URL을 순서 유지 및 중복 제거하여 반환합니다."""
    urls: List[str] = []
    if not isinstance(rec, dict):
        return urls

    def _add(raw_u: Any) -> None:
        u = str(raw_u or "").strip()
        if u and u not in urls:
            urls.append(u)

    for key in ("source_urls", "used_urls", "urls"):
        val = rec.get(key)
        if isinstance(val, list):
            for item in val:
                _add(item)

    for key in ("url", "link", "source_url", "article_url"):
        _add(rec.get(key))

    excerpts = rec.get("source_excerpts")
    if isinstance(excerpts, list):
        for ex in excerpts:
            if isinstance(ex, dict):
                for k in ("url", "link", "source_url", "article_url"):
                    _add(ex.get(k))

    return urls


def collect_used_urls_from_project(project_dir: str = _PROJECT_DIR) -> set[str]:
    """PROJECT/ 폴더의 기존 퀴즈 JSON(최상위 source_urls + 각 레코드)에서 사용된 URL을 모두 모읍니다."""
    used_urls: set[str] = set()
    base = Path(project_dir)
    if not base.is_dir():
        return used_urls

    for fp in sorted(base.glob("*.json")):
        if (
            fp.name == "_index.json"
            or fp.name.startswith("bundle_")
            or fp.name.endswith(".tmp")
        ):
            continue
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        if isinstance(data, dict):
            top_urls = data.get("source_urls")
            if isinstance(top_urls, list):
                for u in top_urls:
                    u_clean = str(u or "").strip()
                    if u_clean:
                        used_urls.add(u_clean)

        recs = (
            data.get("records")
            if isinstance(data, dict) and isinstance(data.get("records"), list)
            else data.get("quizzes")
            if isinstance(data, dict) and isinstance(data.get("quizzes"), list)
            else data
            if isinstance(data, list)
            else []
        )
        for rec in recs:
            used_urls.update(_extract_urls_from_record(rec))

    return used_urls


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
        norm_art = _normalize_article_url(art)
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
    norm_list = [_normalize_article_url(a) for a in candidates if isinstance(a, dict)]
    if len(norm_list) <= limit:
        shuffled = list(norm_list)
        random.shuffle(shuffled)
        return shuffled

    # 상위권 후보 풀을 넓게 잡은 뒤 무작위로 섞어 매번 고정 TOP4만 반복되지 않게 합니다.
    pool_size = min(len(norm_list), max(limit * 3, 12))
    broad_pool = list(norm_list[:pool_size])
    random.shuffle(broad_pool)
    return broad_pool[:limit]


def _generate_passage_fitting_title_with_llm(
    rec: Dict[str, Any],
    fallback_topic: str,
) -> str:
    """지문(passage)과 문항 내용을 바탕으로 지문에 어울리는 고유 문제 이름을 생성합니다."""
    passage = str(rec.get("passage") or "").strip()
    q0 = (
        ((rec.get("questions") or [{}])[0])
        if isinstance(rec.get("questions"), list)
        else {}
    )
    stem = str(q0.get("stem") or "").strip()

    if not passage and not stem:
        return f"{fallback_topic}_독해_문제"

    prompt = (
        "제공된 지문과 문항을 읽고, 지문의 핵심 쟁점과 내용이 바로 드러나는 "
        "고유한 문제 이름(제목)을 하나 만들어 주세요.\n"
        "규칙:\n"
        "- 'AI 퀴즈', '문제 1', '제재성 문항' 같은 뭉뚱그린 이름 대신 지문 고유 주제가 드러나게 작성하세요.\n"
        "- 특수문자 없이 간결한 한국어 명사구로 8~28자 내외로 작성하세요.\n"
        "- 설명이나 따옴표 없이 제목 텍스트만 출력하세요.\n\n"
        f"참고 분야: {fallback_topic}\n"
        f"문항: {stem[:300]}\n"
        f"지문:\n{passage[:1500]}"
    )
    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.4,
        max_tokens=3200,
        prefer_local=True,
    )
    title_text = re.sub(r'^[\s"\'`]+|[\s"\'`]+$', "", (raw or "").strip())
    title_text = re.sub(r"\s+", " ", title_text)
    if title_text:
        return title_text[:50]
    return stem[:30].strip() or f"{fallback_topic}_문제"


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
                        llm_call_fn=_llm_for_quiz_graph,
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
                        norm_hits = [_normalize_article_url(h) for h in hits]
                        unused_hits = _filter_unused_articles(norm_hits, used_urls)
                        chosen_pool = unused_hits if unused_hits else norm_hits
                        return _select_varied_articles(chosen_pool, limit)
            finally:
                cur.close()
                conn.close()
        except Exception as e:
            print(f"[Quiz Postgres 하이브리드 RAG 실패, 로컬 FAISS로 폴백]: {e}")

    tools_mod = _get_mcp_tools_fallback(mcp_tools)
    raw_res = (
        tools_mod.get_recent_news_for_quiz(
            category="전체",
            limit=120,
            sqlite_path=DEFAULT_SQLITE_PATH,
        )
        if tools_mod is not None
        else "{}"
    )
    bundle = json.loads(raw_res) if raw_res else {}
    recent_articles = [_normalize_article_url(a) for a in (bundle.get("articles") or [])]

    if keyword and keyword.strip() and tools_mod is not None:
        cat_res = tools_mod.get_recent_news_for_quiz(
            category=keyword,
            limit=60,
            sqlite_path=DEFAULT_SQLITE_PATH,
        )
        cat_bundle = json.loads(cat_res) if cat_res else {}
        seen_keys = {_article_doc_key(a) for a in recent_articles}
        for raw_art in cat_bundle.get("articles") or []:
            art = _normalize_article_url(raw_art)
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
            llm_call_fn=_llm_for_quiz_graph,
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
        nh = _normalize_article_url(h)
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


def _extract_choice_numbers(user_answer: str, max_choices: int) -> List[int]:
    csat_spec = get_quiz_type_spec("csat_passage_set")
    extractor = csat_spec.get("extract_choice_numbers")
    if callable(extractor):
        return extractor(user_answer, max_choices=max_choices)

    circle_nums = csat_spec.get("circle_nums") or [
        "①",
        "②",
        "③",
        "④",
        "⑤",
        "⑥",
        "⑦",
        "⑧",
        "⑨",
        "⑩",
    ]
    limit_n = max(1, min(int(max_choices or len(circle_nums)), len(circle_nums)))
    s = (user_answer or "").strip()
    found: List[int] = []
    for idx, sym in enumerate(circle_nums[:limit_n], 1):
        if sym in s and idx not in found:
            found.append(idx)
    for m in re.finditer(r"(?:^|[^\d])([1-9]|10)(?:\s*번|[^\d]|$)", s):
        num = int(m.group(1))
        if 1 <= num <= limit_n and num not in found:
            found.append(num)
    return sorted(found)


def _generate_dynamic_mc_feedback(ctx: Dict[str, Any]) -> Optional[str]:
    """사용자가 고른 선지와 정답 선지를 대조해 매번 동적인 맞춤형 해설을 한국어로 생성합니다."""
    quiz_record: Dict[str, Any] = ctx.get("quiz_record") or {}
    q: Dict[str, Any] = ctx.get("question") or {}
    choices: List[str] = ctx.get("choices") or []
    chosen_indices: List[int] = ctx.get("chosen_indices") or []
    answer_indices: List[int] = ctx.get("answer_indices") or []
    is_correct: bool = bool(ctx.get("is_correct"))

    chosen_items = [
        choices[i - 1] for i in chosen_indices if 1 <= i <= len(choices)
    ]
    answer_items = [
        choices[i - 1] for i in answer_indices if 1 <= i <= len(choices)
    ]

    prompt = (
        "당신은 한국어 객관식 퀴즈 채점 피드백 작성자입니다. 반드시 한국어로만"
        " 답하세요.\n"
        "사용자가 실제로 선택한 선지와 정답 선지를 지문 및 기본 해설에 근거해"
        " 직접 대조하여, '당신이 선택한 ~는 ~한 이유 때문에 맞습니다/틀렸습니다'"
        " 형태로 간결하고 정확하게 작성하세요.\n"
        "'나머지 선택지는 ~' 같은 뭉뚱그린 표현은 쓰지 말고, 사용자가 고른"
        " 선택지의 구체적 내용과 정답 근거를 바로 연결하세요.\n\n"
        f"지문:\n{str(quiz_record.get('passage') or '')[:1400]}\n\n"
        f"문항: {q.get('stem') or ''}\n"
        f"전체 선택지: {json.dumps(choices, ensure_ascii=False)}\n"
        f"사용자가 선택한 선지: {json.dumps(chosen_items, ensure_ascii=False)}\n"
        f"정답 선지: {json.dumps(answer_items, ensure_ascii=False)}\n"
        f"정답 여부: {'정답' if is_correct else '오답'}\n"
        f"참고 해설: {q.get('explanation') or ''}\n\n"
        "한국어 피드백 텍스트만 2~4문장으로 출력하세요:"
    )
    resp = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.35,
        max_tokens=3200,
        prefer_local=False,
    )
    return (resp or "").strip() or None


def grade_multiple_choice_deterministic(
    quiz_record: Dict[str, Any],
    selected_indices: Optional[List[int]],
    raw_user_text: str,
    user_id: str,
) -> str:
    spec = get_quiz_type_spec(quiz_record.get("question_type") or "")
    csat_spec = get_quiz_type_spec("csat_passage_set")
    grader = (
        spec.get("grade_mc")
        if callable(spec.get("grade_mc"))
        else csat_spec.get("grade_mc")
    )
    if callable(grader):
        try:
            return grader(
                quiz_record=quiz_record,
                selected_indices=selected_indices,
                raw_user_text=raw_user_text,
                user_id=user_id,
                dynamic_feedback_fn=_generate_dynamic_mc_feedback,
            )
        except TypeError:
            return grader(
                quiz_record=quiz_record,
                selected_indices=selected_indices,
                raw_user_text=raw_user_text,
                user_id=user_id,
            )

    q = (quiz_record.get("questions") or [{}])[0]
    choices = q.get("choices") or []
    n_cnt = len(choices)
    raw_ans_indices = q.get("answer_indices")
    ans_indices = (
        sorted({int(x) for x in raw_ans_indices if 1 <= int(x) <= n_cnt})
        if isinstance(raw_ans_indices, list) and raw_ans_indices
        else ([1] if n_cnt >= 1 else [])
    )
    chosen_list = (
        sorted({int(x) for x in selected_indices if 1 <= int(x) <= n_cnt})
        if selected_indices is not None
        else _extract_choice_numbers(raw_user_text, max_choices=n_cnt)
    )
    is_correct = chosen_list == ans_indices
    chosen_labels = ", ".join(choices[i - 1] for i in chosen_list)
    ans_labels = ", ".join(choices[i - 1] for i in ans_indices)
    return (
        f"<@{user_id}> 님의 답: *{chosen_labels}* | "
        f"{'⭕ 정답입니다!' if is_correct else f'❌ 오답입니다. 정답: *{ans_labels}*'}"
    )


def _grade_thread_submission(
    quiz_record: Dict[str, Any], user_answer: str, user_id: str
) -> str:
    q = (quiz_record.get("questions") or [{}])[0]
    choices = q.get("choices") or []
    is_mc = bool(choices) and not bool(quiz_record.get("is_essay"))

    if is_mc:
        return grade_multiple_choice_deterministic(
            quiz_record=quiz_record,
            selected_indices=None,
            raw_user_text=user_answer,
            user_id=user_id,
        )

    ls_project = (quiz_record.get("langsmith") or {}).get("project_name")
    if ls_project:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = ls_project

    rubric = quiz_record.get("rubric") or []
    prompt = (
        "당신은 한국어 서술형 퀴즈 루브릭 채점관입니다. 반드시 한국어로"
        " JSON만 답하세요.\n"
        "중요 규칙: is_true가 false이면 reason에 절대 '정답입니다', '일치합니다'"
        " 같은 표현을 쓰지 마세요.\n"
        f"문항: {q.get('stem')}\n"
        f"모범 핵심 요지: {q.get('answer')}\n"
        f"채점 기준: {json.dumps(rubric, ensure_ascii=False)}\n"
        f"제출자(<@{user_id}>) 답안: {user_answer}\n\n"
        '출력 형식: {"is_true": true, "score_text": "기준 충족/미충족",'
        ' "reason": "판별 이유", "missing": []}'
    )
    raw = (
        invoke_llm_with_fallback(
            messages=[HumanMessage(content=prompt)],
            temperature=0.1,
            max_tokens=3200,
            prefer_local=False,
        )
        or ""
    )
    parsed = extract_json(raw)
    if not parsed:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        try:
            parsed = (
                json.loads(m.group(0))
                if m
                else {"is_true": False, "reason": raw.strip()}
            )
        except Exception:
            parsed = {"is_true": False, "reason": raw.strip()}

    verdict_label = (
        "참 (기준 충족)" if parsed.get("is_true") else "거짓 (기준 미충족)"
    )
    lines = [
        (
            f"<@{user_id}> 답안 판별: *{verdict_label}* "
            f"({parsed.get('score_text', '')})"
        ),
        f"• 근거: {parsed.get('reason', '')}",
    ]
    if parsed.get("missing"):
        lines.append(
            f"• 보완할 점: {', '.join(str(x) for x in parsed['missing'])}"
        )
    return "\n".join(lines)


def _format_requested_quiz_extras(
    quiz_record: Dict[str, Any], req_text: str
) -> Optional[str]:
    low = req_text.lower()
    want_rubric = any(
        k in low
        for k in (
            "채점 기준",
            "채점기준",
            "루브릭",
            "기준 보여",
            "기준 알려",
            "기준도",
        )
    )
    want_sources = any(
        k in low
        for k in (
            "참고 기사",
            "참고자료",
            "참고 자료",
            "기사 보여",
            "기사 알려",
            "출처",
            "링크",
            "원본",
            "참고도",
        )
    )

    if not want_rubric and not want_sources:
        return None

    parts: List[str] = []
    if want_sources:
        disp_limit = int(
            quiz_record.get("source_display_limit")
            or len(quiz_record.get("source_excerpts") or [])
            or 1
        )
        excerpts = (quiz_record.get("source_excerpts") or [])[:disp_limit]
        record_urls = _extract_urls_from_record(quiz_record)
        parts.append("*참고 기사 자료 및 원본 링크*")
        if excerpts:
            for idx, ex in enumerate(excerpts):
                u = str(ex.get("url") or "").strip() or (
                    record_urls[idx] if idx < len(record_urls) else ""
                )
                url_str = f"\n  └ 원본 링크: {u}" if u else ""
                parts.append(
                    f"• *{ex.get('source') or '기사'}*: {ex.get('summary') or ''}{url_str}"
                )
        elif record_urls:
            for u in record_urls[:disp_limit]:
                parts.append(f"• 원본 링크: {u}")
        else:
            parts.append("• 저장된 기사 발췌 및 원본 링크가 없습니다.")

    if want_rubric:
        rubric = quiz_record.get("rubric") or []
        parts.append("*채점 기준*")
        if rubric:
            for r in rubric:
                parts.append(f"• {r}")
        else:
            parts.append("• 등록된 채점 기준이 없습니다.")

    return "\n".join(parts)


def _build_quiz_evidence_json(quiz_record: Dict[str, Any]) -> Dict[str, Any]:
    """문제 JSON 레코드에서 반박/재해석 판단에 필요한 근거만 구조화합니다."""
    q_list = quiz_record.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    return {
        "quiz_id": quiz_record.get("quiz_id"),
        "topic": quiz_record.get("topic"),
        "question_type": quiz_record.get("question_type"),
        "is_essay": bool(quiz_record.get("is_essay")),
        "title": quiz_record.get("title"),
        "flow_outline": quiz_record.get("flow_outline") or "",
        "passage": quiz_record.get("passage") or "",
        "question": {
            "number": first_q.get("number", 1),
            "stem": first_q.get("stem") or "",
            "box_example": first_q.get("box_example"),
            "choices": first_q.get("choices") or [],
            "answer_indices": first_q.get("answer_indices") or [],
            "answer": first_q.get("answer") or "",
            "explanation": first_q.get("explanation") or "",
        },
        "rubric": quiz_record.get("rubric") or [],
        "source_excerpts": quiz_record.get("source_excerpts") or [],
        "source_urls": _extract_urls_from_record(quiz_record),
    }


def _record_rebuttal_trace_in_quiz(
    quiz_record: Dict[str, Any],
    user_id: str,
    user_message: str,
    reply_text: str,
    ls_project: str,
    run_id: str,
) -> None:
    """문제 JSON 레코드에도 반박 검토 및 LangSmith 추적 정보를 남깁니다."""
    logs = list(quiz_record.get("rebuttal_logs") or [])
    logs.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "user_message": user_message[:1000],
        "assistant_reply": reply_text[:1500],
        "langsmith_project": ls_project,
        "langsmith_run_id": run_id,
    })
    quiz_record["rebuttal_logs"] = logs[-20:]
    ls_meta = dict(quiz_record.get("langsmith") or {})
    ls_meta["project_name"] = ls_project
    ls_meta["last_rebuttal_run_id"] = run_id
    ls_meta["rebuttal_count"] = len(quiz_record["rebuttal_logs"])
    quiz_record["langsmith"] = ls_meta


def _is_rebuttal_or_followup(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if re.fullmatch(r"[①-⑩]|(?:[1-9]|10)\s*번?", t):
        return False
    is_reb, _, _ = is_rebuttal_semantic(t, threshold=0.42)
    return is_reb


def _answer_quiz_rebuttal_with_context(
    quiz_record: Dict[str, Any],
    user_message: str,
    user_id: str,
) -> str:
    topic = str(quiz_record.get("topic") or "general")
    quiz_id = str(quiz_record.get("quiz_id") or "")
    ls_project = (
        str((quiz_record.get("langsmith") or {}).get("project_name") or "").strip()
        or f"quiz-rebuttal-{topic}"
    )
    run_id = str(uuid.uuid4())

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = ls_project

    evidence_json = _build_quiz_evidence_json(quiz_record)
    prompt = (
        "당신은 한국어 퀴즈 출제자이자 비문학 논증 검토관입니다. 반드시"
        " 한국어로만 작성하세요.\n"
        "제공된 문제 JSON(지문, 문항, 선택지, 정답, 해설, 채점 기준, 기사 요약)만을"
        " 근거로 사용자의 반박이나 재질문을 논리적으로 분석하고 반박/재해석"
        " 응답을 작성하세요.\n\n"
        "판단 및 작성 규칙:\n"
        "1. [근거 대조] 사용자 주장이 지문/기사 요약/해설/채점 기준에 부합하는지,"
        " 아니면 지문에 없는 전제·확대해석·논점 일탈인지 먼저 구분하세요.\n"
        "2. [논리적 반박 또는 인정] 기존 정답·해설이 지문 근거상 타당하다면"
        " 반박의 허점을 짚어 논리적으로 방어하세요. 반대로 문항·해설·선지에"
        " 실제 모순이나 해석 여지가 있다면 억지로 우기지 말고 인정한 뒤"
        " 수정·보완 해석을 제시하세요.\n"
        "3. [형식] 감정적 표현 없이 핵심 판정 → 지문/JSON 근거 → 반박/재해석"
        " 결론 순으로 명료하게 작성하세요.\n\n"
        f"[문제 근거 JSON]\n{json.dumps(evidence_json, ensure_ascii=False)[:3800]}\n\n"
        f"[사용자(<@{user_id}>) 반박/질문]\n{user_message}"
    )

    invoke_kwargs: Dict[str, Any] = {
        "messages": [HumanMessage(content=prompt)],
        "temperature": 0.2,
        "max_tokens": 3200,
        "prefer_local": False,
    }
    try:
        reply = invoke_llm_with_fallback(
            **invoke_kwargs,
            config={
                "run_name": "quiz_rebuttal_review",
                "run_id": run_id,
                "tags": ["quiz_rebuttal", f"topic:{topic}", f"quiz:{quiz_id}"],
                "metadata": {
                    "quiz_id": quiz_id,
                    "topic": topic,
                    "user_id": user_id,
                    "langsmith_project": ls_project,
                    "rebuttal_text": user_message[:500],
                },
            },
        )
    except TypeError:
        reply = invoke_llm_with_fallback(**invoke_kwargs)

    final_reply = (
        reply
        or "제공된 지문과 문제 근거를 대조해 보았으나 추가 반박/해석 결과를"
        " 생성하지 못했습니다."
    ).strip()

    _record_rebuttal_trace_in_quiz(
        quiz_record=quiz_record,
        user_id=user_id,
        user_message=user_message,
        reply_text=final_reply,
        ls_project=ls_project,
        run_id=run_id,
    )
    _append_langsmith_event_to_record(
        quiz_record=quiz_record,
        event_type="rebuttal",
        user_id=user_id,
        user_input=user_message,
        assistant_output=final_reply,
        run_id=run_id,
    )

    return f"{final_reply}\n\n_🔎 LangSmith 추적: `{ls_project}` (`{run_id[:8]}`)_"


def try_handle_quiz_thread_reply(
    thread_ts: str, answer_text: str, user_id: str, say: Any
) -> bool:
    if not thread_ts or not answer_text:
        return False
    matched_quiz = quiz_dbms.get_by_thread(str(thread_ts))
    if not matched_quiz:
        return False

    extras_msg = _format_requested_quiz_extras(matched_quiz, answer_text)
    if extras_msg:
        say(text=extras_msg, thread_ts=thread_ts)
        return True

    dedup_key = (
        f"thread:{str(thread_ts)}:{user_id or 'unknown'}:{answer_text.strip()}"
    )
    if _is_duplicate_submission(dedup_key):
        return True

    if _is_rebuttal_or_followup(answer_text):
        rebuttal_msg = _answer_quiz_rebuttal_with_context(
            quiz_record=matched_quiz,
            user_message=answer_text,
            user_id=user_id or "unknown",
        )
        say(text=rebuttal_msg, thread_ts=thread_ts)
        return True

    run_id = str(uuid.uuid4())
    verdict_msg = _grade_thread_submission(
        quiz_record=matched_quiz,
        user_answer=answer_text,
        user_id=user_id or "unknown",
    )
    _append_langsmith_event_to_record(
        quiz_record=matched_quiz,
        event_type="feedback",
        user_id=user_id or "unknown",
        user_input=answer_text,
        assistant_output=verdict_msg,
        run_id=run_id,
    )
    say(text=verdict_msg, thread_ts=thread_ts)
    return True


def _sanitize_quiz_filename(title_text: Optional[str], fallback: str = "새_퀴즈") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", str(title_text or "")).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9가-힣_-]+", "_", cleaned).strip("_")
    return (cleaned[:60] if cleaned else fallback)


def _resolve_unique_topic_for_title(
    preferred_title: Optional[str],
    fallback_topic: str,
    existing_json_path: Optional[str] = None,
) -> str:
    base_stem = _sanitize_quiz_filename(preferred_title, fallback=fallback_topic)
    os.makedirs(_PROJECT_DIR, exist_ok=True)
    candidate_path = os.path.join(_PROJECT_DIR, f"{base_stem}.json")
    if not os.path.exists(candidate_path) or os.path.abspath(candidate_path) == os.path.abspath(existing_json_path or ""):
        return base_stem

    suffix_idx = 2
    while True:
        alt_stem = f"{base_stem}_{suffix_idx}"
        alt_path = os.path.join(_PROJECT_DIR, f"{alt_stem}.json")
        if not os.path.exists(alt_path):
            return alt_stem
        suffix_idx += 1


def _detect_regeneration_request(
    user_text: str, candidate_kw: Optional[str]
) -> Optional[Dict[str, Any]]:
    topics = quiz_dbms.list_topics()
    if not topics:
        return None

    topic_names = [str(t.get("topic") or "") for t in topics if t.get("topic")]
    prompt = (
        "사용자 요청이 기존 저장된 문제를 바탕으로 '변형/재탄생/다시 출제'하려는 재생성 요청인지,\n"
        "아니면 새로운 기사/주제 기반으로 '새 문제'를 만드는 요청인지 판별하세요.\n"
        "'중복되지 않은 새 문제', '다른 기사로 새로 만들어줘', '새로 출제'처럼 새 문제를 원하면 is_regen은 반드시 false입니다.\n"
        "반드시 JSON 객체 1개만 출력하세요.\n"
        '출력 형식: {"is_regen": false, "target_topic": null, "target_format": null}\n\n'
        f"현재 PROJECT 주제 목록: {json.dumps(topic_names, ensure_ascii=False)}\n"
        f"후보 키워드: {candidate_kw!r}\n"
        f"사용자 원문: {user_text!r}"
    )
    parsed = extract_json(
        invoke_llm_with_fallback(
            [HumanMessage(content=prompt)],
            temperature=0.0,
            max_tokens=3200,
            prefer_local=True,
        )
        or ""
    )
    if not parsed or not parsed.get("is_regen"):
        return None

    raw_topic = str(parsed.get("target_topic") or candidate_kw or "").strip()
    matched_topic = None
    if raw_topic:
        for t_name in topic_names:
            if (
                t_name.lower() == raw_topic.lower()
                or raw_topic.lower() in t_name.lower()
                or t_name.lower() in raw_topic.lower()
            ):
                matched_topic = t_name
                break
        if not matched_topic:
            matched_topic = raw_topic

    records = (
        quiz_dbms.select_quizzes(topic=matched_topic)
        if matched_topic
        else quiz_dbms.select_quizzes()
    )
    if not records:
        return None

    fmt = str(parsed.get("target_format") or "").strip().lower()
    if fmt not in ("essay", "multiple_choice"):
        fmt = None

    return {
        "source_quiz": records[-1],
        "target_format": fmt,
    }


def _attach_top_level_source_urls(
    json_file_path: str,
    new_urls: List[str],
    rec: Dict[str, Any],
) -> None:
    """저장된 PROJECT/<주제>.json 파일 최상위('records'와 같은 레벨)에 source_urls를 기록합니다."""
    if not json_file_path or not os.path.isfile(json_file_path):
        return

    with open(json_file_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        return

    existing_top = payload.get("source_urls")
    merged: List[str] = []
    if isinstance(existing_top, list):
        for u in existing_top:
            u_clean = str(u or "").strip()
            if u_clean and u_clean not in merged:
                merged.append(u_clean)

    for u in list(new_urls or []) + _extract_urls_from_record(rec):
        u_clean = str(u or "").strip()
        if u_clean and u_clean not in merged:
            merged.append(u_clean)

    payload["source_urls"] = merged

    tmp_path = f"{json_file_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as out_f:
        json.dump(payload, out_f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, json_file_path)


def _retitle_quiz_record_to_own_file(
    result: Dict[str, Any],
    default_topic: str,
) -> Dict[str, Any]:
    """생성된 문제에 출처 URL과 지문 기반 고유 제목을 부여하고 PROJECT/<제목>.json으로 분리 저장합니다."""
    rec = dict(result.get("quiz_record") or {})
    if not rec or result.get("aborted") or rec.get("aborted_no_articles"):
        return result

    articles = [_normalize_article_url(a) for a in (result.get("articles") or [])]
    article_urls: List[str] = []
    for art in articles:
        if isinstance(art, dict):
            u = str(art.get("url") or "").strip()
            if u and u not in article_urls:
                article_urls.append(u)

    existing_urls = _extract_urls_from_record(rec)
    merged_urls = list(dict.fromkeys(existing_urls + article_urls))
    rec["source_urls"] = merged_urls

    excerpts = rec.get("source_excerpts")
    if isinstance(excerpts, list):
        for idx, ex in enumerate(excerpts):
            if isinstance(ex, dict) and not ex.get("url") and idx < len(merged_urls):
                ex["url"] = merged_urls[idx]

    fitted_title = _generate_passage_fitting_title_with_llm(
        rec=rec,
        fallback_topic=default_topic,
    )
    rec["title"] = fitted_title

    old_saved_path = result.get("saved_path")
    new_topic_key = _resolve_unique_topic_for_title(
        preferred_title=fitted_title,
        fallback_topic=default_topic,
        existing_json_path=None,
    )
    rec["topic"] = new_topic_key

    ls_info = dict(rec.get("langsmith") or {})
    ls_meta = dict(ls_info.get("metadata") or {})
    ls_meta.update({
        "quiz_id": rec.get("quiz_id"),
        "title": fitted_title,
        "topic": new_topic_key,
        "langsmith_project": ls_info.get("project_name"),
    })
    ls_info["metadata"] = ls_meta
    rec["langsmith"] = ls_info

    saved_file = quiz_dbms.save_quiz(topic=new_topic_key, quiz_record=rec)
    _attach_top_level_source_urls(saved_file, merged_urls, rec)

    qid = str(rec.get("quiz_id") or "").strip()
    if (
        qid
        and old_saved_path
        and os.path.abspath(old_saved_path) != os.path.abspath(saved_file)
    ):
        try:
            quiz_dbms.delete_quiz(qid)
            saved_file = quiz_dbms.save_quiz(topic=new_topic_key, quiz_record=rec)
            _attach_top_level_source_urls(saved_file, merged_urls, rec)
        except Exception:
            pass

    updated_result = dict(result)
    updated_result["articles"] = articles
    updated_result["quiz_record"] = rec
    updated_result["saved_path"] = saved_file
    return updated_result


def _post_and_bind_thread(
    result: Dict[str, Any], event: Dict[str, Any], say: Any
) -> None:
    rec = result.get("quiz_record") or {}
    if result.get("aborted") or rec.get("aborted_no_articles"):
        warn_msg = (
            rec.get("rag_warning")
            or "수집한 RSS는 문제를 만들기 부족합니다. 다른 카테고리 혹은 뉴스"
            " 데이터를 더 가져오시오."
        )
        say(text=f"⚠️ {warn_msg}")
        return

    fallback_text = format_quiz_for_slack(
        result,
        articles=result.get("articles"),
        show_sources=False,
        show_rubric=False,
    )
    blocks = build_quiz_slack_blocks(result, show_sources=False, show_rubric=False)
    posted = say(text=fallback_text, blocks=blocks)
    posted_data = getattr(posted, "data", posted) if posted is not None else {}
    thread_ts = None
    if isinstance(posted_data, dict):
        thread_ts = posted_data.get("ts") or (posted_data.get("message") or {}).get(
            "ts"
        )
    if thread_ts:
        saved_file = quiz_dbms.save_quiz(
            topic=rec["topic"],
            quiz_record=rec,
            thread_ts=str(thread_ts),
            channel_id=event.get("channel"),
        )
        _attach_top_level_source_urls(
            saved_file,
            list(rec.get("source_urls") or []),
            rec,
        )


def handle_quiz_generate(
    event: Dict[str, Any],
    user_text: str,
    chosen: Dict[str, Any],
    say: Any,
    mcp_tools: Any,
) -> None:
    channel_id = str(event.get("channel") or "")
    user_id = str(event.get("user") or "")
    event_ts = str(event.get("ts") or event.get("event_ts") or "")
    gen_dedup_key = f"gen:{channel_id}:{user_id}:{event_ts or (user_text or '').strip()}"
    if _is_duplicate_quiz_generation(gen_dedup_key):
        return

    merged = unwrap_tool_args(chosen)
    candidate_kw = clean_str_arg(merged.get("keyword")) or clean_str_arg(
        merged.get("category")
    )
    q_type = clean_str_arg(merged.get("question_type"))
    num_choices, num_correct = _parse_n_m(user_text)

    regen_info = _detect_regeneration_request(user_text, candidate_kw)
    if regen_info:
        say(
            text=(
                "♻️ 기존 프로젝트 문제를 바탕으로 *독립된 새"
                f" 문제*({num_choices}지선다·{num_correct}정답)로 재탄생시키는"
                " 중이에요..."
            )
        )
        regen_result = regenerate_quiz_from_record(
            source_quiz=regen_info["source_quiz"],
            user_text=user_text,
            llm_call_fn=_llm_for_quiz_graph,
            dbms=quiz_dbms,
            target_format=regen_info["target_format"],
            question_type=q_type,
            num_choices=num_choices,
            num_correct=num_correct,
        )
        _post_and_bind_thread(regen_result, event=event, say=say)
        return

    raw_kw = resolve_quiz_keyword_with_llm(candidate_kw, user_text=user_text)
    llm_rule = clean_str_arg(merged.get("llm_rule"))
    raw_rubric = merged.get("custom_rubric")
    rubric_list = (
        [str(x) for x in raw_rubric] if isinstance(raw_rubric, list) else None
    )
    limit = (
        resolve_positive_int_with_llm(
            merged.get("limit"),
            user_text=user_text,
            field_name="limit",
            default=4,
        )
        or 4
    )

    say(
        text=(
            "🧠 하이브리드 RAG + *LangGraph + LangSmith*로 1문항"
            f" 퀴즈({num_choices}지선다·{num_correct}정답)를 생성해 새 문제 제목 파일로"
            " 저장 중이에요..."
        )
    )
    result = generate_and_save_quiz_with_graph(
        user_text=user_text,
        fetch_articles_fn=lambda kw, lim: fetch_articles_for_quiz(
            kw,
            lim,
            mcp_tools=mcp_tools,
            user_text=user_text,
        ),
        llm_call_fn=_llm_for_quiz_graph,
        dbms=quiz_dbms,
        keyword=raw_kw,
        question_type=q_type,
        custom_rubric=rubric_list,
        llm_rule=llm_rule,
        limit=limit,
        num_choices=num_choices,
        num_correct=num_correct,
    )
    result = _retitle_quiz_record_to_own_file(result, default_topic=raw_kw or "AI")
    _post_and_bind_thread(result, event=event, say=say)


def _validate_quiz_record(
    rec: Any, fallback_topic: Optional[str] = None
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    퀴즈 레코드 1건의 스키마를 검증합니다.
    반환: (유효여부, 오류목록, 정규화된_레코드)
    """
    errors: List[str] = []
    if not isinstance(rec, dict):
        return False, ["레코드가 JSON 객체(dict) 형태가 아닙니다."], {}

    norm = dict(rec)
    topic_val = str(norm.get("topic") or fallback_topic or "").strip()
    if not topic_val:
        errors.append("`topic`(주제) 값이 비어 있습니다.")
    else:
        norm["topic"] = topic_val

    questions = norm.get("questions")
    if not isinstance(questions, list) or len(questions) == 0:
        errors.append("`questions`는 1개 이상의 문항 리스트여야 합니다.")
    else:
        clean_qs: List[Dict[str, Any]] = []
        for idx, q in enumerate(questions):
            if not isinstance(q, dict):
                errors.append(f"`questions[{idx}]`가 객체(dict)가 아닙니다.")
                continue
            q_copy = dict(q)
            stem = str(q_copy.get("stem") or "").strip()
            if not stem:
                errors.append(f"`questions[{idx}].stem`(문제 지문)이 비어 있습니다.")

            choices = q_copy.get("choices")
            is_essay = bool(norm.get("is_essay"))
            if choices is not None:
                if not isinstance(choices, list) or (not is_essay and len(choices) < 2):
                    errors.append(
                        f"`questions[{idx}].choices`는 2개 이상의 선택지 리스트여야 합니다."
                    )
                ans_indices = q_copy.get("answer_indices")
                if ans_indices is not None and isinstance(choices, list):
                    if not isinstance(ans_indices, list) or len(ans_indices) == 0:
                        errors.append(
                            f"`questions[{idx}].answer_indices`는 비어 있지 않은 리스트여야 합니다."
                        )
                    else:
                        for ai in ans_indices:
                            if (
                                not isinstance(ai, int)
                                or isinstance(ai, bool)
                                or not (1 <= ai <= len(choices))
                            ):
                                errors.append(
                                    f"`questions[{idx}].answer_indices` 값 `{ai}`가"
                                    f" 선택지 범위(1..{len(choices)})를 벗어났습니다."
                                )

            if is_essay or not choices:
                has_ans = bool(str(q_copy.get("answer") or "").strip())
                has_rubric = (
                    isinstance(norm.get("rubric"), list)
                    and len(norm.get("rubric") or []) > 0
                )
                if not has_ans and not has_rubric:
                    errors.append(
                        f"`questions[{idx}]` 서술형/주관식 문항에 `answer`나"
                        " `rubric` 중 하나는 있어야 합니다."
                    )

            clean_qs.append(q_copy)
        norm["questions"] = clean_qs

    quiz_id = str(norm.get("quiz_id") or "").strip()
    if not quiz_id:
        quiz_id = f"quiz_{uuid.uuid4().hex[:10]}"
    norm["quiz_id"] = quiz_id

    return (len(errors) == 0), errors, norm


def _extract_candidate_records_from_payload(
    payload: Any,
) -> Tuple[Optional[List[Any]], Optional[str]]:
    """
    입력된 JSON 데이터가 {'records': [...]}, [...], 또는 단일 퀴즈 dict인지 판별합니다.
    """
    if isinstance(payload, dict):
        if isinstance(payload.get("records"), list):
            return payload["records"], None
        if "questions" in payload or "stem" in payload:
            return [payload], None
        return None, "최상위 JSON 객체에 `records` 배열이나 `questions` 필드가 없습니다."
    if isinstance(payload, list):
        return payload, None
    return None, "지원하지 않는 JSON 최상위 타입입니다. (객체 또는 배열만 가능)"


def import_quiz_json_to_project(
    raw_json_or_path: str,
    fallback_topic: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    JSON 문자열 또는 .json 파일 경로를 받아 구조를 검증한 뒤 유효한 퀴즈만 PROJECT에 넣습니다.
    """
    target_str = (raw_json_or_path or "").strip()
    if not target_str:
        return {"status": "error", "message": "넣을 JSON 내용이나 파일 경로가 비어 있습니다."}

    try:
        p = Path(target_str)
        if len(target_str) < 400 and p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            payload = json.loads(target_str)
    except Exception as e:
        return {"status": "error", "message": f"JSON 파싱 실패 (구조/문법 오류): {e}"}

    candidates, struct_err = _extract_candidate_records_from_payload(payload)
    if struct_err or candidates is None:
        return {"status": "error", "message": f"JSON 최상위 구조 오류: {struct_err}"}

    existing_ids = {
        str(item.get("quiz_id") or "")
        for item in quiz_dbms.select_quizzes()
        if isinstance(item, dict) and item.get("quiz_id")
    }

    inserted: List[str] = []
    skipped_duplicates: List[str] = []
    rejected: List[Dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        ok, errs, norm_rec = _validate_quiz_record(cand, fallback_topic=fallback_topic)
        if not ok:
            rejected.append({
                "index": idx,
                "quiz_id": cand.get("quiz_id") if isinstance(cand, dict) else None,
                "errors": errs,
            })
            continue

        qid = norm_rec["quiz_id"]
        if qid in existing_ids and not overwrite:
            skipped_duplicates.append(qid)
            continue

        quiz_dbms.save_quiz(topic=norm_rec["topic"], quiz_record=norm_rec)
        existing_ids.add(qid)
        inserted.append(qid)

    return {
        "status": (
            "ok"
            if inserted
            else ("partial_or_rejected" if rejected else "no_change")
        ),
        "inserted_count": len(inserted),
        "inserted_ids": inserted,
        "skipped_duplicates": skipped_duplicates,
        "rejected_count": len(rejected),
        "rejected": rejected,
    }


def _resolve_topic_json_file(topic: Optional[str]) -> Optional[str]:
    if not topic:
        return None
    direct_path = quiz_dbms.topic_file_path(topic)
    if os.path.isfile(direct_path):
        return direct_path

    q_low = topic.strip().lower()
    for t_info in quiz_dbms.list_topics():
        fname = str(t_info.get("file") or "")
        t_name = str(t_info.get("topic") or "")
        stem = os.path.splitext(fname)[0].lower()
        if q_low == stem or q_low == t_name.lower() or q_low in stem or q_low in t_name.lower():
            cand = os.path.join(_PROJECT_DIR, fname)
            if os.path.isfile(cand):
                return cand
    return None


def _resolve_db_intent_and_topic_with_llm(
    user_text: str,
    merged: Dict[str, Any],
    raw_tool_name: str,
) -> Tuple[str, Optional[str]]:
    """
    로컬 LLM을 우선 사용해 PROJECT DB 세부 의도(intent)와 대상 주제(topic)를 판별합니다.
    """
    hinted_topic = (
        clean_str_arg(merged.get("topic"))
        or clean_str_arg(merged.get("keyword"))
        or clean_str_arg(merged.get("category"))
    )
    hinted_action = (clean_str_arg(merged.get("action")) or "").strip().lower()

    available_topics = []
    for t_info in quiz_dbms.list_topics():
        fname = str(t_info.get("file") or "")
        t_name = str(t_info.get("topic") or "").strip()
        stem = os.path.splitext(fname)[0].strip()
        available_topics.append({
            "topic": t_name or stem,
            "file": fname,
        })

    text_clean = (user_text or "").strip()
    if text_clean or hinted_topic:
        prompt = (
            "당신은 Slack 퀴즈 저장소(PROJECT/) 명령 라우터입니다. 반드시 JSON 객체 1개만 출력하세요.\n"
            "사용자 요청과 현재 저장된 주제/파일 목록을 보고 세부 intent와 topic을 결정하세요.\n\n"
            "가능한 intent 값:\n"
            '- "send_topic_file": 특정 주제의 .json 파일 자체를 내려받거나 추출/전송하려는 요청 (예: "AI 퀴즈 json 추출해줘", "IT json 파일 줘", "태양광 json 내려줘")\n'
            '- "export_bundle": 전체 또는 여러 주제를 하나의 번들 파일로 내보내는 요청\n'
            '- "list": 저장된 퀴즈 주제/파일 목록을 보는 요청\n'
            '- "get": 퀴즈 항목/문항 내용을 조회·검색하는 요청\n'
            '- "extract": 퀴즈 내부의 특정 필드 값(문제, 정답, 해설 등)만 뽑아보는 요청\n'
            '- "delete": 퀴즈 항목이나 주제 파일을 삭제하는 요청\n'
            '- "import": JSON 파일/데이터를 퀴즈 DB에 넣는 요청\n'
            '- "sync_rag": RAG 벡터/인덱스를 동기화하는 요청\n\n'
            "topic 규칙:\n"
            "- 위 available_topics에 있는 주제/파일명과 매칭되면 해당 topic 값을 우선 사용하세요.\n"
            "- 목록에 없더라도 사용자가 명시한 주제명이 있으면 그 주제를 적고, 특정 주제가 없으면 null로 두세요.\n\n"
            f"available_topics: {json.dumps(available_topics, ensure_ascii=False)}\n"
            f"1차_도구: {raw_tool_name or 'none'} | 1차_action: {hinted_action or 'none'} | 1차_topic: {hinted_topic or 'none'}\n"
            f"사용자_요청: {text_clean}\n\n"
            '출력 형식: {"intent": "send_topic_file", "topic": "AI"}'
        )
        raw_llm = invoke_llm_with_fallback(
            messages=[HumanMessage(content=prompt)],
            temperature=0.0,
            max_tokens=3200,
            prefer_local=True,
        )
        parsed = extract_json(raw_llm or "") or {}
        llm_intent = str(parsed.get("intent") or "").strip().lower()
        llm_topic = clean_str_arg(parsed.get("topic")) or hinted_topic

        valid_intents = {
            "send_topic_file",
            "export_bundle",
            "list",
            "get",
            "extract",
            "delete",
            "import",
            "sync_rag",
        }
        if llm_intent in valid_intents:
            if llm_intent == "export_bundle" and llm_topic and not re.search(r"번들|bundle|전체|합본", text_clean.lower()):
                return "send_topic_file", llm_topic
            return llm_intent, llm_topic

        if llm_topic:
            return "send_topic_file", llm_topic

    if hinted_action in ("export_topic", "download", "send_file"):
        return "send_topic_file", hinted_topic
    if hinted_action == "export":
        return ("send_topic_file" if hinted_topic else "export_bundle"), hinted_topic
    if hinted_action in ("sync_rag", "sync_index", "reindex"):
        return "sync_rag", hinted_topic
    if hinted_action in ("import", "insert", "add"):
        return "import", hinted_topic
    if hinted_action == "delete" or raw_tool_name == "delete_project_quiz_items":
        return "delete", hinted_topic
    if hinted_action in ("extract", "extract_values", "pluck") or raw_tool_name == "extract_project_quiz_fields":
        return ("send_topic_file" if hinted_topic else "extract"), hinted_topic
    if hinted_action in ("get", "query", "search"):
        return "get", hinted_topic
    return "list", hinted_topic


def handle_quiz_db_manage(
    event: Dict[str, Any],
    chosen: Dict[str, Any],
    say: Any,
    client: Any,
    mcp_tools: Any = None,
    user_text: str = "",
) -> None:
    merged = unwrap_tool_args(chosen)
    raw_tool_name = str(chosen.get("tool") or "").strip()
    intent, topic = _resolve_db_intent_and_topic_with_llm(
        user_text=user_text,
        merged=merged,
        raw_tool_name=raw_tool_name,
    )
    quiz_id = clean_str_arg(merged.get("quiz_id"))
    style = clean_str_arg(merged.get("template_style")) or "csat_2col"
    tools_mod = _get_mcp_tools_fallback(mcp_tools)
    faiss_dir = get_quiz_rag_faiss_dir()

    if intent == "sync_rag":
        mode = read_storage_mode()
        candidates: List[Dict[str, Any]] = []
        if mode not in ("postgres", "postgresql", "neon") and tools_mod is not None:
            raw_res = tools_mod.get_recent_news_for_quiz(
                category="전체",
                limit=300,
                sqlite_path=DEFAULT_SQLITE_PATH,
            )
            bundle = json.loads(raw_res) if raw_res else {}
            candidates = [_normalize_article_url(a) for a in (bundle.get("articles") or [])]
        sync_res = sync_rag_index_standalone(
            storage_mode=mode,
            index_dir=faiss_dir,
            candidate_articles=candidates,
        )
        say(
            text=(
                f"🔄 RAG 별도 동기화 완료 (`{sync_res['backend']}`, 신규 색인"
                f" `{sync_res['synced_count']}`건)"
            )
        )
        return

    if intent == "send_topic_file":
        target_file = _resolve_topic_json_file(topic)
        if not target_file:
            say(text=f"⚠️ `{topic or '지정된 주제'}`에 해당하는 `PROJECT/` JSON 파일을 찾지 못했어요.")
            return

        upload_path = build_reusable_questions_json(topic or "AI", target_file)
        fname = os.path.basename(upload_path)
        upload_name = f"{os.path.splitext(fname)[0]}.bin"
        size_kb = round(os.path.getsize(upload_path) / 1024, 1)

        try:
            client.files_upload_v2(
                channel=event.get("channel"),
                file=upload_path,
                filename=upload_name,
                title=upload_name,
                initial_comment=(
                    f"📦 `{fname}` ({size_kb} KB) 파일을 추출했어요. 클릭해서 다운로드하세요."
                ),
            )
        finally:
            if os.path.exists(upload_path):
                os.remove(upload_path)
        return

    if intent == "export_bundle":
        out_path = os.path.join(_PROJECT_DIR, f"bundle_{style}.json")
        saved = quiz_dbms.export_bundle(
            export_path=out_path,
            topics=[topic] if topic else None,
            template_style=style,
        )
        client.files_upload_v2(
            channel=event.get("channel"),
            file=saved,
            filename=os.path.basename(saved),
            title=os.path.basename(saved),
            initial_comment=f"📦 문제집 번들(`{style}`)을 디코딩해 추출했어요.",
        )
        return

    if intent == "import":
        raw_input = (
            clean_str_arg(merged.get("json_payload"))
            or clean_str_arg(merged.get("raw_json"))
            or clean_str_arg(merged.get("import_path"))
            or clean_str_arg(merged.get("file_path"))
            or ""
        )
        overwrite = bool(merged.get("overwrite"))
        imp_res = import_quiz_json_to_project(
            raw_json_or_path=raw_input,
            fallback_topic=topic,
            overwrite=overwrite,
        )
        if imp_res.get("status") == "error":
            say(
                text=(
                    "🚫 *퀴즈 JSON 삽입 차단 (구조 오류)*\n"
                    f"• 사유: {imp_res.get('message')}"
                )
            )
            return

        lines = [
            "📥 *퀴즈 JSON 반영 결과*",
            (
                f"• 추가/반영: `{imp_res.get('inserted_count', 0)}`건 "
                f"`{imp_res.get('inserted_ids') or []}`"
            ),
        ]
        if imp_res.get("skipped_duplicates"):
            lines.append(
                f"• 중복 스킵: `{imp_res['skipped_duplicates']}` "
                "(`overwrite=True`로 덮어쓰기 가능)"
            )
        if imp_res.get("rejected_count"):
            err_preview = "; ".join(
                f"[{r.get('index')}] {', '.join(r.get('errors') or [])}"
                for r in (imp_res.get("rejected") or [])[:5]
            )
            lines.append(
                f"⚠️ *구조 불일치로 제외된 항목 (`{imp_res['rejected_count']}`건)*: "
                f"{err_preview}"
            )

        say(text="\n".join(lines))
        return

    if intent == "delete":
        is_delete_all = bool(merged.get("delete_all")) or any(
            k in (user_text or "")
            for k in ("모든 문제", "전체 문제", "전부 삭제", "모두 삭제", "전체 삭제", "다 삭제")
        )
        target_topic = None if is_delete_all else topic
        target_quiz_id = None if is_delete_all else quiz_id
        delete_file = bool(merged.get("delete_file"))
        dry_run = bool(merged.get("dry_run"))

        if target_quiz_id and not target_topic:
            status_msg = "완료" if quiz_dbms.delete_quiz(target_quiz_id) else "대상 없음"
            say(text=f"🗑️ `{target_quiz_id}` 삭제 {status_msg}.")
            return

        if tools_mod and hasattr(tools_mod, "delete_project_quiz_items"):
            res = json.loads(
                tools_mod.delete_project_quiz_items(
                    quiz_id=target_quiz_id,
                    topic=target_topic,
                    delete_file=delete_file,
                    dry_run=dry_run,
                    delete_all=is_delete_all,
                )
                or "{}"
            )
            if res.get("error"):
                say(text=f"⚠️ 삭제 안내: {res['error']}")
                return
            say(
                text=(
                    f"🗑️ *PROJECT JSON 삭제 결과* (dry_run={res.get('dry_run')}): "
                    f"항목 `{res.get('deleted_count', 0)}`건, "
                    f"파일 `{res.get('deleted_files') or []}`"
                )
            )
            return

        say(text="⚠️ 프로젝트 퀴즈 삭제 도구를 찾지 못해 삭제를 실행하지 않았습니다.")
        return

    if intent == "extract":
        raw_fields = merged.get("fields")
        fields_list = (
            [str(x).strip() for x in raw_fields if str(x).strip()]
            if isinstance(raw_fields, list)
            else ["quiz_id", "title", "questions[0].stem", "questions[0].answer"]
        )
        limit_val = (
            resolve_positive_int_with_llm(
                merged.get("limit"), user_text=user_text, field_name="limit", default=20
            )
            or 20
        )
        if tools_mod and hasattr(tools_mod, "extract_project_json_values"):
            res = json.loads(
                tools_mod.extract_project_json_values(
                    fields=fields_list,
                    topic=topic,
                    quiz_id=quiz_id,
                    limit=limit_val,
                )
            )
            rows = res.get("rows") or []
            preview = json.dumps(rows[:10], ensure_ascii=False, indent=2)[:2500]
            say(
                text=(
                    f"📌 *추출 결과 (`{res.get('count', 0)}`건)*\n"
                    f"```json\n{preview}\n```"
                )
            )
            return

    if intent == "get":
        keyword = clean_str_arg(merged.get("keyword"))
        limit_val = (
            resolve_positive_int_with_llm(
                merged.get("limit"), user_text=user_text, field_name="limit", default=15
            )
            or 15
        )
        if tools_mod and hasattr(tools_mod, "get_project_json_records"):
            res = json.loads(
                tools_mod.get_project_json_records(
                    topic=topic,
                    quiz_id=quiz_id,
                    keyword=keyword,
                    limit=limit_val,
                )
            )
            recs = res.get("items") or []
            if not recs:
                say(
                    text=(
                        "🔎 조건에 맞는 `PROJECT/` JSON 항목이 없어요. "
                        f"(`topic={topic or '전체'}`)"
                    )
                )
                return
            lines = [
                f"• `{r['file']}` | id=`{r['quiz_id']}` | *{r['title'] or r['topic']}*: {r['stem_preview']}"
                for r in recs[:15]
            ]
            say(text=f"🔎 *PROJECT JSON 조회 (`{len(recs)}`건)*\n" + "\n".join(lines))
            return
        items = quiz_dbms.select_quizzes(topic=topic, quiz_id=quiz_id)
        say(text=f"🔎 조회 결과 `{len(items)}`건 (`topic={topic or '전체'}`)")
        return

    topics = quiz_dbms.list_topics()
    if not topics:
        say(text="📂 `PROJECT/` 폴더에 저장된 문제 파일이 아직 없어요.")
        return
    lines = [
        f"• `{t['file']}` (주제: *{t['topic']}*, {t['count']}문항)"
        for t in topics
    ]
    say(text="📂 *PROJECT 퀴즈 DB 목록*\n" + "\n".join(lines))


def handle_quiz_ui_submit(body: Dict[str, Any], client: Any) -> None:
    user_id = (body.get("user") or {}).get("id") or "unknown"
    channel_id = (body.get("channel") or {}).get("id")
    message = body.get("message") or {}
    thread_ts = message.get("thread_ts") or message.get("ts")

    actions = body.get("actions") or []
    quiz_id = actions[0].get("value") if actions else None

    state_values = (body.get("state") or {}).get("values") or {}
    block_key = f"quiz_select_block_{quiz_id}" if quiz_id else ""
    action_obj = state_values.get(block_key, {}).get("quiz_choice_select") or {}

    selected_values: List[str] = []
    if isinstance(action_obj.get("selected_options"), list):
        for opt in action_obj["selected_options"]:
            if isinstance(opt, dict) and opt.get("value"):
                selected_values.append(str(opt["value"]))
    elif isinstance(action_obj.get("selected_option"), dict) and action_obj[
        "selected_option"
    ].get("value"):
        selected_values.append(str(action_obj["selected_option"]["value"]))

    matched_quiz = None
    if quiz_id:
        found = quiz_dbms.select_quizzes(quiz_id=quiz_id)
        matched_quiz = found[0] if found else None
    if not matched_quiz and thread_ts:
        matched_quiz = quiz_dbms.get_by_thread(str(thread_ts))

    if not matched_quiz or not channel_id or not thread_ts:
        return

    if not selected_values:
        client.chat_postMessage(
            channel=channel_id,
            thread_ts=str(thread_ts),
            text=(
                f"<@{user_id}> 먼저 위 선택지를 고른 뒤 *답안 제출하기*를 눌러주세요."
            ),
        )
        return

    dedup_key = (
        f"ui:{quiz_id or ''}:{str(thread_ts)}:{user_id}:{'|'.join(selected_values)}"
    )
    if _is_duplicate_submission(dedup_key):
        return

    selected_indices: List[int] = []
    for val in selected_values:
        head = val.split("|", 1)[0]
        if head.isdigit():
            selected_indices.append(int(head))

    run_id = str(uuid.uuid4())
    reply_text = grade_multiple_choice_deterministic(
        quiz_record=matched_quiz,
        selected_indices=selected_indices,
        raw_user_text=", ".join(selected_values),
        user_id=user_id,
    )
    _append_langsmith_event_to_record(
        quiz_record=matched_quiz,
        event_type="feedback",
        user_id=user_id,
        user_input=", ".join(selected_values),
        assistant_output=reply_text,
        run_id=run_id,
    )
    client.chat_postMessage(
        channel=channel_id,
        thread_ts=str(thread_ts),
        text=reply_text,
    )


def handle_quiz_essay_modal_open(body: Dict[str, Any], client: Any) -> None:
    trigger_id = body.get("trigger_id")
    actions = body.get("actions") or []
    quiz_id = (actions[0].get("value") if actions else "") or ""

    channel_id = (body.get("channel") or {}).get("id") or ""
    message = body.get("message") or {}
    thread_ts = message.get("thread_ts") or message.get("ts") or ""

    matched_quiz = quiz_dbms.get_by_quiz_id(quiz_id) if quiz_id else None
    if not matched_quiz and thread_ts:
        matched_quiz = quiz_dbms.get_by_thread(str(thread_ts))

    q_stem = (
        ((matched_quiz or {}).get("questions") or [{}])[0]
    ).get("stem") or "서술형 답안을 작성해 주세요."
    slack_meta = (matched_quiz or {}).get("slack") or {}
    target_channel = channel_id or slack_meta.get("channel_id") or ""
    target_thread = thread_ts or slack_meta.get("thread_ts") or ""

    if not trigger_id:
        return

    client.views_open(
        trigger_id=trigger_id,
        view={
            "type": "modal",
            "callback_id": "quiz_essay_modal_submit",
            "private_metadata": json.dumps(
                {
                    "quiz_id": quiz_id,
                    "channel_id": target_channel,
                    "thread_ts": str(target_thread),
                },
                ensure_ascii=False,
            ),
            "title": {"type": "plain_text", "text": "서술형 답안 제출", "emoji": True},
            "submit": {"type": "plain_text", "text": "제출하기", "emoji": True},
            "close": {"type": "plain_text", "text": "취소", "emoji": True},
            "blocks": [
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*문항:*\n{q_stem[:2800]}"},
                },
                {
                    "type": "input",
                    "block_id": "essay_answer_block",
                    "label": {
                        "type": "plain_text",
                        "text": "답안 작성",
                        "emoji": True,
                    },
                    "element": {
                        "type": "plain_text_input",
                        "action_id": "essay_answer_input",
                        "multiline": True,
                        "placeholder": {
                            "type": "plain_text",
                            "text": "핵심 쟁점과 근거를 바탕으로 답안을 입력하세요.",
                        },
                    },
                },
            ],
        },
    )


def handle_quiz_essay_modal_submit(body: Dict[str, Any], client: Any) -> None:
    user_id = (body.get("user") or {}).get("id") or "unknown"
    view = body.get("view") or {}
    meta_raw = view.get("private_metadata") or "{}"
    try:
        meta = json.loads(meta_raw)
    except Exception:
        meta = {}

    quiz_id = meta.get("quiz_id") or ""
    channel_id = meta.get("channel_id") or ""
    thread_ts = meta.get("thread_ts") or ""

    vals = view.get("state", {}).get("values", {})
    answer_text = (
        (
            ((vals.get("essay_answer_block") or {}).get("essay_answer_input") or {})
            .get("value")
        )
        or ""
    ).strip()

    matched_quiz = quiz_dbms.get_by_quiz_id(quiz_id) if quiz_id else None
    if not matched_quiz and thread_ts:
        matched_quiz = quiz_dbms.get_by_thread(str(thread_ts))

    if not matched_quiz or not channel_id or not answer_text:
        return

    dedup_key = f"modal:{quiz_id}:{thread_ts}:{user_id}:{answer_text}"
    if _is_duplicate_submission(dedup_key):
        return

    run_id = str(uuid.uuid4())
    verdict_msg = _grade_thread_submission(
        quiz_record=matched_quiz,
        user_answer=answer_text,
        user_id=user_id,
    )
    _append_langsmith_event_to_record(
        quiz_record=matched_quiz,
        event_type="feedback",
        user_id=user_id,
        user_input=answer_text,
        assistant_output=verdict_msg,
        run_id=run_id,
    )
    post_kwargs: Dict[str, Any] = {"channel": channel_id, "text": verdict_msg}
    if thread_ts:
        post_kwargs["thread_ts"] = str(thread_ts)
    client.chat_postMessage(**post_kwargs)


def download_slack_json_files(
    event: Dict[str, Any],
    client: Any,
    save_dir: Optional[str] = None,
) -> List[str]:
    """Slack 이벤트에 첨부된 .json 파일들을 로컬에 내려받고 저장 경로 목록을 반환합니다."""
    files = event.get("files") or []
    if not isinstance(files, list) or not files:
        return []

    base_dir = Path(save_dir) if save_dir else (Path(__file__).resolve().parent.parent / "cookie" / "uploaded_quizzes")
    base_dir.mkdir(parents=True, exist_ok=True)

    bot_token = (
        getattr(client, "token", None)
        or os.getenv("SLACK_BOT_TOKEN")
        or ""
    ).strip()

    saved_paths: List[str] = []
    for idx, f_info in enumerate(files):
        if not isinstance(f_info, dict):
            continue
        name = str(f_info.get("name") or f_info.get("title") or f"upload_{idx}.json")
        mimetype = str(f_info.get("mimetype") or "").lower()
        filetype = str(f_info.get("filetype") or "").lower()

        is_json = (
            name.lower().endswith(".json")
            or filetype == "json"
            or "json" in mimetype
        )
        if not is_json:
            continue

        dl_url = str(
            f_info.get("url_private_download")
            or f_info.get("url_private")
            or ""
        ).strip()
        if not dl_url:
            continue

        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        if not safe_name.lower().endswith(".json"):
            safe_name = f"{safe_name}.json"
        out_file = base_dir / f"{int(time.time() * 1000)}_{idx}_{safe_name}"

        try:
            req = urllib.request.Request(
                dl_url,
                headers={"Authorization": f"Bearer {bot_token}"} if bot_token else {},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw_bytes = resp.read()
            out_file.write_bytes(raw_bytes)
            saved_paths.append(str(out_file))
        except Exception as e:
            print(f"[Slack 첨부 JSON 다운로드 실패 ({name})]: {e}")

    return saved_paths


def build_reusable_questions_json(
    topic: str,
    target_file: str,
    output_dir: Optional[str] = None,
) -> str:
    with open(target_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    records = (
        raw_data.get("records")
        if isinstance(raw_data, dict) and isinstance(raw_data.get("records"), list)
        else raw_data.get("quizzes")
        if isinstance(raw_data, dict) and isinstance(raw_data.get("quizzes"), list)
        else raw_data
        if isinstance(raw_data, list)
        else []
    )

    resolved_topic = (
        topic
        or (raw_data.get("topic") if isinstance(raw_data, dict) else None)
        or "quiz"
    )

    top_source_urls: List[str] = []
    if isinstance(raw_data, dict) and isinstance(raw_data.get("source_urls"), list):
        for u in raw_data["source_urls"]:
            u_clean = str(u or "").strip()
            if u_clean and u_clean not in top_source_urls:
                top_source_urls.append(u_clean)

    items: List[Dict[str, Any]] = []
    for rec_idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue

        quiz_id = rec.get("quiz_id") or rec.get("id") or f"quiz_{rec_idx + 1}"
        rec_topic = rec.get("topic") or resolved_topic
        rec_title = rec.get("title") or ""
        rec_type = rec.get("question_type") or ""
        rec_is_essay = rec.get("is_essay")
        rec_urls = _extract_urls_from_record(rec)
        for u in rec_urls:
            if u not in top_source_urls:
                top_source_urls.append(u)

        questions = rec.get("questions")
        q_list = questions if isinstance(questions, list) and questions else [{}]

        for q_idx, q_obj in enumerate(q_list):
            if not isinstance(q_obj, dict):
                q_obj = {}
            q_num = q_obj.get("number") or (q_idx + 1)
            items.append({
                "uid": f"{quiz_id}#q{q_num}",
                "quiz_id": quiz_id,
                "question_number": q_num,
                "topic": rec_topic,
                "title": rec_title,
                "question_type": rec_type,
                "is_essay": rec_is_essay,
                "question": {
                    "stem": q_obj.get("stem") or q_obj.get("question") or "",
                    "box_example": q_obj.get("box_example"),
                    "choices": q_obj.get("choices") or [],
                    "answer": q_obj.get("answer"),
                    "answer_index": q_obj.get("answer_index"),
                    "answer_indices": q_obj.get("answer_indices") or [],
                    "explanation": q_obj.get("explanation") or "",
                },
                "context": {
                    "passage": rec.get("passage") or "",
                    "source_excerpts": rec.get("source_excerpts") or [],
                    "source_urls": rec_urls,
                    "rubric": rec.get("rubric") or [],
                },
                "meta": {
                    "design_plan": rec.get("design_plan"),
                    "quality_report": rec.get("quality_report"),
                    "langsmith": rec.get("langsmith"),
                    "saved_at": rec.get("saved_at"),
                },
            })

    bundle = {
        "schema_version": "1.0",
        "topic": resolved_topic,
        "source_file": os.path.basename(target_file),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "record_count": len(records),
        "total_questions": len(items),
        "source_urls": top_source_urls,
        "items": items,
    }

    out_dir = output_dir or _PROJECT_DIR
    os.makedirs(out_dir, exist_ok=True)
    safe_topic = re.sub(r"[^A-Za-z0-9가-힣_-]+", "_", str(resolved_topic)).strip("_") or "quiz"
    out_path = os.path.join(out_dir, f"{safe_topic}_questions_bank.json")
    with open(out_path, "w", encoding="utf-8") as out_f:
        json.dump(bundle, out_f, ensure_ascii=False, indent=2)
    return out_path


def load_questions_bank(
    bank_path: str,
    quiz_id: Optional[str] = None,
    question_type: Optional[str] = None,
    only_passed_quality: bool = False,
) -> List[Dict[str, Any]]:
    with open(bank_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data.get("items") if isinstance(data, dict) else []
    if not isinstance(items, list):
        return []

    filtered: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if quiz_id and item.get("quiz_id") != quiz_id:
            continue
        if question_type and item.get("question_type") != question_type:
            continue
        if only_passed_quality:
            q_rep = (item.get("meta") or {}).get("quality_report") or {}
            if q_rep.get("passed") is False:
                continue
        filtered.append(item)
    return filtered


def _append_langsmith_event_to_record(
    quiz_record: Dict[str, Any],
    event_type: str,
    user_id: str,
    user_input: str,
    assistant_output: str,
    run_id: str,
) -> None:
    """각 records 항목의 langsmith 블록에 채점/피드백/반박 실행 이력을 영구 기록합니다."""
    ls_info = dict(quiz_record.get("langsmith") or {})
    project_name = (
        str(ls_info.get("project_name") or "").strip()
        or f"quiz-{quiz_record.get('topic') or 'general'}-{str(quiz_record.get('quiz_id') or '')[-4:]}"
    )
    ls_info["project_name"] = project_name

    log_key = "rebuttal_logs" if event_type == "rebuttal" else "feedback_logs"
    logs = list(ls_info.get(log_key) or [])
    logs.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "user_id": user_id,
        "user_input": user_input[:1000],
        "assistant_output": assistant_output[:1500],
        "langsmith_project": project_name,
        "langsmith_run_id": run_id,
    })
    ls_info[log_key] = logs[-20:]
    ls_info["last_run_id"] = run_id
    quiz_record["langsmith"] = ls_info

    if quiz_record.get("topic"):
        try:
            saved_file = quiz_dbms.save_quiz(topic=quiz_record["topic"], quiz_record=quiz_record)
            _attach_top_level_source_urls(
                saved_file,
                list(quiz_record.get("source_urls") or []),
                quiz_record,
            )
        except Exception:
            pass