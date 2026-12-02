from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from langchain_core.messages import HumanMessage
from mcp.server.fastmcp import FastMCP

_THIS_FILE = Path(__file__).resolve()
_QUIZ_DIR = _THIS_FILE.parent.parent
_REPO_ROOT = _QUIZ_DIR.parent

for _p in (str(_REPO_ROOT), str(_QUIZ_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from QUIZ.hybrid_rag_store import (
    FAISSHybridRAGStore,
    _article_doc_key,
    sync_rag_index_standalone,
)
from QUIZ.quiz_engine import (
    generate_and_save_quiz_with_graph,
    regenerate_quiz_from_record,
)
from QUIZ.quiz_json_dbms import QuizProjectDBMS
from QUIZ.router.quiz_tool_router import route_quiz_tool
from QUIZ.types import get_quiz_type_spec
from QUIZ.llm_router import invoke_llm_with_fallback

_PROJECT_DIR = Path(
    os.getenv("QUIZ_PROJECT_DIR") or str(_QUIZ_DIR / "PROJECT")
)
_DEFAULT_FAISS_DIR = Path(
    os.getenv("QUIZ_RAG_FAISS_DIR") or str(_QUIZ_DIR / "cookie" / "faiss_quiz_rag")
)

quiz_dbms = QuizProjectDBMS(base_dir=str(_PROJECT_DIR))
mcp = FastMCP("core-quiz-mcp")

_EXTERNAL_LLM_CALL_FN: Optional[Callable[[str, int], Optional[str]]] = None
_EXTERNAL_ARTICLES_FETCH_FN: Optional[
    Callable[[Optional[str], int, str], List[Dict[str, Any]]]
] = None


def configure_quiz_mcp_runtime(
    *,
    llm_call_fn: Optional[Callable[[str, int], Optional[str]]] = None,
    articles_fetch_fn: Optional[
        Callable[[Optional[str], int, str], List[Dict[str, Any]]]
    ] = None,
) -> None:
    """외부 호스트(Slack bot 등)에서 LLM 호출기나 외부 소스 조회기를 주입합니다."""
    global _EXTERNAL_LLM_CALL_FN, _EXTERNAL_ARTICLES_FETCH_FN
    if llm_call_fn is not None:
        _EXTERNAL_LLM_CALL_FN = llm_call_fn
    if articles_fetch_fn is not None:
        _EXTERNAL_ARTICLES_FETCH_FN = articles_fetch_fn


def _default_llm_call(prompt: str, max_tokens: int = 3200) -> Optional[str]:
    """slack.llm_router.invoke_llm_with_fallback 기반 기본 LLM 호출기."""
    if _EXTERNAL_LLM_CALL_FN is not None:
        return _EXTERNAL_LLM_CALL_FN(prompt, max_tokens)

    prefer_local = (
        os.getenv("QUIZ_LLM_PROVIDER") or ""
    ).strip().lower() == "ollama"
    if not (os.getenv("QUIZ_LLM_PROVIDER") or "").strip():
        prefer_local = None

    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.4,
        max_tokens=max(800, int(max_tokens or 3200)),
        prefer_local=prefer_local,
    )
    return (raw or "").strip() or None


def _slugify_topic(name: str, fallback: str = "general") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', " ", str(name or "")).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9가-힣_-]+", "_", cleaned).strip("_")
    return cleaned[:60] if cleaned else fallback


def _normalize_external_document(
    item: Any,
    *,
    default_source: str = "external_input",
    default_category: str = "일반",
    idx: int = 0,
) -> Optional[Dict[str, Any]]:
    """문자열, dict, 또는 구조화된 외부 데이터를 퀴즈 엔진용 공통 문서 포맷으로 정규화합니다."""
    if isinstance(item, str):
        text = item.strip()
        if not text:
            return None
        doc_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        first_line = text.splitlines()[0].strip()[:40]
        return {
            "id": f"ext_{idx}_{doc_hash}",
            "title": first_line or f"외부자료_{idx + 1}",
            "source": default_source,
            "category": default_category,
            "url": f"external://doc/{doc_hash}",
            "pub_dt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "facts": text,
            "opinion": "",
            "summary": text[:500],
            "content": text,
        }

    if not isinstance(item, dict):
        return None

    body = (
        item.get("content")
        or item.get("text")
        or item.get("body")
        or item.get("facts")
        or item.get("summary")
        or item.get("passage")
        or ""
    )
    if isinstance(body, (list, dict)):
        body = json.dumps(body, ensure_ascii=False)
    text = str(body or "").strip()
    if not text:
        return None

    title = str(
        item.get("title")
        or item.get("name")
        or item.get("heading")
        or f"외부자료_{idx + 1}"
    ).strip()
    source_name = str(
        item.get("source") or item.get("origin") or default_source
    ).strip()
    category_name = str(
        item.get("category") or item.get("topic") or default_category
    ).strip()
    doc_hash = hashlib.sha1(f"{title}|{text}".encode("utf-8")).hexdigest()[:12]
    url_val = str(
        item.get("url") or item.get("link") or f"external://doc/{doc_hash}"
    ).strip()

    facts_val = item.get("facts")
    if isinstance(facts_val, list):
        facts_str = "\n".join(str(x).strip() for x in facts_val if str(x).strip())
    else:
        facts_str = str(facts_val or text).strip()

    opinion_val = item.get("opinion")
    if isinstance(opinion_val, list):
        opinion_str = "\n".join(str(x).strip() for x in opinion_val if str(x).strip())
    else:
        opinion_str = str(opinion_val or "").strip()

    return {
        "id": str(item.get("id") or item.get("doc_id") or f"ext_{idx}_{doc_hash}"),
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


def _load_external_inputs(
    *,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Optional[Any] = None,
    file_path: Optional[str] = None,
    default_source: str = "external_input",
    default_category: str = "일반",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """외부 텍스트, 문서 리스트, JSON 문자열/객체, 로컬 파일 경로를 공통 문서 목록으로 변환합니다."""
    raw_items: List[Any] = []
    errors: List[str] = []

    if file_path:
        p = Path(str(file_path).strip())
        if not p.is_file():
            errors.append(f"파일을 찾을 수 없습니다: {file_path}")
        else:
            suffix = p.suffix.lower()
            raw_text = p.read_text(encoding="utf-8")
            if suffix == ".json":
                try:
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, dict):
                        for key in ("documents", "items", "records", "articles", "data"):
                            if isinstance(parsed.get(key), list):
                                raw_items.extend(parsed[key])
                                break
                        else:
                            raw_items.append(parsed)
                    elif isinstance(parsed, list):
                        raw_items.extend(parsed)
                except Exception as e:
                    errors.append(f"JSON 파일 파싱 실패({p.name}): {e}")
            elif suffix == ".jsonl":
                for line_no, line in enumerate(raw_text.splitlines(), 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        raw_items.append(json.loads(line))
                    except Exception as e:
                        errors.append(f"JSONL {line_no}행 파싱 실패: {e}")
            else:
                raw_items.append({"title": p.stem, "content": raw_text, "source": p.name})

    if json_payload is not None:
        if isinstance(json_payload, str) and json_payload.strip():
            try:
                parsed = json.loads(json_payload)
                if isinstance(parsed, list):
                    raw_items.extend(parsed)
                elif isinstance(parsed, dict):
                    for key in ("documents", "items", "records", "articles", "data"):
                        if isinstance(parsed.get(key), list):
                            raw_items.extend(parsed[key])
                            break
                    else:
                        raw_items.append(parsed)
            except Exception as e:
                errors.append(f"json_payload 파싱 실패: {e}")
        elif isinstance(json_payload, (list, dict)):
            if isinstance(json_payload, list):
                raw_items.extend(json_payload)
            else:
                raw_items.append(json_payload)

    if isinstance(documents, list):
        raw_items.extend(documents)

    if isinstance(texts, list):
        raw_items.extend(texts)

    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        doc = _normalize_external_document(
            item,
            default_source=default_source,
            default_category=default_category,
            idx=idx,
        )
        if doc is not None:
            normalized.append(doc)

    return normalized, errors


def _resolve_faiss_dir(namespace: Optional[str] = None) -> str:
    ns = _slugify_topic(namespace or "", fallback="")
    if not ns:
        return str(_DEFAULT_FAISS_DIR)
    return str(_DEFAULT_FAISS_DIR.parent / f"faiss_quiz_rag_{ns}")


def _parse_n_m_safe(user_text: str) -> Tuple[int, int]:
    spec = get_quiz_type_spec("csat_passage_set")
    parser = spec.get("parse_n_m")
    if callable(parser):
        try:
            n_val, m_val = parser(user_text, default_n=5, default_m=1)
            return int(n_val), int(m_val)
        except Exception:
            pass
    return 5, 1


def _validate_record_for_import(
    rec: Any, fallback_topic: Optional[str] = None
) -> Tuple[bool, List[str], Dict[str, Any]]:
    errors: List[str] = []
    if not isinstance(rec, dict):
        return False, ["레코드가 dict 형태가 아닙니다."], {}

    norm = dict(rec)
    topic = str(norm.get("topic") or fallback_topic or "").strip()
    if not topic:
        errors.append("topic이 비어 있습니다.")
    else:
        norm["topic"] = _slugify_topic(topic, fallback="general")

    questions = norm.get("questions")
    if not isinstance(questions, list) or not questions:
        errors.append("questions는 1개 이상의 문항 리스트여야 합니다.")
    else:
        cleaned_qs: List[Dict[str, Any]] = []
        for idx, q in enumerate(questions):
            if not isinstance(q, dict):
                errors.append(f"questions[{idx}]가 dict가 아닙니다.")
                continue
            q_copy = dict(q)
            if not str(q_copy.get("stem") or "").strip():
                errors.append(f"questions[{idx}].stem이 비어 있습니다.")
            choices = q_copy.get("choices")
            is_essay = bool(norm.get("is_essay"))
            if choices is not None:
                if not isinstance(choices, list) or (not is_essay and len(choices) < 2):
                    errors.append(
                        f"questions[{idx}].choices는 2개 이상의 리스트여야 합니다."
                    )
                ans_idx = q_copy.get("answer_indices")
                if ans_idx is not None and isinstance(choices, list):
                    if not isinstance(ans_idx, list) or not ans_idx:
                        errors.append(
                            f"questions[{idx}].answer_indices는 비어 있지 않은 리스트여야 합니다."
                        )
                    else:
                        for v in ans_idx:
                            if (
                                not isinstance(v, int)
                                or isinstance(v, bool)
                                or not (1 <= v <= len(choices))
                            ):
                                errors.append(
                                    f"questions[{idx}].answer_indices 값 `{v}`가 범위를 벗어났습니다."
                                )
            if is_essay or not choices:
                has_ans = bool(str(q_copy.get("answer") or "").strip())
                has_rubric = bool(norm.get("rubric"))
                if not has_ans and not has_rubric:
                    errors.append(
                        f"questions[{idx}] 서술형/주관식 문항에는 answer 또는 rubric이 필요합니다."
                    )
            cleaned_qs.append(q_copy)
        norm["questions"] = cleaned_qs

    if not str(norm.get("quiz_id") or "").strip():
        norm["quiz_id"] = f"quiz_{uuid.uuid4().hex[:10]}"

    return len(errors) == 0, errors, norm


@mcp.tool()
def route_quiz_tool_tool(
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    """자연어 요청을 QUIZ 전용 라우터로 분석해 적절한 QUIZ MCP 도구와 인자를 반환합니다."""
    return route_quiz_tool(user_text=user_text, context=context, top_k=top_k)


@mcp.tool()
def generate_quiz_from_sources_tool(
    user_text: str,
    topic: Optional[str] = None,
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Optional[Any] = None,
    file_path: Optional[str] = None,
    source_name: str = "external_source",
    question_type: Optional[str] = None,
    custom_rubric: Optional[List[str]] = None,
    llm_rule: Optional[str] = None,
    limit: int = 4,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
    rag_namespace: Optional[str] = None,
) -> Dict[str, Any]:
    """외부 텍스트/문서/JSON/파일 또는 기존 RAG/외부 조회기를 바탕으로 퀴즈를 생성하고 PROJECT에 저장합니다."""
    ext_docs, input_errors = _load_external_inputs(
        texts=texts,
        documents=documents,
        json_payload=json_payload,
        file_path=file_path,
        default_source=source_name,
        default_category=topic or "일반",
    )

    parsed_n, parsed_m = _parse_n_m_safe(user_text)
    final_n = int(num_choices) if num_choices is not None else parsed_n
    final_m = int(num_correct) if num_correct is not None else parsed_m
    resolved_topic = _slugify_topic(
        topic or source_name or "general_quiz", fallback="general_quiz"
    )

    def _fetch_sources(kw: Optional[str], lim: int) -> List[Dict[str, Any]]:
        if ext_docs:
            if rag_namespace:
                store = FAISSHybridRAGStore(index_dir=_resolve_faiss_dir(rag_namespace))
                store.ensure_schema()
                existing = store.get_indexed_keys()
                pending = [d for d in ext_docs if _article_doc_key(d) not in existing]
                if pending:
                    store.upsert_articles(pending)
                hits = store.hybrid_search(
                    query_text=user_text or (kw or ""),
                    keyword=kw,
                    top_k=max(lim * 3, 12),
                )
                if hits:
                    return hits[:lim]
            return ext_docs[:lim]

        if _EXTERNAL_ARTICLES_FETCH_FN is not None:
            return _EXTERNAL_ARTICLES_FETCH_FN(kw, lim, user_text)

        store = FAISSHybridRAGStore(index_dir=_resolve_faiss_dir(rag_namespace))
        store.ensure_schema()
        hits = store.hybrid_search(
            query_text=user_text or (kw or ""),
            keyword=kw,
            top_k=max(lim * 3, 12),
        )
        return hits[:lim]

    result = generate_and_save_quiz_with_graph(
        user_text=user_text,
        fetch_articles_fn=_fetch_sources,
        llm_call_fn=_default_llm_call,
        dbms=quiz_dbms,
        keyword=topic,
        question_type=question_type,
        custom_rubric=custom_rubric,
        llm_rule=llm_rule,
        limit=max(1, int(limit or 4)),
        num_choices=final_n,
        num_correct=final_m,
    )

    rec = dict(result.get("quiz_record") or {})
    if rec and not result.get("aborted") and not rec.get("aborted_no_articles"):
        if not rec.get("topic"):
            rec["topic"] = resolved_topic
        saved_path = quiz_dbms.save_quiz(topic=rec["topic"], quiz_record=rec)
        result["saved_path"] = saved_path
        result["quiz_record"] = rec

    return {
        "status": "aborted" if result.get("aborted") else "ok",
        "topic": rec.get("topic") or resolved_topic,
        "quiz_id": rec.get("quiz_id"),
        "saved_path": result.get("saved_path"),
        "source_count_used": len(result.get("articles") or []),
        "input_errors": input_errors,
        "warning": rec.get("rag_warning"),
        "quiz_record": rec,
    }


@mcp.tool()
def regenerate_quiz_tool(
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
    user_text: str = "기존 문제를 바탕으로 새로운 관점의 변형 문제를 만들어 줘.",
    target_format: Optional[str] = None,
    question_type: Optional[str] = None,
    num_choices: Optional[int] = None,
    num_correct: Optional[int] = None,
) -> Dict[str, Any]:
    """기존에 저장된 퀴즈 레코드를 기반으로 새로운 변형 퀴즈를 생성합니다."""
    records = quiz_dbms.select_quizzes(topic=topic, quiz_id=quiz_id)
    if not records:
        return {
            "status": "not_found",
            "message": f"대상 퀴즈를 찾지 못했습니다. (quiz_id={quiz_id}, topic={topic})",
        }

    source_quiz = records[-1]
    parsed_n, parsed_m = _parse_n_m_safe(user_text)
    regen_res = regenerate_quiz_from_record(
        source_quiz=source_quiz,
        user_text=user_text,
        llm_call_fn=_default_llm_call,
        dbms=quiz_dbms,
        target_format=target_format,
        question_type=question_type,
        num_choices=int(num_choices) if num_choices is not None else parsed_n,
        num_correct=int(num_correct) if num_correct is not None else parsed_m,
    )
    rec = regen_res.get("quiz_record") or {}
    return {
        "status": "aborted" if regen_res.get("aborted") else "ok",
        "source_quiz_id": source_quiz.get("quiz_id"),
        "new_quiz_id": rec.get("quiz_id"),
        "topic": rec.get("topic"),
        "saved_path": regen_res.get("saved_path"),
        "quiz_record": rec,
    }


@mcp.tool()
def index_external_documents_tool(
    texts: Optional[List[str]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    json_payload: Optional[Any] = None,
    file_path: Optional[str] = None,
    source_name: str = "external_source",
    category: str = "일반",
    rag_namespace: Optional[str] = None,
) -> Dict[str, Any]:
    """외부 텍스트/문서/JSON/파일을 FAISS 하이브리드 RAG 인덱스에 색인합니다."""
    docs, errors = _load_external_inputs(
        texts=texts,
        documents=documents,
        json_payload=json_payload,
        file_path=file_path,
        default_source=source_name,
        default_category=category,
    )
    if not docs:
        return {
            "status": "error",
            "indexed_count": 0,
            "errors": errors or ["색인할 유효한 문서가 없습니다."],
        }

    faiss_dir = _resolve_faiss_dir(rag_namespace)
    store = FAISSHybridRAGStore(index_dir=faiss_dir)
    store.ensure_schema()
    existing_keys = store.get_indexed_keys()
    pending = [d for d in docs if _article_doc_key(d) not in existing_keys]
    if pending:
        store.upsert_articles(pending)

    return {
        "status": "ok",
        "index_dir": faiss_dir,
        "total_parsed": len(docs),
        "newly_indexed": len(pending),
        "skipped_existing": len(docs) - len(pending),
        "errors": errors,
    }


@mcp.tool()
def sync_quiz_rag_index_tool(
    storage_mode: str = "sqlite",
    rag_namespace: Optional[str] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """FAISS 또는 PostgreSQL 기반 퀴즈 RAG 인덱스를 동기화합니다."""
    faiss_dir = _resolve_faiss_dir(rag_namespace)
    candidates, _ = _load_external_inputs(documents=documents)
    res = sync_rag_index_standalone(
        storage_mode=storage_mode,
        index_dir=faiss_dir,
        candidate_articles=candidates,
    )
    return {
        "status": "ok",
        "index_dir": faiss_dir,
        **res,
    }


@mcp.tool()
def list_quiz_topics_tool() -> Dict[str, Any]:
    """PROJECT 디렉터리에 저장된 퀴즈 주제 및 파일 목록을 반환합니다."""
    topics = quiz_dbms.list_topics()
    return {
        "status": "ok",
        "project_dir": str(_PROJECT_DIR),
        "topic_count": len(topics),
        "topics": topics,
    }


@mcp.tool()
def query_quizzes_tool(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    keyword: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    """저장된 퀴즈 레코드를 주제/ID/키워드로 조회합니다."""
    recs = quiz_dbms.select_quizzes(topic=topic, quiz_id=quiz_id)
    kw_low = (keyword or "").strip().lower()
    if kw_low:
        matched: List[Dict[str, Any]] = []
        for r in recs:
            blob = json.dumps(r, ensure_ascii=False).lower()
            if kw_low in blob:
                matched.append(r)
        recs = matched

    lim = max(1, int(limit or 20))
    sliced = recs[-lim:]
    return {
        "status": "ok",
        "count": len(sliced),
        "total_matched": len(recs),
        "records": sliced,
    }


@mcp.tool()
def import_quiz_records_tool(
    json_payload: Any,
    fallback_topic: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """외부 JSON 객체/배열/문자열을 검증한 뒤 PROJECT 저장소에 적재합니다."""
    if isinstance(json_payload, str):
        try:
            payload = json.loads(json_payload)
        except Exception as e:
            return {"status": "error", "message": f"JSON 파싱 실패: {e}"}
    else:
        payload = json_payload

    if isinstance(payload, dict):
        if isinstance(payload.get("records"), list):
            candidates = payload["records"]
        elif isinstance(payload.get("items"), list):
            candidates = payload["items"]
        elif "questions" in payload or "stem" in payload:
            candidates = [payload]
        else:
            return {
                "status": "error",
                "message": "records/items/questions 필드가 없는 JSON 객체입니다.",
            }
    elif isinstance(payload, list):
        candidates = payload
    else:
        return {"status": "error", "message": "지원하지 않는 JSON 최상위 구조입니다."}

    existing_ids = {
        str(item.get("quiz_id") or "")
        for item in quiz_dbms.select_quizzes()
        if isinstance(item, dict) and item.get("quiz_id")
    }

    inserted: List[str] = []
    skipped: List[str] = []
    rejected: List[Dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        ok, errs, norm_rec = _validate_record_for_import(
            cand, fallback_topic=fallback_topic
        )
        if not ok:
            rejected.append({
                "index": idx,
                "quiz_id": cand.get("quiz_id") if isinstance(cand, dict) else None,
                "errors": errs,
            })
            continue
        qid = norm_rec["quiz_id"]
        if qid in existing_ids and not overwrite:
            skipped.append(qid)
            continue
        quiz_dbms.save_quiz(topic=norm_rec["topic"], quiz_record=norm_rec)
        existing_ids.add(qid)
        inserted.append(qid)

    return {
        "status": "ok" if inserted else ("rejected" if rejected else "no_change"),
        "inserted_count": len(inserted),
        "inserted_ids": inserted,
        "skipped_duplicates": skipped,
        "rejected_count": len(rejected),
        "rejected": rejected,
    }


@mcp.tool()
def delete_quiz_tool(
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
    delete_all: bool = False,
) -> Dict[str, Any]:
    """quiz_id 또는 topic 기준으로 저장된 퀴즈를 삭제합니다."""
    if delete_all:
        all_recs = quiz_dbms.select_quizzes()
        deleted = 0
        for r in all_recs:
            qid = str(r.get("quiz_id") or "").strip()
            if qid and quiz_dbms.delete_quiz(qid):
                deleted += 1
        return {"status": "ok", "deleted_count": deleted, "mode": "all"}

    if quiz_id:
        ok = quiz_dbms.delete_quiz(quiz_id)
        return {
            "status": "ok" if ok else "not_found",
            "deleted_count": 1 if ok else 0,
            "quiz_id": quiz_id,
        }

    if topic:
        recs = quiz_dbms.select_quizzes(topic=topic)
        deleted = 0
        for r in recs:
            qid = str(r.get("quiz_id") or "").strip()
            if qid and quiz_dbms.delete_quiz(qid):
                deleted += 1
        return {
            "status": "ok",
            "deleted_count": deleted,
            "topic": topic,
        }

    return {
        "status": "error",
        "message": "quiz_id, topic, 또는 delete_all=True 중 하나를 지정해야 합니다.",
    }


@mcp.tool()
def export_quiz_bundle_tool(
    topics: Optional[List[str]] = None,
    template_style: str = "csat_2col",
    output_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """저장된 퀴즈를 문제집 번들 JSON 파일로 내보냅니다."""
    _PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    fname = _slugify_topic(
        output_filename or f"bundle_{template_style}",
        fallback=f"bundle_{template_style}",
    )
    if not fname.endswith(".json"):
        fname = f"{fname}.json"
    out_path = str(_PROJECT_DIR / fname)
    saved = quiz_dbms.export_bundle(
        export_path=out_path,
        topics=topics,
        template_style=template_style,
    )
    return {
        "status": "ok",
        "exported_path": saved,
        "template_style": template_style,
        "topics": topics,
    }


if __name__ == "__main__":
    mcp.run()