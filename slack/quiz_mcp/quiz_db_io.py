from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from langchain_core.messages import HumanMessage

from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH
from QUIZ.hybrid_rag_store import sync_rag_index_standalone
from slack.llm_router import (
    clean_str_arg,
    extract_json,
    invoke_llm_with_fallback,
    resolve_positive_int_with_llm,
    unwrap_tool_args,
)
from slack.quiz_mcp.quiz_common import (
    _PROJECT_DIR,
    extract_urls_from_record,
    fetch_url_bytes,
    get_mcp_tools_fallback,
    normalize_article_url,
    quiz_dbms,
)
from slack.quiz_mcp.quiz_rag import get_quiz_rag_faiss_dir, read_storage_mode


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
        if (
            q_low == stem
            or q_low == t_name.lower()
            or q_low in stem
            or q_low in t_name.lower()
        ):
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
    LLM을 활용해 PROJECT DB 세부 의도(intent)와 대상 주제(topic)를 판별합니다.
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
            prefer_local=None,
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
            if llm_intent == "export_bundle" and llm_topic and not re.search(
                r"번들|bundle|전체|합본", text_clean.lower()
            ):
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


def download_slack_json_files(
    event: Dict[str, Any],
    client: Any,
    save_dir: Optional[str] = None,
) -> List[str]:
    """Slack 이벤트에 첨부된 .json 파일들을 로컬에 내려받고 저장 경로 목록을 반환합니다."""
    files = event.get("files") or []
    if not isinstance(files, list) or not files:
        return []

    base_dir = (
        Path(save_dir)
        if save_dir
        else (Path(__file__).resolve().parent.parent.parent / "cookie" / "uploaded_quizzes")
    )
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
            headers = {"Authorization": f"Bearer {bot_token}"} if bot_token else {}
            raw_bytes = fetch_url_bytes(dl_url, headers=headers, timeout=20)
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
        rec_urls = extract_urls_from_record(rec)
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
    safe_topic = (
        re.sub(r"[^A-Za-z0-9가-힣_-]+", "_", str(resolved_topic)).strip("_") or "quiz"
    )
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
    tools_mod = get_mcp_tools_fallback(mcp_tools)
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
            candidates = [normalize_article_url(a) for a in (bundle.get("articles") or [])]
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