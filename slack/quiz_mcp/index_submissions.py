from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Dict, List, Optional
from slack.quiz_mcp.langsmith_feedback import traced_grading_explanation
from QUIZ.engine.engine_essay import grade_essay_submission
from QUIZ.storage.quiz_grader import grade_quiz_submission
from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from slack.quiz_mcp.runtime import default_llm_call, find_quiz_record, get_core_dbms, log_stderr

RECENT_SUBMISSIONS: Dict[tuple[str, str], Dict[str, Any]] = {}
QUIZ_ID_PATTERN = re.compile(r"\b(quiz_[A-Za-z0-9_-]+)\b")


def extract_quiz_id_from_text(text: Optional[str]) -> str:
    m = QUIZ_ID_PATTERN.search(str(text or ""))
    return m.group(1) if m else ""


def parse_created_at_ts(meta: Dict[str, Any], ts_key: str) -> float:
    created_raw = str((meta or {}).get("created_at") or "").strip()
    if created_raw:
        try:
            dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            pass
    try:
        return float(ts_key)
    except Exception:
        return 0.0


def stamp_and_normalize_threads(
    idx_data: Dict[str, Any],
    *,
    target_quiz_id: Optional[str] = None,
    target_channel_id: Optional[str] = None,
    active_ts: Optional[str] = None,
) -> Optional[str]:
    threads = idx_data.get("threads")
    if not isinstance(threads, dict) or not threads:
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    for ts_key, meta in threads.items():
        if not isinstance(meta, dict):
            continue
        if not str(meta.get("created_at") or "").strip():
            try:
                ts_dt = datetime.fromtimestamp(float(ts_key), tz=timezone.utc)
                meta["created_at"] = ts_dt.isoformat()
            except Exception:
                meta["created_at"] = now_iso

    groups: Dict[tuple[str, str], List[str]] = {}
    for ts_key, meta in threads.items():
        if not isinstance(meta, dict):
            continue
        qid = str(meta.get("quiz_id") or "").strip()
        if not qid:
            continue
        cid = str(meta.get("channel_id") or "").strip()
        groups.setdefault((cid, qid), []).append(str(ts_key).strip())

    returned_latest_ts: Optional[str] = None
    norm_qid = str(target_quiz_id or "").strip()
    norm_cid = str(target_channel_id or "").strip()
    norm_active_ts = str(active_ts or "").strip()

    for (g_cid, g_qid), ts_list in groups.items():
        ordered = sorted(
            ts_list,
            key=lambda k: parse_created_at_ts(threads.get(k) or {}, k),
            reverse=True,
        )
        latest_ts = ordered[0]
        if norm_active_ts and norm_active_ts in ordered and g_qid == norm_qid:
            if not norm_cid or g_cid == norm_cid:
                latest_ts = norm_active_ts

        for ts_key in ordered:
            meta = threads[ts_key]
            is_latest = ts_key == latest_ts
            meta["active"] = is_latest
            if is_latest:
                meta.pop("superseded_by", None)
                meta.pop("deactivated_at", None)
            else:
                meta["superseded_by"] = latest_ts
                meta.setdefault("deactivated_at", now_iso)

        if norm_qid and g_qid == norm_qid and (not norm_cid or g_cid == norm_cid):
            returned_latest_ts = latest_ts

    return returned_latest_ts


def bind_channel_quiz(
    dbms: QuizProjectDBMS,
    *,
    channel_id: Optional[str],
    quiz_id: str,
    topic: Optional[str] = None,
    thread_ts: Optional[str] = None,
) -> None:
    cid = str(channel_id or "").strip()
    qid = str(quiz_id or "").strip()
    if not cid or not qid or not os.path.exists(dbms.index_path):
        return
    try:
        idx_data = dbms._read_json(dbms.index_path)
        if not isinstance(idx_data, dict):
            return
        channels = idx_data.setdefault("channels", {})
        entry = channels.setdefault(cid, {})
        if isinstance(entry, dict):
            entry["channel_id"] = cid
            entry["quiz_id"] = qid
            if topic:
                entry["topic"] = topic
            if thread_ts:
                entry["latest_thread_ts"] = str(thread_ts).strip()
            entry["updated_at"] = datetime.now(timezone.utc).isoformat()
        dbms._atomic_write(dbms.index_path, idx_data)
    except Exception:
        pass


def get_channel_quiz_id(dbms: QuizProjectDBMS, channel_id: Optional[str]) -> str:
    cid = str(channel_id or "").strip()
    if not cid or not os.path.exists(dbms.index_path):
        return ""
    try:
        idx_data = dbms._read_json(dbms.index_path)
        if not isinstance(idx_data, dict):
            return ""
        channels = idx_data.get("channels") or {}
        c_meta = channels.get(cid)
        if isinstance(c_meta, dict) and str(c_meta.get("quiz_id") or "").strip():
            return str(c_meta["quiz_id"]).strip()

        threads = idx_data.get("threads") or {}
        matched = [
            (float(ts_k), str(m.get("quiz_id") or "").strip())
            for ts_k, m in threads.items()
            if isinstance(m, dict)
            and str(m.get("channel_id") or "").strip() == cid
            and str(m.get("quiz_id") or "").strip()
        ]
        if matched:
            matched.sort(key=lambda x: x[0], reverse=True)
            return matched[0][1]
    except Exception:
        pass
    return ""


def thread_submission_file_path(dbms: QuizProjectDBMS, quiz_id: str) -> str:
    safe_qid = re.sub(r'[\\/*?:"<>|]+', "_", str(quiz_id or "").strip()) or "unknown_quiz"
    sub_dir = os.path.join(dbms.base_dir, "submissions")
    os.makedirs(sub_dir, exist_ok=True)
    return os.path.join(sub_dir, f"{safe_qid}.json")


def read_thread_submissions_doc(dbms: QuizProjectDBMS, quiz_id: str) -> Dict[str, Any]:
    fp = thread_submission_file_path(dbms, quiz_id)
    now_iso = datetime.now(timezone.utc).isoformat()
    if os.path.exists(fp):
        try:
            data = dbms._read_json(fp)
            if isinstance(data, dict):
                data.setdefault("quiz_id", str(quiz_id).strip())
                data.setdefault("grading_mode", "auto")
                data.setdefault("messages", [])
                return data
        except Exception:
            pass
    return {
        "schema_version": "1.0",
        "quiz_id": str(quiz_id).strip(),
        "grading_mode": "auto",
        "created_at": now_iso,
        "updated_at": now_iso,
        "messages": [],
    }


def write_thread_submissions_doc(dbms: QuizProjectDBMS, quiz_id: str, doc: Dict[str, Any]) -> str:
    fp = thread_submission_file_path(dbms, quiz_id)
    doc["quiz_id"] = str(quiz_id).strip()
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    dbms._atomic_write(fp, doc)
    return fp


def grade_thread_single_answer(
    *,
    dbms: QuizProjectDBMS,
    rec: Dict[str, Any],
    user_id: str,
    user_answer: str,
    selected_indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    q_list = rec.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    choices = first_q.get("choices") or []
    is_mc = bool(choices) and not bool(rec.get("is_essay"))
    grading_policy = rec.get("grading_policy") or {}

    if is_mc:
        return grade_quiz_submission(
            quiz_record=rec,
            user_answer=user_answer,
            user_id=user_id,
            llm_call_fn=default_llm_call,
            selected_indices=selected_indices or None,
            dbms=dbms,
        )

    graded = grade_essay_submission(
        quiz_record=rec,
        user_answer=user_answer,
        llm_call_fn=default_llm_call,
    )
    if grading_policy:
        graded["applied_grading_policy"] = grading_policy
    return {
        "status": "ok",
        "mode": "essay",
        "user_id": user_id,
        "evaluation": graded,
    }


def synthesize_llm_grading_explanation(
    *,
    quiz_id: str,
    rec: Dict[str, Any],
    user_id: str,
    user_answer: str,
    raw_eval: Optional[Dict[str, Any]] = None,
) -> str:
    """제출 답안과 문제/지문/정답 자료를 바탕으로 LLM 정오 및 해설을 생성합니다."""
    questions = rec.get("questions") or []
    first_q = questions[0] if questions and isinstance(questions[0], dict) else {}

    context_payload = {
        "quiz_id": quiz_id,
        "title": rec.get("title") or "",
        "passage": rec.get("passage") or "",
        "question_stem": first_q.get("stem") or first_q.get("question") or "",
        "choices": first_q.get("choices") or [],
        "answer_indices": first_q.get("answer_indices") or first_q.get("answer_index"),
        "answer_text": first_q.get("answer") or "",
        "reference_explanation": first_q.get("explanation") or "",
        "rubric": rec.get("rubric") or [],
        "source_excerpts": rec.get("source_excerpts") or [],
        "learner_user_id": user_id or "learner",
        "submitted_answer": user_answer or "",
        "grader_raw": raw_eval or {},
    }

    prompt = (
        "당신은 퀴즈 채점 및 해설 추론 담당 AI입니다.\n"
        "제공된 [문제/지문/정답 자료]와 [제출 답안]을 대조하여 먼저 속으로 논리적으로 검증한 뒤, "
        "최종 결과만 한국어로 작성하세요.\n"
        "규칙:\n"
        "1. 정답이 무엇인지 명확히 밝히세요.\n"
        "2. 제출한 답안이 맞았는지 틀렸는지 판정하고, 틀렸다면 반드시 '~래서 틀렸습니다.' 또는 "
        "'~이기 때문에 틀렸습니다.'처럼 지문과 선지의 근거를 들어 이유를 설명하세요.\n"
        "3. 참고 해설이나 기존 채점 메시지에 앞뒤가 안 맞는 부분이 있으면 지문과 정답 기준으로 바로잡아 설명하세요.\n"
        "4. 불필요한 서론이나 장황한 잡담 없이 핵심만 깔끔하게 작성하세요.\n\n"
        f"[자료]\n{json.dumps(context_payload, ensure_ascii=False, default=str)[:4500]}"
    )

    llm_out = (default_llm_call(prompt, max_tokens=1200) or "").strip()
    if llm_out:
        return traced_grading_explanation(
            quiz_id=quiz_id,
            user_id=user_id or "learner",
            user_answer=user_answer or "",
            explanation_text=llm_out,
            raw_eval=raw_eval,
            quiz_record=rec,
        )

    ans_label = ", ".join(str(x) for x in (first_q.get("answer_indices") or [])) or str(first_q.get("answer") or "확인 필요")
    return (
        f"• 제출 답안: `{user_answer}`\n"
        f"• 정답: `{ans_label}`\n"
        f"• 해설: {str(first_q.get('explanation') or '해설 정보가 없습니다.')}"
    )


def record_quiz_submission(
    *,
    user_id: str,
    scope_key: str,
    quiz_record: Dict[str, Any],
    submission_type: str,
    selected_choices: Optional[List[str]] = None,
    essay_answer: Optional[str] = None,
) -> None:
    if not user_id:
        return
    entry = {
        "user_id": user_id,
        "scope_key": scope_key,
        "quiz_id": quiz_record.get("quiz_id"),
        "topic": quiz_record.get("topic"),
        "title": quiz_record.get("title"),
        "submission_type": submission_type,
        "selected_choices": selected_choices or [],
        "essay_answer": essay_answer or "",
        "quiz_record": quiz_record,
    }
    RECENT_SUBMISSIONS[(user_id, scope_key)] = entry
    RECENT_SUBMISSIONS[(user_id, "*")] = entry


def evaluate_recent_submission(
    *,
    user_id: str,
    channel_id: str = "",
    thread_ts: Optional[str] = None,
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
) -> str:
    candidate_keys = []
    if thread_ts and channel_id:
        candidate_keys.append((user_id, f"{channel_id}:{thread_ts}"))
    if channel_id:
        candidate_keys.append((user_id, channel_id))
    candidate_keys.append((user_id, "*"))

    sub = None
    for k in candidate_keys:
        if k in RECENT_SUBMISSIONS:
            sub = RECENT_SUBMISSIONS[k]
            break

    if not sub:
        return "아직 제출하신 퀴즈 답안 기록이 없어요. 먼저 객관식 선지를 선택해 제출하거나 서술형 답안을 제출해 주세요!"

    rec = sub.get("quiz_record") or {}
    if quiz_id and not rec:
        rec = find_quiz_record(get_core_dbms(), quiz_id=quiz_id, topic=topic) or {}

    questions = rec.get("questions") or []
    first_q = questions[0] if questions and isinstance(questions[0], dict) else {}
    title = rec.get("title") or rec.get("topic") or "퀴즈"
    explanation = str(first_q.get("explanation") or "").strip()

    if sub.get("submission_type") == "essay":
        ans_text = str(sub.get("essay_answer") or "").strip()
        graded = grade_essay_submission(
            quiz_record=rec,
            user_answer=ans_text,
            llm_call_fn=default_llm_call,
        )
        lines = [
            f"📊 *서술형 제출 평가 — {title}*",
            f"• 점수: *{graded.get('score', 0)} / {graded.get('max_score', 100)}점*",
            f"• 총평: {graded.get('summary_feedback', '')}",
        ]
        if graded.get("strengths"):
            lines.append("• 잘한 점: " + " / ".join(str(x) for x in graded["strengths"]))
        if graded.get("improvements"):
            lines.append("• 보완할 점: " + " / ".join(str(x) for x in graded["improvements"]))
        if graded.get("model_answer"):
            lines.append(f"• 모범 답안 요지: {graded['model_answer']}")
        return "\n".join(lines)

    selected = list(sub.get("selected_choices") or [])
    correct_indices = first_q.get("answer_indices") or []
    correct_answer_text = str(first_q.get("answer") or "").strip()
    choices = list(first_q.get("choices") or [])

    picked_nums: List[int] = []
    for item in selected:
        m = re.search(r"([1-9]|10)", str(item))
        if m:
            picked_nums.append(int(m.group(1)))

    target_nums = [int(x) for x in correct_indices if str(x).isdigit()]
    is_correct = bool(picked_nums) and (sorted(set(picked_nums)) == sorted(set(target_nums)))

    verdict = "✅ 정답입니다!" if is_correct else "❌ 오답입니다."
    lines = [
        f"📊 *객관식 제출 평가 — {title}*",
        f"• 판정: *{verdict}*",
        f"• 제출한 선택: {', '.join(selected) if selected else '(선택 정보 없음)'}",
        f"• 정답: {correct_answer_text or ', '.join(f'{n}번' for n in target_nums)}",
    ]
    if explanation:
        lines.append(f"• 해설: {explanation}")
    elif choices:
        lines.append("• 선지 참고:\n" + "\n".join(str(c) for c in choices))
    return "\n".join(lines)


def resolve_thread_quiz_context(
    *,
    thread_ts: Optional[str] = None,
    channel_id: Optional[str] = None,
    quiz_id: Optional[str] = None,
    parent_message_text: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, Any]:
    ts = str(thread_ts or "").strip()
    if not ts:
        return {
            "allowed": False,
            "error": "스레드(thread_ts)가 없는 메인 답변에서는 스레드 전용 quiz_id 도구를 실행할 수 없습니다.",
        }

    dbms = get_core_dbms()
    qid = str(quiz_id or "").strip()
    idx_data: Dict[str, Any] = {}
    if os.path.exists(dbms.index_path):
        try:
            loaded_idx = dbms._read_json(dbms.index_path)
            if isinstance(loaded_idx, dict):
                idx_data = loaded_idx
        except Exception:
            idx_data = {}

    threads_map = idx_data.get("threads") if isinstance(idx_data.get("threads"), dict) else {}

    if not qid and channel_id:
        qid = get_channel_quiz_id(dbms, channel_id)
    if not qid and ts in threads_map and isinstance(threads_map[ts], dict):
        qid = str(threads_map[ts].get("quiz_id") or "").strip()
    if not qid:
        qid = extract_quiz_id_from_text(parent_message_text)

    if not qid:
        existing_ts = list(threads_map.keys())[-5:] if threads_map else []
        log_stderr(
            f"[THREAD_CTX_MISS] ts={ts} channel={channel_id} "
            f"base_dir={dbms.base_dir} recent_thread_keys={existing_ts}"
        )
        return {
            "allowed": False,
            "thread_ts": ts,
            "error": f"스레드('{ts}')에 연결된 quiz_id가 없어 스레드 전용 도구를 실행하지 않습니다.",
        }

    rec = find_quiz_record(dbms, quiz_id=qid, topic=None) or find_quiz_record(dbms, quiz_id=qid, topic=topic)
    if not rec:
        return {
            "allowed": False,
            "thread_ts": ts,
            "quiz_id": qid,
            "error": f"스레드 quiz_id='{qid}'에 해당하는 퀴즈 레코드를 찾을 수 없습니다.",
        }

    resolved_topic = str(rec.get("topic") or topic or "general")
    try:
        dbms.save_quiz(
            topic=resolved_topic,
            quiz_record=rec,
            thread_ts=ts,
            channel_id=channel_id,
        )
    except Exception:
        pass

    bind_channel_quiz(
        dbms,
        channel_id=channel_id,
        quiz_id=qid,
        topic=resolved_topic,
        thread_ts=ts,
    )

    return {
        "allowed": True,
        "dbms": dbms,
        "quiz_id": qid,
        "thread_ts": ts,
        "channel_id": str(channel_id or "").strip(),
        "quiz_record": dict(rec),
    }