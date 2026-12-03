from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional
import uuid

from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS
from QUIZ.storage.quiz_postprocess import attach_top_level_source_urls, extract_urls_from_record
from QUIZ.rag.quiz_semantic_classifier import is_rebuttal_semantic
from QUIZ.types import get_quiz_type_spec


def _extract_json(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None


def extract_choice_numbers(user_answer: str, max_choices: int) -> List[int]:
    csat_spec = get_quiz_type_spec("csat_passage_set")
    extractor = csat_spec.get("extract_choice_numbers")
    if callable(extractor):
        return extractor(user_answer, max_choices=max_choices)

    circle_nums = csat_spec.get("circle_nums") or [
        "①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩"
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


def is_rebuttal_or_followup(text: str, threshold: float = 0.42) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if re.fullmatch(r"[①-⑩]|(?:[1-9]|10)\s*번?", t):
        return False
    is_reb, _, _ = is_rebuttal_semantic(t, threshold=threshold)
    return is_reb


def append_langsmith_event_to_record(
    quiz_record: Dict[str, Any],
    *,
    event_type: str,
    user_id: str,
    user_input: str,
    assistant_output: str,
    run_id: str,
    dbms: Optional[QuizProjectDBMS] = None,
) -> None:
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

    if dbms is not None and quiz_record.get("topic"):
        try:
            saved_file = dbms.save_quiz(topic=quiz_record["topic"], quiz_record=quiz_record)
            attach_top_level_source_urls(
                saved_file,
                list(quiz_record.get("source_urls") or []),
                quiz_record,
            )
        except Exception:
            pass


def build_dynamic_mc_feedback(
    ctx: Dict[str, Any],
    llm_call_fn: Callable[[str, int], Optional[str]],
) -> Optional[str]:
    quiz_record: Dict[str, Any] = ctx.get("quiz_record") or {}
    q: Dict[str, Any] = ctx.get("question") or {}
    choices: List[str] = ctx.get("choices") or []
    chosen_indices: List[int] = ctx.get("chosen_indices") or []
    answer_indices: List[int] = ctx.get("answer_indices") or []
    is_correct: bool = bool(ctx.get("is_correct"))

    chosen_items = [choices[i - 1] for i in chosen_indices if 1 <= i <= len(choices)]
    answer_items = [choices[i - 1] for i in answer_indices if 1 <= i <= len(choices)]

    prompt = (
        "당신은 한국어 객관식 퀴즈 채점 피드백 작성자입니다. 반드시 한국어로만 답하세요.\n"
        "사용자가 실제로 선택한 선지와 정답 선지를 지문 및 기본 해설에 근거해 직접 대조하여, "
        "'당신이 선택한 ~는 ~한 이유 때문에 맞습니다/틀렸습니다' 형태로 간결하고 정확하게 작성하세요.\n\n"
        f"지문:\n{str(quiz_record.get('passage') or '')[:1400]}\n\n"
        f"문항: {q.get('stem') or ''}\n"
        f"전체 선택지: {json.dumps(choices, ensure_ascii=False)}\n"
        f"사용자가 선택한 선지: {json.dumps(chosen_items, ensure_ascii=False)}\n"
        f"정답 선지: {json.dumps(answer_items, ensure_ascii=False)}\n"
        f"정답 여부: {'정답' if is_correct else '오답'}\n"
        f"참고 해설: {q.get('explanation') or ''}\n\n"
        "한국어 피드백 텍스트만 2~4문장으로 출력하세요:"
    )
    resp = llm_call_fn(prompt, 1200)
    return (resp or "").strip() or None


def grade_multiple_choice(
    quiz_record: Dict[str, Any],
    *,
    selected_indices: Optional[List[int]],
    raw_user_text: str,
    user_id: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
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
                dynamic_feedback_fn=lambda ctx: build_dynamic_mc_feedback(ctx, llm_call_fn),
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
        else extract_choice_numbers(raw_user_text, max_choices=n_cnt)
    )
    is_correct = chosen_list == ans_indices
    chosen_labels = ", ".join(choices[i - 1] for i in chosen_list)
    ans_labels = ", ".join(choices[i - 1] for i in ans_indices)
    return (
        f"<@{user_id}> 님의 답: *{chosen_labels}* | "
        f"{'⭕ 정답입니다!' if is_correct else f'❌ 오답입니다. 정답: *{ans_labels}*'}"
    )


def grade_quiz_submission(
    quiz_record: Dict[str, Any],
    *,
    user_answer: str,
    user_id: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
    selected_indices: Optional[List[int]] = None,
    dbms: Optional[QuizProjectDBMS] = None,
) -> Dict[str, Any]:
    """객관식/서술형 답안을 채점하고 기록을 남긴 뒤 결과 딕셔너리를 반환합니다."""
    q = (quiz_record.get("questions") or [{}])[0]
    choices = q.get("choices") or []
    is_mc = bool(choices) and not bool(quiz_record.get("is_essay"))
    run_id = str(uuid.uuid4())

    if is_mc:
        message = grade_multiple_choice(
            quiz_record=quiz_record,
            selected_indices=selected_indices,
            raw_user_text=user_answer,
            user_id=user_id,
            llm_call_fn=llm_call_fn,
        )
        append_langsmith_event_to_record(
            quiz_record,
            event_type="feedback",
            user_id=user_id,
            user_input=user_answer,
            assistant_output=message,
            run_id=run_id,
            dbms=dbms,
        )
        return {"status": "ok", "mode": "multiple_choice", "message": message, "run_id": run_id}

    ls_project = (quiz_record.get("langsmith") or {}).get("project_name")
    if ls_project:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = ls_project

    rubric = quiz_record.get("rubric") or []
    prompt = (
        "당신은 한국어 서술형 퀴즈 루브릭 채점관입니다. 반드시 한국어로 JSON만 답하세요.\n"
        "중요 규칙: is_true가 false이면 reason에 절대 '정답입니다', '일치합니다' 같은 표현을 쓰지 마세요.\n"
        f"문항: {q.get('stem')}\n"
        f"모범 핵심 요지: {q.get('answer')}\n"
        f"채점 기준: {json.dumps(rubric, ensure_ascii=False)}\n"
        f"제출자(<@{user_id}>) 답안: {user_answer}\n\n"
        '출력 형식: {"is_true": true, "score_text": "기준 충족/미충족", "reason": "판별 이유", "missing": []}'
    )
    raw = llm_call_fn(prompt, 1600) or ""
    parsed = _extract_json(raw) or {"is_true": False, "reason": raw.strip()}

    verdict_label = "참 (기준 충족)" if parsed.get("is_true") else "거짓 (기준 미충족)"
    lines = [
        f"<@{user_id}> 답안 판별: *{verdict_label}* ({parsed.get('score_text', '')})",
        f"• 근거: {parsed.get('reason', '')}",
    ]
    if parsed.get("missing"):
        lines.append(f"• 보완할 점: {', '.join(str(x) for x in parsed['missing'])}")
    message = "\n".join(lines)

    append_langsmith_event_to_record(
        quiz_record,
        event_type="feedback",
        user_id=user_id,
        user_input=user_answer,
        assistant_output=message,
        run_id=run_id,
        dbms=dbms,
    )
    return {
        "status": "ok",
        "mode": "essay",
        "is_true": bool(parsed.get("is_true")),
        "message": message,
        "run_id": run_id,
    }


def review_quiz_rebuttal(
    quiz_record: Dict[str, Any],
    *,
    user_message: str,
    user_id: str,
    llm_call_fn: Callable[[str, int], Optional[str]],
    dbms: Optional[QuizProjectDBMS] = None,
) -> Dict[str, Any]:
    """사용자 반박/재해석 요청을 문제 근거 JSON과 대조하여 논리적 검토 결과를 반환합니다."""
    topic = str(quiz_record.get("topic") or "general")
    quiz_id = str(quiz_record.get("quiz_id") or "")
    ls_project = (
        str((quiz_record.get("langsmith") or {}).get("project_name") or "").strip()
        or f"quiz-rebuttal-{topic}"
    )
    run_id = str(uuid.uuid4())

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = ls_project

    q_list = quiz_record.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    evidence_json = {
        "quiz_id": quiz_id,
        "topic": topic,
        "question_type": quiz_record.get("question_type"),
        "is_essay": bool(quiz_record.get("is_essay")),
        "title": quiz_record.get("title"),
        "passage": quiz_record.get("passage") or "",
        "question": {
            "stem": first_q.get("stem") or "",
            "choices": first_q.get("choices") or [],
            "answer_indices": first_q.get("answer_indices") or [],
            "answer": first_q.get("answer") or "",
            "explanation": first_q.get("explanation") or "",
        },
        "rubric": quiz_record.get("rubric") or [],
        "source_excerpts": quiz_record.get("source_excerpts") or [],
        "source_urls": extract_urls_from_record(quiz_record),
    }

    prompt = (
        "당신은 한국어 퀴즈 출제자이자 비문학 논증 검토관입니다. 반드시 한국어로만 작성하세요.\n"
        "제공된 문제 JSON(지문, 문항, 선택지, 정답, 해설, 채점 기준, 자료 요약)만을 근거로 "
        "사용자의 반박이나 재질문을 논리적으로 분석하고 반박/재해석 응답을 작성하세요.\n\n"
        "판단 및 작성 규칙:\n"
        "1. [근거 대조] 사용자 주장이 지문/자료 요약/해설/채점 기준에 부합하는지, 없는 전제·확대해석인지 구분하세요.\n"
        "2. [논리적 반박 또는 인정] 기존 정답·해설이 타당하면 반박의 허점을 짚어 방어하고, 실제 모순이나 해석 여지가 있으면 인정 후 보완 해석을 제시하세요.\n"
        "3. [형식] 핵심 판정 → 근거 대조 → 결론 순으로 명료하게 작성하세요.\n\n"
        f"[문제 근거 JSON]\n{json.dumps(evidence_json, ensure_ascii=False)[:3800]}\n\n"
        f"[사용자(<@{user_id}>) 반박/질문]\n{user_message}"
    )

    reply = (
        llm_call_fn(prompt, 2000)
        or "제공된 지문과 문제 근거를 대조해 보았으나 추가 반박/해석 결과를 생성하지 못했습니다."
    ).strip()

    append_langsmith_event_to_record(
        quiz_record,
        event_type="rebuttal",
        user_id=user_id,
        user_input=user_message,
        assistant_output=reply,
        run_id=run_id,
        dbms=dbms,
    )
    formatted = f"{reply}\n\n_🔎 LangSmith 추적: `{ls_project}` (`{run_id[:8]}`)_"
    return {
        "status": "ok",
        "message": formatted,
        "raw_reply": reply,
        "ls_project": ls_project,
        "run_id": run_id,
    }