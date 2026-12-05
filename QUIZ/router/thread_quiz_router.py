from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple


# 스레드 퀴즈 도구별 허용 인자 및 기본값 정의 ("도구 틀")
THREAD_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "thread_rewrite_quiz": {
        "allowed_keys": {
            "thread_ts",
            "channel_id",
            "quiz_id",
            "instruction",
            "user_text",
            "parent_message_text",
            "target_format",
            "question_type",
            "num_choices",
            "num_correct",
            "topic",
        },
        "defaults": {},
    },
    "thread_feedback_quiz": {
        "allowed_keys": {
            "thread_ts",
            "channel_id",
            "quiz_id",
            "user_id",
            "rebuttal_text",
            "focus",
            "parent_message_text",
            "topic",
        },
        "defaults": {"user_id": "learner"},
    },
    "thread_critique_quiz": {
        "allowed_keys": {
            "thread_ts",
            "channel_id",
            "quiz_id",
            "user_id",
            "critique_angle",
            "parent_message_text",
            "topic",
        },
        "defaults": {"user_id": "learner"},
    },
    "thread_set_grading_mode": {
        "allowed_keys": {
            "thread_ts",
            "channel_id",
            "quiz_id",
            "grading_mode",
            "parent_message_text",
            "topic",
        },
        "defaults": {"grading_mode": "auto"},
    },
    "thread_submit_answer_message": {
        "allowed_keys": {
            "thread_ts",
            "channel_id",
            "quiz_id",
            "user_id",
            "user_answer",
            "selected_indices",
            "message_text",
            "grading_mode",
            "parent_message_text",
            "topic",
        },
        "defaults": {"user_id": "learner"},
    },
    "thread_grade_pending_submissions": {
        "allowed_keys": {
            "thread_ts",
            "channel_id",
            "quiz_id",
            "include_already_graded",
            "parent_message_text",
            "topic",
        },
        "defaults": {"include_already_graded": False},
    },
    "thread_update_essay_grading_mode": {
        "allowed_keys": {
            "thread_ts",
            "channel_id",
            "quiz_id",
            "grading_mode",
            "rubric",
            "grading_instruction",
            "max_score",
            "strictness",
            "parent_message_text",
            "topic",
        },
        "defaults": {"grading_mode": "rubric", "max_score": 100},
    },
    "grade_pending_submissions_by_id": {
        "allowed_keys": {
            "quiz_id",
            "user_id",
            "channel_id",
            "thread_ts",
            "include_already_graded",
            "user_text",
        },
        "defaults": {"include_already_graded": True},
    },
    "set_quiz_grading_mode_by_id": {
        "allowed_keys": {
            "quiz_id",
            "grading_mode",
            "thread_ts",
            "channel_id",
            "parent_message_text",
            "topic",
            "include_already_graded",
            "user_text",
        },
        "defaults": {"grading_mode": "auto", "include_already_graded": True},
    },
}

# 별칭(Alias) -> 표준 tool_name 매핑
TOOL_ALIASES: Dict[str, str] = {
    "rewrite_quiz_by_id": "thread_rewrite_quiz",
    "feedback_quiz_by_id": "thread_feedback_quiz",
    "critique_quiz_by_id": "thread_critique_quiz",
    "update_essay_grading_mode_by_id": "thread_update_essay_grading_mode",
}

# RAG 검색용 도구 카탈로그 (총 N개 후보 풀)
DEFAULT_TOOL_CATALOG: List[Dict[str, Any]] = [
    {
        "tool_name": "thread_rewrite_quiz",
        "description": "기존 퀴즈/지문을 바탕으로 문항 재작성, 문제 유형(서술형/객관식/단답형/OX) 변경, 보기/정답 수 조정을 수행합니다.",
        "keywords": ["재작성", "다시 만들", "수정", "바꿔", "변경", "서술형", "객관식", "단답형", "ox", "o/x", "지문"],
        "arg_hints": {
            "instruction": "사용자 재작성 지시문",
            "target_format": "essay | multiple_choice | short_answer | ox (선택)",
            "num_choices": "int (선택)",
            "num_correct": "int (선택)",
        },
    },
    {
        "tool_name": "thread_feedback_quiz",
        "description": "사용자 반박이나 문항 피드백을 기존 퀴즈 근거와 대조하여 논리적 피드백/반박을 생성합니다.",
        "keywords": ["반박", "피드백", "이의", "근거", "왜 답이", "설명해줘", "검증"],
        "arg_hints": {
            "rebuttal_text": "사용자 반박 또는 피드백 내용",
            "focus": "초점 영역 (선택)",
        },
    },
    {
        "tool_name": "thread_critique_quiz",
        "description": "퀴즈의 논리 구조, 지문 정합성, 선택지/정답, 해설의 허점을 비평합니다.",
        "keywords": ["비평", "허점", "문제점", "검토", "어색", "오류"],
        "arg_hints": {
            "critique_angle": "비평 관점/요청 문구",
        },
    },
    {
        "tool_name": "thread_submit_answer_message",
        "description": "스레드에서 사용자가 제출한 퀴즈 답안을 저장하고 필요 시 즉시 채점합니다.",
        "keywords": ["제출", "답은", "정답은", "풀어봤", "내 답", "선택지"],
        "arg_hints": {
            "user_answer": "제출 답안 문자열",
            "selected_indices": "list[int] (선택)",
            "message_text": "원본 메시지",
        },
    },
    {
        "tool_name": "thread_set_grading_mode",
        "description": "스레드 퀴즈의 채점 모드를 auto(즉시) 또는 batch(일괄)로 변경합니다.",
        "keywords": ["채점 모드", "자동 채점", "일괄 채점", "auto", "batch", "모드 변경"],
        "arg_hints": {
            "grading_mode": "auto | batch",
        },
    },
    {
        "tool_name": "thread_grade_pending_submissions",
        "description": "현재 스레드에 쌓인 미채점 제출 답안들을 채점합니다.",
        "keywords": ["미채점", "대기 답안", "스레드 채점", "모아둔 답안"],
        "arg_hints": {
            "include_already_graded": "bool",
        },
    },
    {
        "tool_name": "thread_update_essay_grading_mode",
        "description": "서술형 퀴즈의 채점 방식, 루브릭, 채점 기준, 만점, 엄격도를 갱신합니다.",
        "keywords": ["서술형 채점", "루브릭", "채점 기준", "만점", "엄격도"],
        "arg_hints": {
            "grading_mode": "rubric | llm | keyword 등",
            "rubric": "list[str] (선택)",
            "grading_instruction": "str (선택)",
            "max_score": "int",
        },
    },
    {
        "tool_name": "grade_pending_submissions_by_id",
        "description": "quiz_id 기준으로 제출 답안 채점 결과나 정오 평가를 조회/실행합니다.",
        "keywords": ["채점", "체점", "결과", "점수", "정답", "오답", "평가"],
        "arg_hints": {
            "quiz_id": "str",
            "include_already_graded": "bool",
            "user_text": "str",
        },
    },
    {
        "tool_name": "set_quiz_grading_mode_by_id",
        "description": "quiz_id 기준으로 채점 모드를 설정하고 개별 제출 답안의 정오를 확인합니다.",
        "keywords": ["id 채점 모드", "퀴즈 채점 모드", "정오 확인"],
        "arg_hints": {
            "quiz_id": "str",
            "grading_mode": "auto | batch",
            "include_already_graded": "bool",
        },
    },
]


def _tokenize_ko(text: str) -> set[str]:
    cleaned = re.sub(r"[^0-9a-zA-Z가-힣\s/]", " ", (text or "").lower())
    return {tok.strip() for tok in cleaned.split() if len(tok.strip()) >= 1}

import sys


def _log_router_step(msg: str) -> None:
    try:
        from slack.quiz_mcp.runtime import log_stderr

        log_stderr(msg)
    except Exception:
        print(msg, file=sys.stderr, flush=True)

def retrieve_top_k_tools_rag(
    *,
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    top_k: int = 4,
    catalog: Optional[List[Dict[str, Any]]] = None,
    retriever_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """1단계: RAG 기반으로 총 N개 후보 도구 중 상위 top_k개를 추출합니다."""
    k = max(1, int(top_k or 1))
    ctx = context or {}
    query_str = " ".join(
        part
        for part in [
            str(user_text or "").strip(),
            str(ctx.get("parent_message_text") or "").strip(),
        ]
        if part
    )

    if callable(retriever_fn):
        rag_hits = retriever_fn(query_str, k) or []
        normalized_hits: List[Dict[str, Any]] = []
        for hit in rag_hits[:k]:
            raw_name = str(hit.get("tool_name") or hit.get("tool") or "").strip()
            canon_name = TOOL_ALIASES.get(raw_name, raw_name)
            if canon_name in THREAD_TOOL_SCHEMAS:
                item = dict(hit)
                item["tool_name"] = canon_name
                normalized_hits.append(item)
        if normalized_hits:
            return normalized_hits

    pool = catalog or DEFAULT_TOOL_CATALOG
    q_lower = query_str.lower()
    q_tokens = _tokenize_ko(query_str)

    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    for idx, entry in enumerate(pool):
        t_name = str(entry.get("tool_name") or "").strip()
        if t_name not in THREAD_TOOL_SCHEMAS:
            continue

        score = 0.0
        for kw in entry.get("keywords") or []:
            kw_l = str(kw).lower()
            if kw_l and kw_l in q_lower:
                score += 3.0 if len(kw_l) >= 2 else 1.5

        doc_tokens = _tokenize_ko(f"{t_name} {entry.get('description', '')}")
        overlap = len(q_tokens & doc_tokens)
        score += float(overlap) * 0.8

        if t_name == "thread_rewrite_quiz" and any(
            w in q_lower for w in ("재작성", "서술형", "객관식", "단답형", "ox", "다시")
        ):
            score += 2.5

        scored.append((score, -idx, entry))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [dict(item[2], rag_score=item[0]) for item in scored[:k]]


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = str(raw_text or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _infer_target_format(text: str) -> Optional[str]:
    low = (text or "").lower()
    if "서술형" in low:
        return "essay"
    if "객관식" in low:
        return "multiple_choice"
    if "단답형" in low:
        return "short_answer"
    if "o/x" in low or re.search(r"\box\b", low):
        return "ox"
    return None


def fit_args_to_tool_schema(
    *,
    tool_name: str,
    raw_args: Optional[Dict[str, Any]],
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """3단계: LLM이 선택한 tool_name의 허용 스키마("도구 틀")에 맞춰 인자를 정규화합니다."""
    canon_tool = TOOL_ALIASES.get(str(tool_name or "").strip(), str(tool_name or "").strip())
    schema = THREAD_TOOL_SCHEMAS.get(canon_tool)
    if not schema:
        return {}

    allowed_keys: set[str] = set(schema["allowed_keys"])
    ctx = context or {}
    merged_source: Dict[str, Any] = dict(schema.get("defaults") or {})

    for k in ("thread_ts", "channel_id", "quiz_id", "user_id", "parent_message_text"):
        if ctx.get(k) is not None and str(ctx.get(k)).strip() != "":
            merged_source[k] = ctx.get(k)

    for k, v in (raw_args or {}).items():
        if v is not None:
            merged_source[k] = v

    if "user_text" in allowed_keys and not merged_source.get("user_text"):
        merged_source["user_text"] = user_text

    if canon_tool == "thread_rewrite_quiz":
        if not str(merged_source.get("instruction") or "").strip():
            merged_source["instruction"] = user_text
        if not merged_source.get("target_format"):
            inferred_fmt = _infer_target_format(user_text)
            if inferred_fmt:
                merged_source["target_format"] = inferred_fmt

    elif canon_tool == "thread_feedback_quiz":
        if not str(merged_source.get("rebuttal_text") or "").strip():
            merged_source["rebuttal_text"] = user_text

    elif canon_tool == "thread_critique_quiz":
        if not str(merged_source.get("critique_angle") or "").strip():
            merged_source["critique_angle"] = user_text

    elif canon_tool == "thread_submit_answer_message":
        if not str(merged_source.get("message_text") or "").strip():
            merged_source["message_text"] = user_text
        if not str(merged_source.get("user_answer") or "").strip():
            merged_source["user_answer"] = user_text

    elif canon_tool == "thread_set_grading_mode":
        mode_val = str(merged_source.get("grading_mode") or "").strip().lower()
        if mode_val not in ("auto", "batch"):
            merged_source["grading_mode"] = (
                "batch"
                if any(w in user_text.lower() for w in ("배치", "batch", "일괄"))
                else "auto"
            )

    return {k: v for k, v in merged_source.items() if k in allowed_keys and v is not None}


def select_tool_via_llm_from_topk(
    *,
    user_text: str,
    candidates: List[Dict[str, Any]],
    context: Optional[Dict[str, Any]] = None,
    llm_call_fn: Optional[Callable[[str, int], str]] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """2단계: RAG로 뽑힌 top_k 후보를 LLM이 판단하여 최종 tool_name과 arguments를 선택합니다."""
    if not candidates:
        return None, {}

    if callable(llm_call_fn):
        candidate_payload = [
            {
                "tool_name": c.get("tool_name"),
                "description": c.get("description"),
                "arg_hints": c.get("arg_hints") or {},
            }
            for c in candidates
        ]
        prompt = (
            "당신은 Slack 스레드 퀴즈 라우터입니다. 제공된 후보 도구(top_k) 중 사용자 요청을 가장 정확히 처리할 도구 1개를 선택하세요.\n"
            "반드시 JSON 객체 하나만 출력하세요.\n"
            '형식: {"tool_name": "<후보 중 하나 또는 none>", "arguments": { ... }}\n\n'
            f"[사용자 요청]\n{user_text}\n\n"
            f"[컨텍스트]\n{json.dumps(context or {}, ensure_ascii=False, default=str)[:1000]}\n\n"
            f"[RAG top_k 후보 도구]\n{json.dumps(candidate_payload, ensure_ascii=False, default=str)}"
        )
        raw = llm_call_fn(prompt, 600) or ""
        parsed = _extract_json_object(raw)
        chosen_raw = str(parsed.get("tool_name") or parsed.get("tool") or "").strip()
        chosen_tool = TOOL_ALIASES.get(chosen_raw, chosen_raw)
        valid_names = {c.get("tool_name") for c in candidates}
        if chosen_tool == "none":
            return None, {}
        if chosen_tool in valid_names:
            raw_args = (
                parsed.get("arguments")
                if isinstance(parsed.get("arguments"), dict)
                else {}
            )
            fitted_args = fit_args_to_tool_schema(
                tool_name=chosen_tool,
                raw_args=raw_args,
                user_text=user_text,
                context=context,
            )
            return chosen_tool, fitted_args

    top_tool = str(candidates[0].get("tool_name") or "").strip()
    if top_tool in THREAD_TOOL_SCHEMAS:
        return top_tool, fit_args_to_tool_schema(
            tool_name=top_tool,
            raw_args={},
            user_text=user_text,
            context=context,
        )
    return None, {}


def route_thread_quiz_tool_rag_llm(
    *,
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    top_k: int = 4,
    catalog: Optional[List[Dict[str, Any]]] = None,
    retriever_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
    llm_call_fn: Optional[Callable[[str, int], str]] = None,
) -> Dict[str, Any]:
    """1) RAG top_k 추출 -> 2) LLM tool_name 선택 -> 3) 도구 틀에 맞춰 args 정규화."""
    clean_text = str(user_text or "").strip()
    _log_router_step(f"[ROUTER][1-RAG] query={clean_text!r} top_k={top_k}")

    top_candidates = retrieve_top_k_tools_rag(
        user_text=clean_text,
        context=context,
        top_k=top_k,
        catalog=catalog,
        retriever_fn=retriever_fn,
    )
    cand_summary = [
        f"{c.get('tool_name')}({round(float(c.get('rag_score', 0.0)), 2)})"
        for c in top_candidates
    ]
    _log_router_step(f"[ROUTER][1-RAG][TOP_K] candidates={cand_summary}")

    selected_tool, fitted_args = select_tool_via_llm_from_topk(
        user_text=clean_text,
        candidates=top_candidates,
        context=context,
        llm_call_fn=llm_call_fn,
    )
    _log_router_step(f"[ROUTER][2-LLM] selected_tool={selected_tool or 'none'}")

    if not selected_tool:
        _log_router_step("[ROUTER][3-SCHEMA] skipped (no tool selected)")
        return {"tool": "none"}

    _log_router_step(
        f"[ROUTER][3-SCHEMA] tool={selected_tool} fitted_args={json.dumps(fitted_args, ensure_ascii=False, default=str)}"
    )
    return {
        "tool": selected_tool,
        **fitted_args,
        "_rag_top_k_tools": [c.get("tool_name") for c in top_candidates],
    }

def route_thread_quiz_tool(
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    *,
    top_k: int = 4,
    catalog: Optional[List[Dict[str, Any]]] = None,
    retriever_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
    llm_call_fn: Optional[Callable[[str, int], str]] = None,
) -> Dict[str, Any]:
    """thread_quiz_tools에서 호출하는 진입점."""
    effective_llm_fn = llm_call_fn
    if effective_llm_fn is None:
        try:
            from slack.quiz_mcp.runtime import default_llm_call

            effective_llm_fn = default_llm_call
        except Exception:
            effective_llm_fn = None

    return route_thread_quiz_tool_rag_llm(
        user_text=user_text,
        context=context,
        top_k=top_k,
        catalog=catalog,
        retriever_fn=retriever_fn,
        llm_call_fn=effective_llm_fn,
    )