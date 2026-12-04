from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

_THIS_FILE = Path(__file__).resolve()
_QUIZ_DIR = _THIS_FILE.parent.parent
_REPO_ROOT = _QUIZ_DIR.parent

for _p in (str(_REPO_ROOT), str(_QUIZ_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from QUIZ.llm_router import (
    clean_str_arg,
    extract_json,
    invoke_llm_with_fallback,
    unwrap_tool_args,
)

# 채널 / quiz_id / 스레드 문맥에서 LLM이 선택할 수 있는 MCP 도구 레지스트리
CHANNEL_THREAD_QUIZ_REGISTRY: List[Dict[str, Any]] = [
    {
        "tool": "grade_pending_submissions_by_id",
        "description": (
            "quiz_id에 저장된 제출 답안들을 채점합니다. "
            "이미 채점된 답안까지 다시 채점·재평가하려면 include_already_graded=true로 설정합니다."
        ),
        "intent_tags": [
            "채점",
            "평가",
            "재평가",
            "다시 평가",
            "다시 채점",
            "오답 확인",
            "제출한 답안 채점",
        ],
        "examples": [
            "제출한 문제 평가해줘",
            "이미 제출한 거 다시 평가해줘",
            "오답 여부 다시 확인해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "include_already_graded": "boolean",
            "topic": "string | null",
        },
    },
    {
        "tool": "set_quiz_grading_mode_by_id",
        "description": (
            "quiz_id 문제의 채점 모드를 'auto'(제출 즉시 채점) 또는 "
            "'batch'(누적 후 일괄 채점)로 변경합니다."
        ),
        "intent_tags": ["채점 모드", "모드 변경", "자동 채점", "일괄 채점", "auto", "batch"],
        "examples": [
            "채점 모드를 batch로 바꿔줘",
            "바로 채점되게 auto 모드로 설정해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "grading_mode": "auto | batch",
            "topic": "string | null",
        },
    },
    {
        "tool": "rewrite_quiz_by_id",
        "description": "기존 quiz_id 문제를 요청한 지시사항이나 형식·선지 조건에 맞춰 재작성합니다.",
        "intent_tags": ["재작성", "다시 만들어줘", "수정해줘", "형식 변경", "선지 변경"],
        "examples": ["이 문제 서술형으로 다시 만들어줘", "선지 4개로 수정해줘"],
        "schema": {
            "quiz_id": "string",
            "instruction": "string",
            "target_format": "essay | multiple_choice | null",
            "num_choices": "integer | null",
            "num_correct": "integer | null",
        },
    },
    {
        "tool": "feedback_quiz_by_id",
        "description": "quiz_id 문제의 해설·근거 피드백을 주거나 사용자 반박에 논리적으로 반박합니다.",
        "intent_tags": ["피드백", "반박", "근거", "왜 답인지"],
        "examples": ["정답 근거 피드백 줘", "이 선지가 정답이라는 반박에 반박해줘"],
        "schema": {
            "quiz_id": "string",
            "rebuttal_text": "string | null",
            "focus": "string | null",
        },
    },
    {
        "tool": "critique_quiz_by_id",
        "description": "quiz_id 문제의 논리적 허점, 모순, 선택지/해설 결함을 비평합니다.",
        "intent_tags": ["비평", "허점", "문제점", "결함", "검토"],
        "examples": ["이 문제 허점과 문제점 비평해줘"],
        "schema": {
            "quiz_id": "string",
            "critique_angle": "string | null",
        },
    },
    {
        "tool": "update_essay_grading_mode_by_id",
        "description": "서술형 quiz_id 문제의 채점 방식, 루브릭, 채점 지침, 만점 배점을 변경합니다.",
        "intent_tags": ["채점 기준", "평가 기준", "루브릭", "서술형 채점", "만점"],
        "examples": ["서술형 채점 기준을 근거 중심으로 바꿔줘", "만점을 30점으로 변경해줘"],
        "schema": {
            "quiz_id": "string",
            "grading_mode": "string",
            "rubric": "list[string] | null",
            "grading_instruction": "string | null",
            "max_score": "integer | null",
        },
    },
]

VALID_CHANNEL_THREAD_TOOLS = {item["tool"] for item in CHANNEL_THREAD_QUIZ_REGISTRY} | {"none"}


def route_channel_thread_quiz_with_llm(
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """llm_router.py와 동일한 방식으로 LLM이 채널/스레드 MCP 도구와 인자를 선택합니다."""
    clean_text = (user_text or "").strip()
    ctx = dict(context or {})
    if not clean_text:
        return {"tool": "none"}

    system_prompt = (
        "당신은 퀴즈 채널 및 스레드 요청을 처리하는 MCP 도구 라우터입니다.\n"
        "아래 도구 목록 중 사용자 요청 의도에 가장 잘 맞는 도구 1개와 인자를 JSON 객체 1개로만 출력하세요.\n"
        "판단 규칙:\n"
        "1. '다시 평가', '재평가', '다시 채점', '오답', '이미 제출한 거' 등 기존 제출 건을 다시 채점·확인하려는 뜻이면 "
        "grade_pending_submissions_by_id를 선택하고 include_already_graded=true로 설정하세요.\n"
        "2. 처음 채점/평가 요청이면 grade_pending_submissions_by_id를 선택하고 include_already_graded=false로 설정하세요.\n"
        "3. 채점 모드(auto/batch) 변경이면 set_quiz_grading_mode_by_id를 선택하세요.\n"
        "4. 마크다운, 코드블록, 설명 없이 순수 JSON 객체 1개만 출력하세요.\n\n"
        f"도구 목록:\n{json.dumps(CHANNEL_THREAD_QUIZ_REGISTRY, ensure_ascii=False)}"
    )

    payload = (
        f"사용자 요청: {clean_text}\n"
        f"연결 컨텍스트: {json.dumps(ctx, ensure_ascii=False, default=str)[:1500]}"
    )

    raw = invoke_llm_with_fallback(
        messages=[
            SystemMessage(content=system_prompt),
            HumanMessage(content=payload),
        ],
        temperature=0.0,
        max_tokens=900,
        prefer_local=None,
    )
    parsed = extract_json(raw or "")
    if not parsed or parsed.get("tool") not in VALID_CHANNEL_THREAD_TOOLS:
        return {"tool": "none"}

    tool_name = str(parsed.get("tool")).strip()
    if tool_name == "none":
        return {"tool": "none"}

    merged = unwrap_tool_args(parsed)
    merged["tool"] = tool_name

    # 문맥(quiz_id, channel_id, thread_ts, user_id) 주입
    for key in ("quiz_id", "channel_id", "thread_ts", "user_id"):
        if ctx.get(key) and not clean_str_arg(merged.get(key)):
            merged[key] = str(ctx[key]).strip()

    if tool_name == "grade_pending_submissions_by_id":
        merged["include_already_graded"] = bool(merged.get("include_already_graded"))

    return merged


def route_thread_quiz_tool(
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    """스레드 문맥 전용 라우터 진입점: LLM 라우터 판단 결과만 사용."""
    _ = top_k
    routed = route_channel_thread_quiz_with_llm(
        user_text=user_text,
        context=context,
    )
    if not isinstance(routed, dict):
        return {"tool": "none"}
    tool_name = str(routed.get("tool") or "").strip()
    if not tool_name or tool_name == "none":
        return {"tool": "none"}
    return routed