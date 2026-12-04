from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def extract_quiz_record(payload_or_result: Dict[str, Any]) -> Dict[str, Any]:
    """invoke_mcp_quiz_tool 반환값이나 generate_and_save_quiz_with_graph 결과에서 quiz_record를 추출합니다."""
    if not isinstance(payload_or_result, dict):
        return {}
    res = (
        payload_or_result.get("result")
        if isinstance(payload_or_result.get("result"), dict)
        else payload_or_result
    )
    if isinstance(res.get("quiz_record"), dict):
        rec = dict(res["quiz_record"])
        if res.get("saved_path") and not rec.get("saved_path"):
            rec["saved_path"] = res["saved_path"]
        if res.get("ls_project") and not rec.get("ls_project"):
            rec["ls_project"] = res["ls_project"]
        return rec
    if isinstance(res.get("quiz"), dict):
        return dict(res["quiz"])
    return dict(res)


def _make_short_option_value(quiz_id: str, choice_idx: int, topic: str = "") -> str:
    payload: Dict[str, Any] = {"qid": str(quiz_id)[:60], "i": int(choice_idx)}
    if topic:
        payload["t"] = str(topic)[:20]
    val = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return val[:150]


def _trim_slack_text(text: str, limit: int = 2900) -> str:
    s = (text or "").strip()
    if len(s) <= limit:
        return s
    return s[: limit - 3].rstrip() + "..."


def _build_state_meta(
    *,
    quiz_id: str,
    topic: str,
    qtype: str,
    file_path: str,
    is_essay: bool,
    num_correct: int,
) -> str:
    return json.dumps(
        {
            "quiz_id": quiz_id,
            "topic": topic,
            "question_type": qtype,
            "saved_path": file_path,
            "is_essay": is_essay,
            "num_correct": num_correct,
        },
        ensure_ascii=False,
    )[:2000]


def _build_ox_blocks(
    quiz_id: str,
    choices: List[str],
    state_meta: str,
) -> List[Dict[str, Any]]:
    o_label = choices[0] if len(choices) >= 1 else "O (참)"
    x_label = choices[1] if len(choices) >= 2 else "X (거짓)"
    return [
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": "*OX 판별형* · 지문과 자료의 사실 관계에 근거해 참(O) 또는 거짓(X)을 선택하세요.",
                }
            ],
        },
        {
            "type": "actions",
            "block_id": f"ox_choice_block_{quiz_id}",
            "elements": [
                {
                    "type": "button",
                    "action_id": "quiz_ox_select_o",
                    "text": {"type": "plain_text", "text": _trim_slack_text(f"⭕ {o_label}", 75)},
                    "style": "primary",
                    "value": json.dumps(
                        {"meta": json.loads(state_meta), "choice_index": 0, "ox": "O"},
                        ensure_ascii=False,
                    )[:2000],
                },
                {
                    "type": "button",
                    "action_id": "quiz_ox_select_x",
                    "text": {"type": "plain_text", "text": _trim_slack_text(f"❌ {x_label}", 75)},
                    "style": "danger",
                    "value": json.dumps(
                        {"meta": json.loads(state_meta), "choice_index": 1, "ox": "X"},
                        ensure_ascii=False,
                    )[:2000],
                },
            ],
        },
    ]


def _build_mc_blocks(
    quiz_id: str,
    choices: List[str],
    num_correct: int,
    state_meta: str,
) -> List[Dict[str, Any]]:
    options = [
        {
            "text": {"type": "plain_text", "text": _trim_slack_text(choice_label, 75)},
            "value": str(idx),
        }
        for idx, choice_label in enumerate(choices[:10])
    ]
    is_multi = num_correct > 1
    selector_type = "checkboxes" if is_multi else "radio_buttons"
    action_id = "quiz_multi_choice_select" if is_multi else "quiz_choice_select"

    blocks: List[Dict[str, Any]] = []
    if is_multi:
        blocks.append(
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"*객관식 다답형* · 정답 *{num_correct}개*를 모두 체크한 뒤 제출하세요.",
                    }
                ],
            }
        )
    else:
        blocks.append(
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"*객관식 단일정답* · 선지 *{len(options)}개* 중 가장 알맞은 1개를 선택하세요.",
                    }
                ],
            }
        )

    blocks.append(
        {
            "type": "actions",
            "block_id": f"mc_choice_block_{quiz_id}",
            "elements": [
                {
                    "type": selector_type,
                    "action_id": action_id,
                    "options": options,
                }
            ],
        }
    )
    blocks.append(
        {
            "type": "actions",
            "block_id": f"mc_submit_block_{quiz_id}",
            "elements": [
                {
                    "type": "button",
                    "action_id": "quiz_choice_submit",
                    "text": {"type": "plain_text", "text": "✅ 답안 제출하기"},
                    "style": "primary",
                    "value": state_meta,
                }
            ],
        }
    )
    return blocks


def _build_subjective_blocks(
    *,
    qtype: str,
    quiz_id: str,
    rubric_list: Any,
    state_meta: str,
) -> List[Dict[str, Any]]:
    type_ui_map: Dict[str, Dict[str, str]] = {
        "fill_in_the_blank": {
            "badge": "*빈칸 추론형* · 문맥과 빈칸 위치를 확인하고 알맞은 표현을 추론해 입력하세요.",
            "action_id": "quiz_blank_modal_open",
            "btn_text": "🧩 빈칸 답안 입력하기",
        },
        "short_answer": {
            "badge": "*단답형 주관식* · 핵심 용어·개념·수치 위주로 간결하게 작성하세요.",
            "action_id": "quiz_short_modal_open",
            "btn_text": "⌨️ 단답 입력하기",
        },
        "multi_perspective": {
            "badge": "*관점 비교 서술형* · 비교 기준에 따라 입장 차이와 한계를 함께 논술하세요.",
            "action_id": "quiz_essay_modal_open",
            "btn_text": "⚖️ 관점 비교 답안 작성",
        },
        "essay": {
            "badge": "*일반 서술형* · 핵심 쟁점, 근거, 한계 및 대안을 논리적으로 서술하세요.",
            "action_id": "quiz_essay_modal_open",
            "btn_text": "✍️ 서술형 답안 작성 및 제출",
        },
    }
    ui_cfg = type_ui_map.get(
        qtype,
        {
            "badge": "*서술형 문항* · 문항 요구사항과 채점 기준에 맞춰 답안을 작성하세요.",
            "action_id": "quiz_essay_modal_open",
            "btn_text": "✍️ 서술형 답안 작성 및 제출",
        },
    )

    blocks: List[Dict[str, Any]] = [
        {
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": ui_cfg["badge"]}],
        }
    ]

    if isinstance(rubric_list, list) and rubric_list:
        rubric_lines = "\n".join(f"• {str(r)}" for r in rubric_list[:4])
        blocks.append(
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": _trim_slack_text(f"*채점 기준*\n{rubric_lines}", 1800),
                    }
                ],
            }
        )

    blocks.append(
        {
            "type": "actions",
            "block_id": f"essay_open_block_{quiz_id}",
            "elements": [
                {
                    "type": "button",
                    "action_id": ui_cfg["action_id"],
                    "text": {"type": "plain_text", "text": ui_cfg["btn_text"]},
                    "style": "primary",
                    "value": state_meta,
                }
            ],
        }
    )
    return blocks


def build_quiz_slack_blocks(
    quiz_record: Dict[str, Any],
    *,
    tool_name: str = "generate_quiz",
    saved_path: Optional[str] = None,
    ls_project: Optional[str] = None,
) -> Dict[str, Any]:
    """퀴즈 JSON 레코드를 바탕으로 문제 유형별 Slack Block Kit(blocks + fallback text)을 생성합니다."""
    rec = quiz_record or {}
    quiz_id = str(rec.get("quiz_id") or "-")
    title = str(rec.get("title") or "생성된 퀴즈")
    topic = str(rec.get("topic") or "-")
    qtype = str(rec.get("question_type") or "multiple_choice").strip()
    passage = str(rec.get("passage") or "").strip()
    file_path = str(saved_path or rec.get("saved_path") or "").strip()
    project_name = str(
        ls_project
        or rec.get("ls_project")
        or ((rec.get("langsmith") or {}).get("project_name"))
        or ""
    ).strip()

    q_list = rec.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    stem = str(
        first_q.get("stem") or rec.get("question") or "제시된 지문을 읽고 질문에 답하세요."
    ).strip()
    box_example = first_q.get("box_example") or rec.get("box_example")
    raw_choices = first_q.get("choices") or []
    choices = [
        str(c).strip()
        for c in raw_choices
        if isinstance(c, str) and str(c).strip()
    ]

    try:
        num_correct = max(1, int(first_q.get("num_correct") or 1))
    except (TypeError, ValueError):
        num_correct = 1

    is_essay = bool(rec.get("is_essay")) or (
        qtype not in ("ox_quiz", "multiple_choice", "csat_passage_set", "objective")
        and len(choices) == 0
    )

    meta_parts = [
        f"*[퀴즈 생성 완료]* `{title}`",
        f"• 유형: `{qtype}` | 주제: *{topic}* | ID: `{quiz_id}`",
    ]
    if file_path:
        meta_parts.append(f"• 저장 파일: `{file_path}`")
    if project_name:
        meta_parts.append(f"• LangSmith: `{project_name}`")

    blocks: List[Dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": _trim_slack_text("\n".join(meta_parts), 2900),
            },
        }
    ]

    if passage:
        blocks.append({"type": "divider"})
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": _trim_slack_text(
                        f"> {passage.replace(chr(10), chr(10) + '> ')}", 2950
                    ),
                },
            }
        )

    if box_example:
        box_text = (
            json.dumps(box_example, ensure_ascii=False, indent=2)
            if isinstance(box_example, (dict, list))
            else str(box_example)
        ).strip()
        if box_text:
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": _trim_slack_text(f"*<보기 / 조건>*\n```{box_text}```", 2900),
                    },
                }
            )

    blocks.append({"type": "divider"})
    blocks.append(
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": _trim_slack_text(f"*문항 1.* {stem}", 2900),
            },
        }
    )

    state_meta = _build_state_meta(
        quiz_id=quiz_id,
        topic=topic,
        qtype=qtype,
        file_path=file_path,
        is_essay=is_essay,
        num_correct=num_correct,
    )

    if qtype == "ox_quiz":
        blocks.extend(_build_ox_blocks(quiz_id, choices, state_meta))
    elif not is_essay and choices:
        blocks.extend(_build_mc_blocks(quiz_id, choices, num_correct, state_meta))
    else:
        blocks.extend(
            _build_subjective_blocks(
                qtype=qtype,
                quiz_id=quiz_id,
                rubric_list=rec.get("rubric"),
                state_meta=state_meta,
            )
        )

    fallback_lines = [
        f"[퀴즈 생성 완료] {title} (ID: {quiz_id}, 유형: {qtype})",
        f"지문: {passage[:300]}" if passage else "",
        f"문항: {stem}",
    ]
    if choices:
        fallback_lines.extend(choices[:5])

    return {
        "text": _trim_slack_text("\n".join(x for x in fallback_lines if x), 2900),
        "blocks": blocks,
        "quiz_record": rec,
    }