from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def extract_quiz_record(payload_or_result: Dict[str, Any]) -> Dict[str, Any]:
    """invoke_mcp_quiz_tool 반환값이나 generate_and_save_quiz_with_graph 결과에서 quiz_record를 추출합니다."""
    if not isinstance(payload_or_result, dict):
        return {}
    res = payload_or_result.get("result") if isinstance(payload_or_result.get("result"), dict) else payload_or_result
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

# slack_quiz_ui_kit.py에서 options[i]["value"] 만드는 부분을 아래 헬퍼로 감싸세요
def _make_short_option_value(quiz_id: str, choice_idx: int, topic: str = "") -> str:
    payload = {"qid": str(quiz_id)[:60], "i": int(choice_idx)}
    if topic:
        payload["t"] = str(topic)[:20]
    val = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return val[:150]

def _trim_slack_text(text: str, limit: int = 2900) -> str:
    s = (text or "").strip()
    if len(s) <= limit:
        return s
    return s[: limit - 3].rstrip() + "..."


def build_quiz_slack_blocks(
    quiz_record: Dict[str, Any],
    *,
    tool_name: str = "generate_quiz",
    saved_path: Optional[str] = None,
    ls_project: Optional[str] = None,
) -> Dict[str, Any]:
    """퀴즈 JSON 레코드를 바탕으로 Slack Block Kit(blocks + fallback text)을 생성합니다."""
    rec = quiz_record or {}
    quiz_id = str(rec.get("quiz_id") or "-")
    title = str(rec.get("title") or "생성된 퀴즈")
    topic = str(rec.get("topic") or "-")
    qtype = str(rec.get("question_type") or "quiz")
    passage = str(rec.get("passage") or "").strip()
    file_path = str(saved_path or rec.get("saved_path") or "").strip()
    project_name = str(ls_project or rec.get("ls_project") or ((rec.get("langsmith") or {}).get("project_name")) or "").strip()

    q_list = rec.get("questions") or []
    first_q = q_list[0] if q_list and isinstance(q_list[0], dict) else {}
    stem = str(first_q.get("stem") or rec.get("question") or "제시된 지문을 읽고 질문에 답하세요.").strip()
    raw_choices = first_q.get("choices") or []
    choices = [str(c).strip() for c in raw_choices if isinstance(c, str) and str(c).strip()]

    is_essay = bool(rec.get("is_essay")) or (len(choices) == 0)

    meta_parts = [f"*[퀴즈 생성 완료]* `{title}`", f"• 유형: `{qtype}` | 주제: *{topic}* | ID: `{quiz_id}`"]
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
                    "text": _trim_slack_text(f"> {passage.replace(chr(10), chr(10) + '> ')}", 2950),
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

    state_meta = json.dumps(
        {
            "quiz_id": quiz_id,
            "topic": topic,
            "question_type": qtype,
            "saved_path": file_path,
            "is_essay": is_essay,
        },
        ensure_ascii=False,
    )[:2000]

    if not is_essay and choices:
        options = [
            {
                "text": {"type": "plain_text", "text": _trim_slack_text(choice_label, 75)},
                "value": str(idx),
            }
            for idx, choice_label in enumerate(choices[:10])
        ]
        blocks.append(
            {
                "type": "actions",
                "block_id": f"mc_choice_block_{quiz_id}",
                "elements": [
                    {
                        "type": "radio_buttons",
                        "action_id": "quiz_choice_select",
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
    else:
        rubric_list = rec.get("rubric") or []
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
                        "action_id": "quiz_essay_modal_open",
                        "text": {"type": "plain_text", "text": "✍️ 서술형 답안 작성 및 제출"},
                        "style": "primary",
                        "value": state_meta,
                    }
                ],
            }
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