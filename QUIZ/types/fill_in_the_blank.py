from __future__ import annotations

from typing import Any, Dict, List, Tuple


def build_guide(rubric: List[str]) -> str:
    rubric_txt = " / ".join(rubric) if rubric else "문맥 논리 부합성, 핵심 개념 정확성"
    return (
        "지문과 자료의 논리 흐름상 핵심 개념·원리·조건이 들어갈 자리를 빈칸 `(    )`으로 비워두고 "
        "문맥을 통해 알맞은 내용을 추론해 적는 주관식 1문항을 출제하세요. "
        f"choices는 빈 배열([])로 두고 모범 정답과 추론 근거 해설을 작성하세요. (평가 기준: {rubric_txt})"
    )


def normalize_record(
    parsed: Dict[str, Any],
    num_choices: int = 0,
    num_correct: int = 0,
    topic: str = "",
) -> Dict[str, Any]:
    qs = parsed.get("questions") or []
    first_q = dict(qs[0]) if qs and isinstance(qs[0], dict) else {"number": 1}
    stem = str(first_q.get("stem") or "").strip()
    if not stem:
        stem = f"제시된 지문을 바탕으로 {topic or '핵심 개념'} 관련 빈칸 (    )에 들어갈 내용을 추론해 작성하세요."
    first_q.update({
        "number": 1,
        "stem": stem,
        "choices": [],
        "num_choices": 0,
        "num_correct": 0,
        "answer_indices": [],
        "answer_index": None,
    })
    parsed["questions"] = [first_q]
    parsed["question_type"] = "fill_in_the_blank"
    parsed["is_essay"] = True
    return parsed


def validate(quiz: Dict[str, Any]) -> Tuple[bool, str]:
    qs = quiz.get("questions") or []
    if not qs or not isinstance(qs[0], dict):
        return False, "빈칸 추론 문항이 비어 있습니다."
    q = qs[0]
    if q.get("choices"):
        return False, "빈칸 추론 주관식 문항에는 객관식 선택지(choices)를 넣지 마세요."
    if not str(q.get("answer") or "").strip():
        return False, "빈칸 추론 문항의 모범 정답(answer)이 비어 있습니다."
    return True, "양호"


TYPE_SPEC: Dict[str, Any] = {
    "name": "fill_in_the_blank",
    "label": "빈칸 추론형",
    "description": "지문의 문맥과 논리 구조를 파악해 빈칸에 들어갈 핵심 개념이나 표현을 추론하는 문항",
    "allow_choices": False,
    "is_essay": True,
    "max_choices": 0,
    "build_guide": build_guide,
    "normalize_record": normalize_record,
    "validate": validate,
}