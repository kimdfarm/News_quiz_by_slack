from __future__ import annotations

from typing import Any, Dict, List, Tuple


def build_guide(rubric: List[str]) -> str:
    rubric_txt = " / ".join(rubric) if rubric else "핵심 용어·수치 정확성, 지문 사실 일치"
    return (
        "지문과 자료에 근거해 핵심 용어, 개념명, 기관·기술명 또는 핵심 수치 등 "
        "명확한 단답으로 답할 수 있는 주관식 1문항을 출제하세요. "
        f"choices는 빈 배열([])로 두고 모범 단답과 근거 해설을 제시하세요. (평가 기준: {rubric_txt})"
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
        stem = f"제시된 지문과 자료를 바탕으로 {topic or '해당 주제'}의 핵심 용어 또는 개념을 단답형으로 작성하세요."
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
    parsed["question_type"] = "short_answer"
    parsed["is_essay"] = True
    return parsed


def validate(quiz: Dict[str, Any]) -> Tuple[bool, str]:
    qs = quiz.get("questions") or []
    if not qs or not isinstance(qs[0], dict):
        return False, "단답형 문항이 비어 있습니다."
    q = qs[0]
    if q.get("choices"):
        return False, "단답형 주관식 문항에는 객관식 선택지(choices)를 넣지 마세요."
    if not str(q.get("answer") or "").strip():
        return False, "단답형 문항의 모범 정답(answer)이 비어 있습니다."
    return True, "양호"


TYPE_SPEC: Dict[str, Any] = {
    "name": "short_answer",
    "label": "단답형 주관식",
    "description": "지문과 자료의 핵심 용어, 개념, 수치, 명칭을 간결한 단답으로 작성하는 문항",
    "allow_choices": False,
    "is_essay": True,
    "max_choices": 0,
    "build_guide": build_guide,
    "normalize_record": normalize_record,
    "validate": validate,
}