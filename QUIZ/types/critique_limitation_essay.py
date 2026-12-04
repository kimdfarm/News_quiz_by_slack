from typing import Any, Dict


def _validate_essay_no_choices(quiz: Dict[str, Any]) -> tuple[bool, str]:
    if any(q.get("choices") for q in (quiz.get("questions") or [])):
        return False, "서술형 문제에 객관식 선지(choices)가 포함되어 있습니다."
    return True, ""


TYPE_SPEC: Dict[str, Any] = {
    "name": "critique_limitation_essay",
    "label": "한계·보완점 분석 서술형",
    "is_essay": True,
    "allow_choices": False,
    "description": "지문 속 정책·전략·사례의 전제 조건이나 한계점과 보완 방향을 논증하는 서술형 유형",
    "build_guide": lambda rubric: (
        "한계·보완점 분석 서술형 1문항을 만드세요. "
        "지문에 나타난 전략·방안·사례의 기대 효과와 함께, 발생할 수 있는 한계점·부작용·보완 방향을 논리적으로 서술하도록 출제하세요. "
        "지문에 없는 사실을 단정하지 않도록 근거를 지문 안에 두세요. "
        f"적용할 채점 기준: {rubric}. "
        "서술형이므로 choices는 반드시 빈 배열([])로 두고 객관식 선지를 절대 만들지 마세요."
    ),
    "validate": _validate_essay_no_choices,
}