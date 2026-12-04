from typing import Any, Dict


def _validate_essay_no_choices(quiz: Dict[str, Any]) -> tuple[bool, str]:
    if any(q.get("choices") for q in (quiz.get("questions") or [])):
        return False, "서술형 문제에 객관식 선지(choices)가 포함되어 있습니다."
    return True, ""


TYPE_SPEC: Dict[str, Any] = {
    "name": "cause_effect_essay",
    "label": "원인·인과 분석 서술형",
    "is_essay": True,
    "allow_choices": False,
    "description": "지문 속 핵심 현상의 배경·원인과 파급 결과를 인과관계 중심으로 서술하는 유형",
    "build_guide": lambda rubric: (
        "원인·인과 분석 서술형 1문항을 만드세요. "
        "지문에 제시된 사건이나 변화가 발생한 원인과 그로 인한 결과·파급효과를 논리적으로 연결해 설명하도록 출제하세요. "
        "지문에 없는 외부 사실을 단정하지 않게 하세요. "
        f"적용할 채점 기준: {rubric}. "
        "서술형이므로 choices는 반드시 빈 배열([])로 두고 객관식 선지를 절대 만들지 마세요."
    ),
    "validate": _validate_essay_no_choices,
}