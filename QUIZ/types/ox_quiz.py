from __future__ import annotations

from typing import Any, Dict, List, Tuple

from QUIZ.engine.engine_ox import OX_CHOICES, normalize_ox_record


def build_guide(rubric: List[str]) -> str:
    rubric_txt = " / ".join(rubric) if rubric else "지문 사실 일치 여부, 근거 정확성"
    return (
        "제시된 지문과 자료의 사실 관계에 근거해 참(O) 또는 거짓(X)을 판별하는 1문항을 출제하세요. "
        "진술문은 애매한 표현 대신 검증 가능한 명확한 명제로 작성하고, "
        f"choices는 반드시 {OX_CHOICES}로 구성하세요. (평가 기준: {rubric_txt})"
    )


def validate(quiz: Dict[str, Any]) -> Tuple[bool, str]:
    qs = quiz.get("questions") or []
    if not qs or not isinstance(qs[0], dict):
        return False, "OX 문항(questions[0])이 비어 있습니다."
    q = qs[0]
    choices = q.get("choices") or []
    if len(choices) != 2:
        return False, "OX 퀴즈는 반드시 2개의 선택지(O, X)를 가져야 합니다."
    ans_indices = q.get("answer_indices") or []
    if not ans_indices or ans_indices[0] not in (1, 2):
        return False, "OX 퀴즈의 정답 번호(answer_indices)는 [1] 또는 [2]여야 합니다."
    return True, "양호"


TYPE_SPEC: Dict[str, Any] = {
    "name": "ox_quiz",
    "label": "OX 진위 판별형",
    "description": "지문과 자료의 사실 관계를 바탕으로 참(O)과 거짓(X)을 판별하는 진위형 문항",
    "allow_choices": True,
    "is_essay": False,
    "min_choices": 2,
    "max_choices": 2,
    "default_choices": 2,
    "default_correct": 1,
    "circle_nums": ["①", "②"],
    "build_guide": build_guide,
    "normalize_record": lambda parsed, num_choices=2, num_correct=1, topic="": normalize_ox_record(
        parsed, topic=topic
    ),
    "validate": validate,
}