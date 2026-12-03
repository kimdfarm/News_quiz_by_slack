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

_COMMON_QUIZ_GEN_SCHEMA: Dict[str, str] = {
    "user_text": "string",
    "channel_id": "string | null",
    "topic": "string | null",
    "keyword": "string | null",
    "category": "string | null",
    "texts": "list[string] | null",
    "documents": "list[object] | dict[string, any] | null",
    "data_dict": "dict[string, any] | null",
    "json_payload": "any | null",
    "file_path": "string | null",
    "source_name": "string | null",
    "storage_mode": "sqlite | postgres",
    "limit": "integer | null",
    "num_choices": "integer | null",
    "num_correct": "integer | null",
    "use_rag": "boolean | null",
    "rag_namespace": "string | null",
    "llm_rule": "string | null",
    "custom_rubric": "list[string] | null",
}

# 새 문제 유형을 확장할 때는 아래 리스트에 딕셔너리 1개씩만 추가하세요.
# tool 이름과 quiz_mcp_server.py의 함수명은 반드시 동일해야 합니다.
_QUIZ_TYPE_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "tool": "generate_multiple_choice_quiz",
        "question_type": "multiple_choice",
        "is_essay": False,
        "default_limit": 4,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "객관식(선지 선택형) 퀴즈를 생성하고 저장소에 저장합니다."
        ),
        "intent_tags": [
            "객관식 퀴즈",
            "선다형 문제",
            "보기형 퀴즈",
            "문서 기반 객관식",
            "RAG 객관식 생성",
        ],
        "examples": [
            "이 텍스트로 4지선다 퀴즈 만들어줘",
            "첨부한 문서 내용으로 객관식 문제 출제해줘",
            "반도체 주제로 객관식 퀴즈 생성해줘",
        ],
    },
    {
        "tool": "generate_short_answer_quiz",
        "question_type": "short_answer",
        "is_essay": True,
        "default_limit": 3,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "핵심 용어·개념·수치 등을 짧게 답하는 주관식(단답형) 퀴즈를 생성하고 "
            "저장소에 저장합니다."
        ),
        "intent_tags": [
            "주관식 퀴즈",
            "단답형 문제",
            "핵심어 문제",
            "문서 기반 주관식",
            "RAG 단답형 생성",
        ],
        "examples": [
            "이 자료로 주관식 단답형 퀴즈 만들어줘",
            "AI 문서 내용으로 주관식 문제 출제해줘",
        ],
    },
    {
        "tool": "generate_essay_quiz",
        "question_type": "essay",
        "is_essay": True,
        "default_limit": 5,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "쟁점 분석·원인·견해를 논리적으로 작성하는 서술형(논술형) 퀴즈를 생성하고 "
            "저장소에 저장합니다."
        ),
        "intent_tags": [
            "서술형 퀴즈",
            "논술형 문제",
            "견해 서술 문제",
            "문서 기반 서술형",
            "RAG 서술형 생성",
        ],
        "examples": [
            "첨부한 문서 내용으로 서술형 문제 출제해줘",
            "이 텍스트로 논술형 퀴즈 만들어줘",
        ],
    },
    {
        "tool": "generate_ox_quiz",
        "question_type": "ox_quiz",
        "is_essay": False,
        "default_limit": 3,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "진술의 참/거짓(O/X)을 판별하는 퀴즈를 생성하고 저장소에 저장합니다."
        ),
        "intent_tags": [
            "OX 퀴즈",
            "진위 판별 문제",
            "참거짓 퀴즈",
            "문서 기반 OX",
            "RAG 진위형 생성",
        ],
        "examples": [
            "이 문서 내용으로 OX 퀴즈 만들어줘",
            "제공한 텍스트 기반 참거짓 문제 출제해줘",
        ],
    },
    {
        "tool": "generate_fill_blank_quiz",
        "question_type": "fill_in_the_blank",
        "is_essay": True,
        "default_limit": 3,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "핵심 개념이나 문장의 빈칸을 채우는 빈칸 추론형 퀴즈를 생성하고 "
            "저장소에 저장합니다."
        ),
        "intent_tags": [
            "빈칸 퀴즈",
            "빈칸 추론 문제",
            "문장 완성 퀴즈",
            "문서 기반 빈칸형",
            "RAG 빈칸형 생성",
        ],
        "examples": [
            "이 텍스트로 빈칸 추론 퀴즈 만들어줘",
            "첨부 자료 핵심 개념 빈칸 문제 출제해줘",
        ],
    },
    {
        "tool": "generate_multi_perspective_quiz",
        "question_type": "multi_perspective",
        "is_essay": True,
        "default_limit": 6,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "복수 관점과 입장을 비교·논증하는 다각도 비교 서술형 퀴즈를 생성하고 "
            "저장소에 저장합니다."
        ),
        "intent_tags": [
            "다각도 비교 퀴즈",
            "관점 비교 문제",
            "논증 비교 퀴즈",
            "문서 기반 다각도형",
            "RAG 비교 논증 생성",
        ],
        "examples": [
            "이 자료들로 관점 비교 서술형 퀴즈 만들어줘",
            "여러 문서의 입장을 비교하는 논증 문제 출제해줘",
        ],
    },
]


def _build_quiz_type_tools() -> List[Dict[str, Any]]:
    built: List[Dict[str, Any]] = []
    for item in _QUIZ_TYPE_DEFINITIONS:
        built.append(
            {
                "tool": item["tool"],
                "description": item["description"],
                "intent_tags": list(item["intent_tags"]),
                "examples": list(item["examples"]),
                "schema": dict(_COMMON_QUIZ_GEN_SCHEMA),
                "_meta": {
                    "question_type": item["question_type"],
                    "is_essay": item["is_essay"],
                    "default_limit": item["default_limit"],
                },
            }
        )
    return built


QUIZ_TYPE_TOOLS: List[Dict[str, Any]] = _build_quiz_type_tools()
QUIZ_TYPE_META_BY_TOOL: Dict[str, Dict[str, Any]] = {
    entry["tool"]: entry["_meta"] for entry in QUIZ_TYPE_TOOLS
}
QUIZ_TYPE_META_BY_QTYPE: Dict[str, Dict[str, Any]] = {
    entry["_meta"]["question_type"]: {"tool": entry["tool"], **entry["_meta"]}
    for entry in QUIZ_TYPE_TOOLS
}

QUIZ_TOOL_REGISTRY: List[Dict[str, Any]] = [
    *QUIZ_TYPE_TOOLS,
    {
        "tool": "generate_quiz",
        "description": (
            "요청 내용이나 question_type에 맞춰 퀴즈를 생성하고 저장소에 저장합니다. "
            "유형이 명확히 지정되지 않았거나 범용 생성이 필요할 때 사용합니다."
        ),
        "intent_tags": ["퀴즈 생성", "문제 출제", "자동 퀴즈 생성"],
        "examples": ["이 주제로 퀴즈 만들어줘", "핵심 내용 기반 문제 출제해줘"],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA) | {"question_type": "string | null"},
    },
    {
        "tool": "regenerate_quiz",
        "description": (
            "기존에 저장된 퀴즈(quiz_id)를 바탕으로 관점이나 형식(객관식/서술형/선지 수)을 "
            "바꾼 변형 퀴즈를 새로 생성합니다."
        ),
        "intent_tags": ["퀴즈 재생성", "문제 변형", "다시 출제", "서술형으로 변환", "객관식으로 변환"],
        "examples": [
            "기존 AI 문제를 서술형으로 다시 만들어줘",
            "방금 문제 다른 관점으로 변형해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "user_text": "string",
            "topic": "string | null",
            "storage_mode": "sqlite | postgres | null",
            "target_format": "essay | multiple_choice | null",
            "question_type": "string | null",
            "num_choices": "integer | null",
            "num_correct": "integer | null",
        },
    },

    {
        "tool": "list_quizzes",
        "description": "저장된 퀴즈 목록을 조회합니다.",
        "intent_tags": ["퀴즈 목록", "주제 목록", "저장된 퀴즈 조회"],
        "examples": ["저장된 퀴즈 목록 보여줘", "AI 주제 퀴즈 목록 알려줘"],
        "schema": {
            "topic": "string | null",
            "limit": "integer",
        },
    },
    {
        "tool": "get_quiz_detail",
        "description": "quiz_id로 저장된 퀴즈의 상세 데이터를 조회합니다.",
        "intent_tags": ["퀴즈 상세", "특정 문제 조회", "퀴즈 내용 확인"],
        "examples": ["quiz_12345 상세 내용 보여줘"],
        "schema": {
            "quiz_id": "string",
            "topic": "string | null",
        },
    },
    {
        "tool": "list_quiz_types",
        "description": "등록된 퀴즈 유형 플러그인 목록과 메타데이터를 반환합니다.",
        "intent_tags": ["퀴즈 유형 목록", "지원 문제 유형", "플러그인 조회"],
        "examples": ["지원하는 퀴즈 유형 알려줘"],
        "schema": {},
    },
    {
        "tool": "query_quizzes",
        "description": "주제, quiz_id, 키워드로 저장된 퀴즈 레코드를 검색·조회합니다.",
        "intent_tags": ["퀴즈 조회", "문제 검색", "퀴즈 확인"],
        "examples": ["AI 관련 저장된 퀴즈 찾아줘", "quiz_12345 내용 보여줘"],
        "schema": {
            "topic": "string | null",
            "quiz_id": "string | null",
            "keyword": "string | null",
            "limit": "integer",
        },
    },
    {
        "tool": "import_quiz_records",
        "description": "외부 퀴즈 JSON 데이터를 검증한 뒤 저장소에 적재합니다.",
        "intent_tags": ["퀴즈 JSON 가져오기", "퀴즈 임포트", "문제 JSON 넣기"],
        "examples": ["이 퀴즈 JSON을 저장소에 넣어줘"],
        "schema": {
            "json_payload": "any",
            "fallback_topic": "string | null",
            "overwrite": "boolean",
        },
    },
    {
        "tool": "delete_quiz",
        "description": "quiz_id, topic 또는 전체 기준으로 저장된 퀴즈를 삭제합니다.",
        "intent_tags": ["퀴즈 삭제", "문제 지우기", "주제 퀴즈 삭제"],
        "examples": ["AI 주제 퀴즈 삭제해줘", "quiz_abc123 지워줘"],
        "schema": {
            "quiz_id": "string | null",
            "topic": "string | null",
            "delete_all": "boolean",
        },
    },
    {
        "tool": "export_quiz_bundle",
        "description": "저장된 퀴즈들을 문제집 번들 JSON 파일로 내보냅니다.",
        "intent_tags": ["번들 내보내기", "문제집 추출", "퀴즈 익스포트"],
        "examples": ["csat_2col 스타일로 퀴즈 번들 내보내줘"],
        "schema": {
            "topics": "list[string] | null",
            "template_style": "string",
            "output_filename": "string | null",
        },
    },
    {
        "tool": "generate_custom_quiz",
        "description": (
            "dict 형태로 여러 개 넣은 커스텀 데이터나 선택한 자료를 바탕으로 "
            "RAG 의존 없이 또는 병행하여 퀴즈를 생성합니다."
        ),
        "intent_tags": ["커스텀 데이터 퀴즈", "선택 자료 출제", "dict 데이터 퀴즈"],
        "examples": [
            "이 데이터 딕셔너리들로 커스텀 퀴즈 만들어줘",
            "선택한 자료들만 넣어서 문제 출제해줘",
        ],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA) | {"question_type": "string | null"},
    },
    {
        "tool": "generate_template_csat_quiz",
        "description": "수능 지문형 템플릿과 선택한 데이터(dict)로 객관식(M지선 N답형) 퀴즈를 생성합니다.",
        "intent_tags": ["수능 템플릿 퀴즈", "템플릿 객관식", "선택 데이터 지선다"],
        "examples": ["선택한 자료들로 수능형 6지선 2답형 만들어줘"],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA),
    },
    {
        "tool": "generate_template_comparison_quiz",
        "description": "관점 비교 템플릿과 선택한 데이터(dict)로 비교 서술형 퀴즈를 생성합니다.",
        "intent_tags": ["비교 템플릿 퀴즈", "관점 비교 템플릿", "선택 데이터 비교형"],
        "examples": ["이 자료들로 관점 비교 템플릿 퀴즈 만들어줘"],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA),
    },
    {
        "tool": "generate_template_ox_quiz",
        "description": "OX 진위 판별 템플릿과 선택한 데이터(dict)로 OX 퀴즈를 생성합니다.",
        "intent_tags": ["OX 템플릿 퀴즈", "참거짓 템플릿", "선택 데이터 OX"],
        "examples": ["이 자료들로 OX 템플릿 문제 만들어줘"],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA),
    },
    {
        "tool": "generate_custom_selected_quiz",
        "description": (
            "조회 선택 UI에서 직접 고른 데이터(최대 4개)나 data_dict·선택 자료를 "
            "RAG 검색 없이 직접 꺼내어 퀴즈를 생성하고 저장소에 저장합니다."
        ),
        "intent_tags": [
            "선택 데이터 직접 출제",
            "고른 자료로 문제 생성",
            "선택 UI 퀴즈",
            "최대 4개 선택 출제",
            "직접 꺼낸 데이터 퀴즈",
        ],
        "examples": [
            "선택한 뉴스로 문제 만들어줘",
            "고른 자료 꺼내서 객관식 퀴즈 내줘",
            "선택한 데이터로 OX 퀴즈 만들어줘",
        ],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA) | {"question_type": "string | null"},
    },
    {
        "tool": "generate_custom_quiz",
        "description": (
            "dict 형태로 여러 개 넣은 커스텀 데이터나 직접 선택한 자료를 꺼내어 "
            "RAG 의존 없이 또는 병행하여 퀴즈를 생성합니다."
        ),
        "intent_tags": [
            "커스텀 데이터 퀴즈",
            "선택 자료 출제",
            "dict 데이터 퀴즈",
            "직접 넣은 데이터 출제",
        ],
        "examples": [
            "이 데이터 딕셔너리들로 커스텀 퀴즈 만들어줘",
            "선택한 자료들만 꺼내서 문제 출제해줘",
        ],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA) | {"question_type": "string | null"},
    },
    {
        "tool": "generate_template_csat_quiz",
        "description": (
            "직접 꺼낸 선택 데이터(dict)를 바탕으로 수능 지문형 템플릿의 "
            "객관식(M지선 N답형, 최대 10지선다) 퀴즈를 생성합니다."
        ),
        "intent_tags": [
            "수능 템플릿 퀴즈",
            "템플릿 객관식",
            "선택 데이터 지선다",
            "직접 데이터 수능형",
        ],
        "examples": ["선택한 자료들로 수능형 6지선 2답형 만들어줘"],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA),
    },
    {
        "tool": "generate_template_comparison_quiz",
        "description": (
            "직접 꺼낸 선택 데이터(dict)를 바탕으로 다각도 관점 비교 템플릿의 "
            "비교 서술형 퀴즈를 생성합니다."
        ),
        "intent_tags": [
            "비교 템플릿 퀴즈",
            "관점 비교 템플릿",
            "선택 데이터 비교형",
            "직접 데이터 비교형",
        ],
        "examples": ["이 자료들로 관점 비교 템플릿 퀴즈 만들어줘"],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA),
    },
    {
        "tool": "generate_template_ox_quiz",
        "description": (
            "직접 꺼낸 선택 데이터(dict)를 바탕으로 OX 진위 판별 템플릿의 "
            "참/거짓(O/X) 퀴즈를 생성합니다."
        ),
        "intent_tags": [
            "OX 템플릿 퀴즈",
            "참거짓 템플릿",
            "선택 데이터 OX",
            "직접 데이터 OX형",
        ],
        "examples": ["이 자료들로 OX 템플릿 문제 만들어줘"],
        "schema": dict(_COMMON_QUIZ_GEN_SCHEMA),
    },


    # QUIZ ID에 따라 제작성 피드백 비평 체첨 등등 


    {
        "tool": "rewrite_quiz_by_id",
        "description": (
            "기존 quiz_id 문제를 바탕으로 지시사항, 형식/유형, 선지 수/정답 수, "
            "채점 기준(rubric)을 반영해 재작성하고 저장합니다."
        ),
        "intent_tags": ["문제 재작성", "quiz_id 재작성", "문항 수정 출제", "형식 변경 재작성"],
        "examples": [
            "quiz_abc123 문제를 더 쉽게 재작성해줘",
            "quiz_abc123 서술형으로 다시 써줘",
        ],
        "schema": {
            "quiz_id": "string",
            "instruction": "string",
            "topic": "string | null",
            "target_format": "essay | multiple_choice | null",
            "question_type": "string | null",
            "num_choices": "integer | null",
            "num_correct": "integer | null",
            "custom_rubric": "list[string] | null",
            "storage_mode": "sqlite | postgres | null",
        },
    },
    {
        "tool": "feedback_quiz_by_id",
        "description": (
            "quiz_id 문제에 대한 출제/학습 피드백을 제공하고, 사용자의 반박이나 "
            "의견이 있으면 지문·문항·정답·해설 근거를 바탕으로 논리적으로 반박합니다."
        ),
        "intent_tags": ["문제 피드백", "퀴즈 반박", "출제 논리 반박", "문제 검토 의견"],
        "examples": [
            "quiz_abc123 문제 피드백 줘",
            "quiz_abc123 정답이 지문과 맞지 않는다는 반박에 논리적으로 반박해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "focus": "string | null",
            "rebuttal_text": "string | null",
            "user_id": "string | null",
            "topic": "string | null",
            "persist_to_record": "boolean",
        },
    },
    {
        "tool": "critique_quiz_by_id",
        "description": (
            "quiz_id 문제(지문, 문항, 선지, 정답, 해설, 채점 기준)의 논리적 허점, "
            "모순, 모호함, 비약을 엄격하게 비평합니다."
        ),
        "intent_tags": ["문제 비평", "퀴즈 크리틱", "문항 오류 검토", "논리 검증"],
        "examples": [
            "quiz_abc123 문제 비평해줘",
            "quiz_abc123 선지와 해설의 논리적 허점을 비평해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "critique_angle": "string | null",
            "user_id": "string | null",
            "topic": "string | null",
            "persist_to_record": "boolean",
        },
    },
    {
        "tool": "set_quiz_grading_mode_by_id",
        "description": (
            "quiz_id 문제의 채점 모드를 'auto'(제출 즉시 채점) 또는 'batch'"
            "(제출 누적 후 채점 요청 시 한꺼번에 채점)로 설정합니다."
        ),
        "intent_tags": ["채점 모드 변경", "자동 채점 설정", "일괄 채점 설정", "한꺼번에 채점 모드"],
        "examples": [
            "quiz_abc123 채점 모드를 batch로 바꿔줘",
            "quiz_abc123 바로 채점되도록 auto 모드로 설정해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "grading_mode": "auto | batch",
            "topic": "string | null",
        },
    },
    {
        "tool": "submit_quiz_answer_message_by_id",
        "description": (
            "각 quiz_id 전용 JSON 파일에 제출 답안 메시지를 저장하고, "
            "'auto' 모드면 즉시 채점하며 'batch' 모드면 미채점 상태로 누적합니다."
        ),
        "intent_tags": ["답안 메시지 저장", "제출 답안 기록", "퀴즈 답안 제출"],
        "examples": [
            "quiz_abc123에 사용자 답안 메시지를 저장해줘",
            "quiz_abc123 답안 제출 기록해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "user_id": "string",
            "user_answer": "string",
            "selected_indices": "list[integer] | null",
            "message_text": "string | null",
            "grading_mode": "auto | batch | null",
            "channel_id": "string | null",
            "thread_ts": "string | null",
            "message_ts": "string | null",
            "topic": "string | null",
        },
    },
    {
        "tool": "grade_pending_submissions_by_id",
        "description": (
            "채점 요청 시 quiz_id 전용 제출 JSON 파일에서 아직 채점되지 않은 "
            "제출 답안 메시지들을 한꺼번에 모두 채점합니다."
        ),
        "intent_tags": ["미채점 일괄 채점", "한꺼번에 채점", "제출 답안 모두 채점", "batch 채점 실행"],
        "examples": [
            "quiz_abc123 제출된 답안들 한꺼번에 채점해줘",
            "quiz_abc123 지금까지 제출한 답안 모두 채점해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "include_already_graded": "boolean",
            "topic": "string | null",
        },
    },
    {
        "tool": "evaluate_submitted_answer_by_id",
        "description": (
            "quiz_id 문제에 제출된 답안지 1건(직접 입력 답안 또는 저장된 제출 건)을 평가합니다."
        ),
        "intent_tags": ["답안지 평가", "단일 답안 채점", "제출 답안 평가"],
        "examples": [
            "quiz_abc123 제출 답안 평가해줘",
            "quiz_abc123 특정 답안 채점해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "user_id": "string | null",
            "user_answer": "string | null",
            "selected_indices": "list[integer] | null",
            "submission_id": "string | null",
            "topic": "string | null",
            "persist_evaluation": "boolean",
        },
    },
    {
        "tool": "evaluate_all_submissions_by_id",
        "description": (
            "quiz_id 문제에 누적된 제출 답안지들을 한꺼번에 일괄 평가하고 평균 및 상세 결과를 반환합니다."
        ),
        "intent_tags": ["전체 답안 일괄 평가", "제출 답안지 한꺼번에 평가", "전체 채점"],
        "examples": [
            "quiz_abc123 제출된 답안지 전부 평가해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "topic": "string | null",
            "persist_evaluations": "boolean",
        },
    },
    {
        "tool": "update_essay_grading_mode_by_id",
        "description": (
            "quiz_id 서술형 문제의 채점·평가 방식, 루브릭, 채점 지침, 배점, 엄격도를 요청대로 변경합니다."
        ),
        "intent_tags": ["서술형 평가 방식 변경", "채점 기준 수정", "루브릭 변경"],
        "examples": [
            "quiz_abc123 서술형 평가 방식을 논리 중심 채점으로 바꿔줘",
            "quiz_abc123 서술형 채점 기준과 배점을 수정해줘",
        ],
        "schema": {
            "quiz_id": "string",
            "grading_mode": "string",
            "rubric": "list[string] | null",
            "grading_instruction": "string | null",
            "max_score": "integer",
            "strictness": "string | null",
            "topic": "string | null",
        },
    },


]

VALID_QUIZ_TOOLS = {item["tool"] for item in QUIZ_TOOL_REGISTRY} | {"none"}


def interpret_quiz_request_with_llm(
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    default_limit: int = 4,
) -> Dict[str, Any]:
    """
    사용자 요청 글에서 문제 유형·선지 수·정답 수·최대 참조 자료 수(limit)·키워드 등을
    LLM으로 해석합니다.
    """
    prompt = (
        "당신은 퀴즈 요청 해석기입니다. 사용자 요청 글을 읽고 출제 조건을 구조화된 JSON 1개로만 반환하세요.\n"
        "추측이나 임의 규칙을 만들지 말고 요청에 드러난 의도만 반영하세요.\n"
        "반환 스키마:\n"
        "{\n"
        '  "question_type": "multiple_choice | short_answer | essay | ox_quiz | fill_in_the_blank | multi_perspective | null",\n'
        '  "is_essay": "boolean | null",\n'
        '  "num_choices": "integer | null",\n'
        '  "num_correct": "integer | null",\n'
        '  "limit": "integer | null (RAG에서 가져올 최대 자료/기사 개수, 언급 없으면 null)",\n'
        '  "keyword": "string | null",\n'
        '  "llm_rule": "string | null"\n'
        "}\n\n"
        f"컨텍스트: {json.dumps(context or {}, ensure_ascii=False, default=str)[:1000]}\n"
        f"사용자 요청: {user_text}"
    )
    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.0,
        max_tokens=600,
        prefer_local=None,
    )
    parsed = extract_json(raw or "") or {}

    q_type = clean_str_arg(parsed.get("question_type"))
    meta = QUIZ_TYPE_META_BY_QTYPE.get(q_type or "") or {}

    raw_limit = parsed.get("limit")
    try:
        lim_val = int(raw_limit)
        resolved_limit = lim_val if lim_val > 0 else int(meta.get("default_limit") or default_limit)
    except (TypeError, ValueError):
        resolved_limit = int(meta.get("default_limit") or default_limit)

    raw_choices = parsed.get("num_choices")
    try:
        num_choices = int(raw_choices) if raw_choices is not None and int(raw_choices) > 0 else 5
    except (TypeError, ValueError):
        num_choices = 5

    raw_correct = parsed.get("num_correct")
    try:
        num_correct = int(raw_correct) if raw_correct is not None and int(raw_correct) > 0 else 1
    except (TypeError, ValueError):
        num_correct = 1

    raw_is_essay = parsed.get("is_essay")
    if isinstance(raw_is_essay, bool):
        is_essay = raw_is_essay
    elif "is_essay" in meta:
        is_essay = bool(meta["is_essay"])
    else:
        is_essay = q_type in ("short_answer", "essay", "fill_in_the_blank", "multi_perspective")

    return {
        "question_type": q_type or meta.get("question_type"),
        "is_essay": is_essay,
        "num_choices": num_choices,
        "num_correct": num_correct,
        "limit": resolved_limit,
        "keyword": clean_str_arg(parsed.get("keyword")),
        "llm_rule": clean_str_arg(parsed.get("llm_rule")),
    }


def _tokenize_hangul_alnum(text: str) -> List[str]:
    return re.findall(r"[가-힣a-z0-9_]+", (text or "").lower())


def _build_bow_vector(text: str, vocab: List[str]) -> List[float]:
    tokens = _tokenize_hangul_alnum(text)
    if not tokens or not vocab:
        return [0.0] * len(vocab)
    tf: Dict[str, float] = {}
    for tok in tokens:
        tf[tok] = tf.get(tok, 0.0) + 1.0
    vec = [tf.get(w, 0.0) for w in vocab]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 1e-12 else vec


def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) if a and b and len(a) == len(b) else 0.0


def _score_quiz_tools(user_text: str, top_k: int = 4) -> List[Tuple[Dict[str, Any], float]]:
    doc_texts = [
        " ".join(
            [
                str(spec.get("tool") or ""),
                str(spec.get("description") or ""),
                " ".join(spec.get("intent_tags") or []),
                " ".join(spec.get("examples") or []),
            ]
        )
        for spec in QUIZ_TOOL_REGISTRY
    ]
    vocab: List[str] = []
    seen = set()
    for doc in doc_texts + [user_text]:
        for tok in _tokenize_hangul_alnum(doc):
            if tok not in seen:
                seen.add(tok)
                vocab.append(tok)

    q_vec = _build_bow_vector(user_text, vocab)
    scored: List[Tuple[Dict[str, Any], float]] = []
    for spec, doc in zip(QUIZ_TOOL_REGISTRY, doc_texts):
        sim = _cosine(q_vec, _build_bow_vector(doc, vocab))
        scored.append((spec, sim))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[: max(1, top_k)]


def route_quiz_tool(
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    """QUIZ 전용 도구 중 가장 적합한 도구 1개와 인자를 LLM 라우터로 선택합니다."""
    clean_text = (user_text or "").strip()
    ctx = context or {}
    if not clean_text and not ctx:
        return {"tool": "none"}

    candidates = _score_quiz_tools(clean_text, top_k=top_k)
    candidate_specs = [
        {
            "tool": spec.get("tool"),
            "similarity": round(score, 4),
            "description": spec.get("description"),
            "examples": spec.get("examples"),
            "schema": spec.get("schema"),
        }
        for spec, score in candidates
    ]

    system_prompt = (
        "당신은 QUIZ 도메인 전용 MCP 도구 라우터입니다. 반드시 순수 JSON 객체 1개만 출력하세요.\n"
        "후보 도구 중 사용자 요청과 가장 잘 맞는 도구 1개와 입력 인자를 추출하세요.\n"
        "언급되지 않은 선택 인자는 null 또는 생략으로 두고, 퀴즈와 무관한 요청이면 "
        '{"tool": "none"}을 출력하세요.\n\n'
        f"후보 도구 목록:\n{json.dumps(candidate_specs, ensure_ascii=False)}"
    )

    user_payload = clean_text
    if ctx:
        user_payload = (
            f"요청: {clean_text}\n"
            f"추가 컨텍스트: {json.dumps(ctx, ensure_ascii=False, default=str)[:1500]}"
        )

    raw = invoke_llm_with_fallback(
        messages=[
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ],
        temperature=0.0,
        max_tokens=1200,
        prefer_local=None,
    )
    parsed = extract_json(raw or "")
    if not parsed or parsed.get("tool") not in VALID_QUIZ_TOOLS:
        return {"tool": "none"}

    tool_name = str(parsed.get("tool"))
    if tool_name == "none":
        return {"tool": "none"}

    merged = unwrap_tool_args(parsed)
    merged["tool"] = tool_name
    if tool_name in QUIZ_TYPE_META_BY_TOOL:
        meta = QUIZ_TYPE_META_BY_TOOL[tool_name]
        merged.setdefault("question_type", meta["question_type"])
        merged.setdefault("is_essay", meta["is_essay"])
    if not clean_str_arg(merged.get("user_text")):
        merged["user_text"] = clean_text

    # ✅ merged가 생성된 이후에 컨텍스트 기본값 주입
    if ctx.get("quiz_id") and not clean_str_arg(merged.get("quiz_id")):
          merged["quiz_id"] = str(ctx["quiz_id"]).strip()
    if ctx.get("channel_id") and not clean_str_arg(merged.get("channel_id")):
        merged["channel_id"] = str(ctx["channel_id"]).strip()
    if isinstance(ctx.get("data_dict"), dict) and not merged.get("data_dict"):
        merged["data_dict"] = ctx["data_dict"]

    return merged