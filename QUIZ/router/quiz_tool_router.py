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
    "topic": "string | null",
    "keyword": "string | null",
    "category": "string | null",
    "texts": "list[string] | null",
    "documents": "list[object] | null",
    "json_payload": "any | null",
    "file_path": "string | null",
    "source_name": "string",
    "limit": "integer | null",
    "num_choices": "integer | null",
    "num_correct": "integer | null",
    "rag_namespace": "string | null",
    "llm_rule": "string | null",
    "custom_rubric": "list[string] | null",
}

# 새 문제 유형을 확장할 때는 아래 리스트에 딕셔너리 1개씩만 추가하세요.
_QUIZ_TYPE_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "tool": "generate_multiple_choice_quiz_tool",
        "question_type": "multiple_choice",
        "is_essay": False,
        "default_limit": 4,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "객관식(선지 선택형) 퀴즈를 생성하고 PROJECT 저장소에 저장합니다."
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
        "tool": "generate_short_answer_quiz_tool",
        "question_type": "short_answer",
        "is_essay": True,
        "default_limit": 3,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "핵심 용어·개념·수치 등을 짧게 답하는 주관식(단답형) 퀴즈를 생성하고 "
            "PROJECT 저장소에 저장합니다."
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
        "tool": "generate_essay_quiz_tool",
        "question_type": "essay",
        "is_essay": True,
        "default_limit": 5,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "쟁점 분석·원인·견해를 논리적으로 작성하는 서술형(논술형) 퀴즈를 생성하고 "
            "PROJECT 저장소에 저장합니다."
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
        "tool": "generate_ox_quiz_tool",
        "question_type": "ox_quiz",
        "is_essay": False,
        "default_limit": 3,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "진술의 참/거짓(O/X)을 판별하는 퀴즈를 생성하고 PROJECT 저장소에 저장합니다."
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
        "tool": "generate_fill_blank_quiz_tool",
        "question_type": "fill_in_the_blank",
        "is_essay": True,
        "default_limit": 3,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "핵심 개념이나 문장의 빈칸을 채우는 빈칸 추론형 퀴즈를 생성하고 "
            "PROJECT 저장소에 저장합니다."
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
        "tool": "generate_multi_perspective_quiz_tool",
        "question_type": "multi_perspective",
        "is_essay": True,
        "default_limit": 6,
        "description": (
            "외부 텍스트/문서/JSON/파일 또는 RAG·소스 데이터를 바탕으로 "
            "복수 관점과 입장을 비교·논증하는 다각도 비교 서술형 퀴즈를 생성하고 "
            "PROJECT 저장소에 저장합니다."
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
        built.append({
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
        })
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
        "tool": "regenerate_quiz_tool",
        "description": (
            "기존에 저장된 퀴즈를 바탕으로 관점이나 형식(객관식/서술형/선지 수)을 "
            "바꾼 변형 퀴즈를 새로 생성합니다."
        ),
        "intent_tags": ["퀴즈 재생성", "문제 변형", "다시 출제", "서술형으로 변환", "객관식으로 변환"],
        "examples": [
            "기존 AI 문제를 서술형으로 다시 만들어줘",
            "방금 문제 다른 관점으로 변형해줘",
        ],
        "schema": {
            "quiz_id": "string | null",
            "topic": "string | null",
            "user_text": "string",
            "target_format": "essay | multiple_choice | null",
            "question_type": "string | null",
            "num_choices": "integer | null",
            "num_correct": "integer | null",
        },
    },
    {
        "tool": "index_external_documents_tool",
        "description": (
            "외부 텍스트/문서/JSON/파일을 네임스페이스 분리된 FAISS 하이브리드 RAG "
            "인덱스에 색인합니다."
        ),
        "intent_tags": ["문서 색인", "RAG 등록", "외부 자료 인덱싱", "네임스페이스 색인"],
        "examples": [
            "이 강의노트를 study 네임스페이스로 RAG 색인해줘",
            "외부 문서 파일 퀴즈 RAG에 넣어줘",
        ],
        "schema": {
            "texts": "list[string] | null",
            "documents": "list[object] | null",
            "json_payload": "any | null",
            "file_path": "string | null",
            "source_name": "string",
            "category": "string",
            "rag_namespace": "string | null",
        },
    },
    {
        "tool": "sync_quiz_rag_index_tool",
        "description": "퀴즈 RAG 벡터·키워드 인덱스를 저장소/문서 기준으로 동기화합니다.",
        "intent_tags": ["RAG 동기화", "인덱스 동기화", "퀴즈 벡터 갱신"],
        "examples": ["퀴즈 RAG 인덱스 동기화해줘"],
        "schema": {
            "storage_mode": "sqlite | postgres",
            "rag_namespace": "string | null",
            "documents": "list[object] | null",
        },
    },
    {
        "tool": "list_quiz_topics_tool",
        "description": "PROJECT 저장소에 저장된 퀴즈 주제와 파일 목록을 조회합니다.",
        "intent_tags": ["퀴즈 목록", "주제 목록", "저장된 퀴즈 파일"],
        "examples": ["저장된 퀴즈 주제 목록 보여줘"],
        "schema": {},
    },
    {
        "tool": "query_quizzes_tool",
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
        "tool": "import_quiz_records_tool",
        "description": "외부 퀴즈 JSON 데이터를 검증한 뒤 PROJECT 저장소에 적재합니다.",
        "intent_tags": ["퀴즈 JSON 가져오기", "퀴즈 임포트", "문제 JSON 넣기"],
        "examples": ["이 퀴즈 JSON을 PROJECT에 넣어줘"],
        "schema": {
            "json_payload": "any",
            "fallback_topic": "string | null",
            "overwrite": "boolean",
        },
    },
    {
        "tool": "delete_quiz_tool",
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
        "tool": "export_quiz_bundle_tool",
        "description": "저장된 퀴즈들을 문제집 번들 JSON 파일로 내보냅니다.",
        "intent_tags": ["번들 내보내기", "문제집 추출", "퀴즈 익스포트"],
        "examples": ["csat_2col 스타일로 퀴즈 번들 내보내줘"],
        "schema": {
            "topics": "list[string] | null",
            "template_style": "string",
            "output_filename": "string | null",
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
    규칙/정규식 하드코딩 없이 LLM으로 해석합니다.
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
    resolved_limit: int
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
    return merged