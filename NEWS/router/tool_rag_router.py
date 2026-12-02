import math
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

SYNONYM_MAP: Dict[str, str] = {
    "바꿔": "변경",
    "바꾸": "변경",
    "전환": "변경",
    "교체": "변경",
    "내보내": "추출",
    "내보내기": "추출",
    "다운": "다운로드",
    "받아": "다운로드",
    "보내": "추출",
    "지워": "삭제",
    "비워": "삭제",
    "없애": "삭제",
    "제거": "삭제",
    "모아": "수집",
    "긁어": "수집",
    "가져와": "수집",
    "크롤링": "수집",
    "네온": "postgres",
    "디지털": "postgres",
    "postgresql": "postgres",
    "로컬": "sqlite",
}

MCP_TOOL_REGISTRY: List[Dict[str, Any]] = [
    {
        "tool": "delete_news_records",
        "group": "storage",
        "intent_tags": ["삭제", "지워", "비워", "없애", "제거"],
        "tags": [
            "오래된", "최근", "전체", "전부", "언론사", "키워드",
            "기간", "건수", "db", "sqlite", "postgres",
        ],
        "description": (
            "[저장소 관리-삭제] 조건(언론사/섹션, 분야, 키워드, 최근 일수, 건수, 정렬순서) 또는 "
            "전체(delete_all) 기준으로 저장된 뉴스 레코드를 삭제한다."
        ),
        "examples": [
            "오래된 연합/정치 기사 3개 삭제해줘",
            "조선일보 저장 데이터 전부 지워줘",
            "환율 키워드 들어간 기사 삭제해줘",
            "sqlite 저장 데이터 다 비워줘",
        ],
        "schema": {
            "tool": "delete_news_records",
            "target_backend": "sqlite | postgres | null",
            "source": "언론사/섹션명만 | null",
            "category": "분야명 | null",
            "keyword": "키워드 | null",
            "days": "정수 | null",
            "limit": "정수 | null",
            "order": "oldest | newest",
            "delete_all": "boolean",
        },
    },
    {
        "tool": "get_storage_status",
        "group": "storage",
        "intent_tags": ["상태", "연결", "확인", "어디"],
        "tags": ["저장소", "모드", "활성", "연결상태", "sqlite", "postgres", "네온"],
        "description": (
            "[저장소 관리-상태] 현재 활성 저장소 모드(sqlite/postgres)와 "
            "연결 및 저장소 운영 상태를 확인한다."
        ),
        "examples": [
            "저장소 상태 확인해줘",
            "현재 DB 연결 상태 알려줘",
            "지금 어디에 저장 중인지 확인해줘",
            "활성 저장소 모드 보고해줘",
        ],
        "schema": {"tool": "get_storage_status"},
    },
    {
        "tool": "set_storage_backend",
        "group": "storage",
        "intent_tags": ["변경", "바꿔", "전환", "모드"],
        "tags": ["저장소", "모드", "형태", "sqlite", "로컬", "postgres", "네온"],
        "description": (
            "[저장소 관리-전환] 활성 저장소 백엔드를 sqlite(로컬) 또는 "
            "postgres(Neon) 모드로 전환한다."
        ),
        "examples": [
            "저장소 모드를 postgres로 바꿔줘",
            "로컬 sqlite 모드로 전환해줘",
            "네온 db 모드로 변경해줘",
        ],
        "schema": {
            "tool": "set_storage_backend",
            "storage_backend": "sqlite | postgres",
        },
    },
    {
        "tool": "get_sqlite_file_info",
        "group": "storage",
        "intent_tags": [
            "파일",
            "경로",
            "용량",
            "크기",
            "존재",
            "DB상태",
            "정보추출",
            "내보내기",
            "파일생성"
        ],
        "tags": [
            "sqlite",
            "파일정보",
            "DB상태추출",
            "news_store.sqlite",
            "로컬파일",
            "파일저장"
        ],
        "description": (
            "[저장소 관리-DB 상태 추출] 로컬 SQLite DB 파일의 경로, 존재 여부, "
            "용량 등 파일 메타정보와 저장된 DB 상태 정보를 추출한다. "
            "추출한 상태 요약이나 관련 내용을 파일로 저장·생성해야 할 때 기준 정보로 활용한다."
        ),
        "examples": [
            "저장된 sqlite DB 상태 정보 줘",
            "news_store.sqlite 파일 크기랑 상태 정보 추출해줘",
            "sqlite DB 상태 내용을 쓰게 파일로 만들어줘",
            "로컬 sqlite 파일 존재 여부와 상태 요약 파일로 저장해줘",
        ],
        "schema": {
            "tool": "get_sqlite_file_info",
            "sqlite_path": "문자열 | null",
        },
    },
    {
        "tool": "sync_sqlite_to_postgres",
        "group": "storage",
        "intent_tags": ["동기화", "올려", "이동"],
        "tags": ["sqlite", "로컬", "postgres", "네온", "상향동기화"],
        "description": (
            "[저장소 관리-동기화] 로컬 SQLite 데이터를 PostgreSQL(Neon)로 "
            "단방향 동기화한다."
        ),
        "examples": [
            "sqlite 데이터를 postgres로 동기화해줘",
            "로컬 db 내용을 네온으로 올려줘",
        ],
        "schema": {
            "tool": "sync_sqlite_to_postgres",
            "limit": "정수 | null",
            "sqlite_path": "문자열 | null",
        },
    },
    {
        "tool": "sync_postgres_to_sqlite",
        "group": "storage",
        "intent_tags": ["동기화", "내려받기", "이동"],
        "tags": ["postgres", "네온", "sqlite", "로컬", "하향동기화"],
        "description": (
            "[저장소 관리-동기화] PostgreSQL(Neon) 데이터를 로컬 SQLite로 "
            "단방향 동기화한다."
        ),
        "examples": [
            "postgres 데이터를 sqlite로 동기화해줘",
            "네온 db 데이터를 로컬 sqlite로 가져와줘",
        ],
        "schema": {
            "tool": "sync_postgres_to_sqlite",
            "limit": "정수 | null",
            "sqlite_path": "문자열 | null",
        },
    },
    {
        "tool": "run_rss_by_request",
        "group": "content",
        "intent_tags": ["수집", "크롤링", "모아줘", "긁어와"],
        "tags": ["rss", "신규수집", "언론사", "분야", "뉴스", "기사"],
        "description": (
            "[콘텐츠 수집] 자연어 요청에 맞춰 외부 RSS 피드를 새로 크롤링해 "
            "저장소에 수집·적재한다."
        ),
        "examples": [
            "언론사별 각 기사 4개씩 새로 수집해줘",
            "국제 뉴스 3개 크롤링해줘",
            "연합/경제 RSS 모아줘",
        ],
        "schema": {
            "tool": "run_rss_by_request",
            "request_text": "문자열",
            "storage_mode": "sqlite | postgres | null",
            "sqlite_path": "문자열 | null",
        },
    },
    {
        "tool": "query_stored_news",
        "group": "content",
        "intent_tags": ["조회", "불러와", "찾아", "검색"],
        "tags": ["저장된", "기사", "뉴스", "목록", "원문", "분야", "키워드", "언론사"],
        "description": (
            "[콘텐츠 조회] 이미 DB에 저장된 개별 뉴스 기사 목록과 요약·원문·URL·키워드를 "
            "검색어·분야·언론사·기간 조건으로 조회한다."
        ),
        "examples": [
            "저장된 경제 기사 조회해줘",
            "AI 관련 저장 기사 찾아줘",
            "최근 3일 저장된 뉴스 검색해줘",
            "언론사 저장 데이터 조회해줘",
        ],
        "schema": {
            "tool": "query_stored_news",
            "category": "문자열 | null",
            "keyword": "문자열 | null",
            "source": "문자열 | null",
            "days": "정수 | null",
            "limit": "정수 | null",
            "include_raw_content": "boolean (기본 true)",
            "storage_backend": "sqlite | postgres | null",
        },
    },
    {
        "tool": "query_issues_with_perspectives",
        "group": "content",
        "intent_tags": ["이슈", "관점", "비교", "입장"],
        "tags": ["이슈별", "기자", "관점", "비교", "팩트", "원문"],
        "description": (
            "[콘텐츠 관점분석] 이슈 단위로 묶인 요약과 언론사·기자별 관점·입장 차이를 조회한다."
        ),
        "examples": [
            "금리 이슈별 기자 관점 비교해줘",
            "AI 규제 이슈와 언론사별 입장 조회해줘",
        ],
        "schema": {
            "tool": "query_issues_with_perspectives",
            "category": "문자열 | null",
            "keyword": "문자열 | null",
            "source": "문자열 | null",
            "days": "정수 | null",
            "limit": "정수 | null",
            "include_raw_content": "boolean (기본 true)",
            "storage_backend": "sqlite | postgres | null",
        },
    },
    {
        "tool": "plan_rss_schedule",
        "group": "schedule",
        "intent_tags": ["계획", "미리보기", "일정"],
        "tags": ["스케줄", "주기", "반복", "마다", "까지", "동안", "rss"],
        "description": (
            "[스케줄 계획] 실행 전 주기 RSS 수집 일정(시작/종료 시각, 간격, 대상)만 "
            "미리 계산해 보여준다."
        ),
        "examples": [
            "오후 6시까지 30분마다 IT 뉴스 수집 스케줄 계획만 짜줘",
            "1시간 동안 10분마다 경제 기사 모으는 일정 미리 보여줘",
        ],
        "schema": {
            "tool": "plan_rss_schedule",
            "user_request": "문자열",
            "interval_seconds": "숫자 | null",
            "until_iso": "문자열 | null",
            "duration_seconds": "숫자 | null",
            "request_text": "문자열 | null",
            "limit": "정수 | null",
        },
    },
    {
        "tool": "start_rss_schedule",
        "group": "schedule",
        "intent_tags": ["스케줄", "주기", "반복", "마다", "동안", "까지"],
        "tags": ["rss", "수집", "크롤링", "분마다", "시간마다", "초마다"],
        "description": (
            "[스케줄 실행] 지정한 주기(간격)와 종료 시각/기간 동안 RSS 뉴스를 "
            "반복 수집하는 스케줄을 시작한다."
        ),
        "examples": [
            "오후 8시 30분까지 IT 언론사들 5개씩 7분마다 수집해줘",
            "30분 동안 5분마다 경제 뉴스 3개씩 크롤링 시작해줘",
        ],
        "schema": {
            "tool": "start_rss_schedule",
            "user_request": "문자열",
            "interval_seconds": "숫자 | null",
            "until_iso": "문자열 | null",
            "duration_seconds": "숫자 | null",
            "request_text": "문자열 | null",
            "limit": "정수 | null",
            "storage_mode": "sqlite | postgres | null",
        },
    },
    {
        "tool": "stop_rss_schedule",
        "group": "schedule",
        "intent_tags": ["중단", "멈춰", "정지", "취소", "!stop"],
        "tags": ["스케줄", "주기", "반복", "수집", "rss"],
        "description": "[스케줄 중단] 현재 실행 중인 주기 RSS 수집 스케줄을 즉시 멈춘다.",
        "examples": [
            "주기 수집 중단해줘",
            "스케줄 멈춰줘",
            "!stop",
        ],
        "schema": {"tool": "stop_rss_schedule"},
    },
    {
        "tool": "get_rss_schedule_status",
        "group": "schedule",
        "intent_tags": ["현황", "진행", "회차", "남은"],
        "tags": ["스케줄", "주기", "반복", "수집", "rss"],
        "description": (
            "[스케줄 현황] 현재 실행 중인 주기 RSS 수집 스케줄의 진행 회차, "
            "누적 수집 건수, 다음 실행 시각을 조회한다."
        ),
        "examples": [
            "현재 스케줄 진행 현황 알려줘",
            "주기 수집 몇 회차까지 돌았어?",
        ],
        "schema": {"tool": "get_rss_schedule_status"},
    },
]

GROUP_HINTS: Dict[str, Set[str]] = {
    "storage": {
        "저장소", "모드", "sqlite", "postgres", "postgresql", "네온",
        "로컬", "디지털", "동기화", "파일", "경로", "용량", "크기", "삭제", "지워",
    },
    "content": {
        "뉴스", "기사", "수집", "크롤링", "rss", "조회", "검색", "관점", "이슈", "언론사", "분야",
    },
    "schedule": {
        "스케줄", "주기", "반복", "마다", "동안", "까지", "일정", "회차", "중단", "멈춰", "!stop",
    },
}

_EMBED_CACHE: Dict[str, List[float]] = {}


def _normalize_tokens(text: str) -> List[str]:
    lowered = (text or "").lower()
    cleaned = re.sub(r"[^0-9a-zA-Z가-힣/]+", " ", lowered)
    tokens: List[str] = []

    for raw in cleaned.split():
        tokens.append(raw)
        sub_parts = re.findall(r"[a-z]+|[0-9]+|[가-힣]+", raw)
        if len(sub_parts) > 1:
            tokens.extend(sub_parts)

        trimmed = re.sub(
            r"(을|를|이|가|은|는|에|에서|로|으로|와|과|의|도|만|까지|부터|"
            r"해줘|해주세요|해봐|해|줘|할|하는|한|된|될|되는|해서|하여|하고|싶어)$",
            "",
            raw,
        )
        if trimmed and trimmed != raw:
            tokens.append(trimmed)

    normalized: List[str] = []
    for tok in tokens:
        normalized.append(tok)
        if tok in SYNONYM_MAP:
            normalized.append(SYNONYM_MAP[tok])

    return list(dict.fromkeys(normalized))


def _apply_intent_rules(tool_name: str, lowered_text: str, tokens: Set[str]) -> float:
    bonus = 0.0

    is_backend_switch = bool(
        re.search(
            r"(?:형태|모드|방식|저장소|sqlite|postgres|네온|db)\s*(?:으?로)?\s*(?:변경|바꿔|바꾸|전환)",
            lowered_text,
        )
    )
    if is_backend_switch:
        if tool_name == "set_storage_backend":
            bonus += 5.0
        elif tool_name in ("get_sqlite_file_info", "get_storage_status"):
            bonus -= 3.5

    is_storage_status_req = bool(
        re.search(
            r"(?:저장소\s*상태|db\s*(?:연결\s*)?상태|어디에\s*저장|활성\s*저장소)",
            lowered_text,
        )
    )
    if is_storage_status_req:
        if tool_name == "get_storage_status":
            bonus += 5.5
        elif tool_name == "get_sqlite_file_info":
            bonus -= 3.5

    is_sqlite_file_req = bool(
        re.search(
            r"(?:sqlite\s*파일|파일\s*(?:경로|크기|용량|정보)|news_store\.sqlite)",
            lowered_text,
        )
    )
    if is_sqlite_file_req:
        if tool_name == "get_sqlite_file_info":
            bonus += 4.5
        elif tool_name == "get_storage_status":
            bonus -= 2.0

    if "동기화" in tokens or "이동" in tokens:
        if (
            re.search(r"(?:sqlite|파일|로컬).*(?:postgres|네온|디지털)", lowered_text)
            and tool_name == "sync_sqlite_to_postgres"
        ):
            bonus += 4.0
        elif (
            re.search(r"(?:postgres|네온|디지털).*(?:sqlite|파일|로컬)", lowered_text)
            and tool_name == "sync_postgres_to_sqlite"
        ):
            bonus += 4.0

    return bonus


def _get_optional_embedding(text: str) -> Optional[List[float]]:
    cache_key = " ".join((text or "").lower().split())
    if cache_key in _EMBED_CACHE:
        return _EMBED_CACHE[cache_key]

    ollama_embed_model = (os.getenv("OLLAMA_EMBED_MODEL") or "").strip()
    if ollama_embed_model:
        base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip()
        try:
            resp = requests.post(
                f"{base_url.rstrip('/')}/api/embeddings",
                json={"model": ollama_embed_model, "prompt": text},
                timeout=1.5,
            )
            if resp.status_code == 200:
                vec = (resp.json() or {}).get("embedding")
                if isinstance(vec, list) and vec:
                    _EMBED_CACHE[cache_key] = vec
                    return vec
        except Exception:
            pass

    return None


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def retrieve_top_tools(
    user_text: str,
    top_k: int = 4,
    min_score: float = 0.0,
) -> List[Dict[str, Any]]:
    lowered_text = (user_text or "").lower()
    query_tokens = set(_normalize_tokens(user_text))
    query_vec = _get_optional_embedding(user_text)

    group_scores: Dict[str, int] = {g: 0 for g in GROUP_HINTS}
    for g, hints in GROUP_HINTS.items():
        for h in hints:
            if h in lowered_text or h in query_tokens:
                group_scores[g] += 1

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for item in MCP_TOOL_REGISTRY:
        kw_score = 0.0

        intent_tags = [str(t).lower() for t in (item.get("intent_tags") or [])]
        for tag in intent_tags:
            norm_tag = SYNONYM_MAP.get(tag, tag)
            if tag in query_tokens or norm_tag in query_tokens or tag in lowered_text:
                kw_score += 4.5

        noun_tags = [str(t).lower() for t in (item.get("tags") or [])]
        for tag in noun_tags:
            norm_tag = SYNONYM_MAP.get(tag, tag)
            if tag in query_tokens or norm_tag in query_tokens:
                kw_score += 1.2

        grp = item.get("group", "")
        if grp in group_scores and group_scores[grp] > 0:
            kw_score += min(group_scores[grp], 3) * 0.8

        doc_blob = f"{item.get('description', '')} {' '.join(item.get('examples') or [])}"
        doc_tokens = set(_normalize_tokens(doc_blob))
        kw_score += len(query_tokens & doc_tokens) * 0.7

        tool_parts = set(re.split(r"[_\s]+", str(item.get("tool", "")).lower()))
        kw_score += len(query_tokens & tool_parts) * 1.5

        kw_score += _apply_intent_rules(item.get("tool", ""), lowered_text, query_tokens)

        total_score = kw_score
        if query_vec is not None:
            doc_vec = _get_optional_embedding(doc_blob)
            if doc_vec is not None:
                sem_score = max(0.0, _cosine_similarity(query_vec, doc_vec))
                total_score = kw_score + (sem_score * 5.0)

        scored.append((total_score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    if min_score > 0:
        return [item for score, item in scored if score >= min_score][:top_k]
    return [item for _, item in scored[:top_k]]