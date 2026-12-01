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
            "언론사/섹션, 분야, 키워드, 최근 일수(days), 건수(limit), "
            "정렬순서(oldest/newest) 또는 전체(delete_all) 조건으로 저장된 뉴스 데이터를 삭제한다."
        ),
        "examples": [
            "오래된 연합/정치 정보 3개 삭제해줘",
            "조선일보 정보 전부 삭제해줘",
            "환율 들어간 기사 삭제해줘",
            "sqlite 데이터 다 지워줘",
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
        "tool": "get_storage_stats",
        "group": "storage",
        "intent_tags": ["통계", "건수", "몇 건", "분포", "현황"],
        "tags": ["언론사별", "분야별", "기간", "db", "sqlite", "postgres"],
        "description": (
            "저장소(sqlite 또는 postgres)의 총 기사·이슈 수, 언론사별·분야별 분포, "
            "기간 통계를 조회한다."
        ),
        "examples": [
            "현재 db 통계",
            "저장된 정보 통계 보여줘",
            "몇 건 쌓였어?",
            "언론사별 기사 수 알려줘",
        ],
        "schema": {
            "tool": "get_storage_stats",
            "target_backend": "sqlite | postgres | null",
        },
    },
    {
        "tool": "get_storage_status",
        "group": "storage",
        "intent_tags": ["상태", "연결", "확인", "어디"],
        "tags": ["모드", "저장소", "db", "sqlite", "postgres", "네온"],
        "description": (
            "현재 활성 저장소 모드와 SQLite 파일 및 PostgreSQL 연결·건수 상태를 확인한다."
        ),
        "examples": [
            "저장소 상태 확인해줘",
            "DB 연결 상태 보고해줘",
            "현재 어디에 저장 중이야?",
        ],
        "schema": {"tool": "get_storage_status"},
    },
    {
        "tool": "set_storage_backend",
        "group": "storage",
        "intent_tags": ["변경", "바꿔", "전환", "모드"],
        "tags": ["저장소", "형태", "sqlite", "파일", "로컬", "postgres", "네온", "db"],
        "description": (
            "활성 저장소 백엔드를 sqlite(로컬 파일) 또는 postgres(Neon DB)로 전환한다."
        ),
        "examples": [
            "네온db로 변경해줘",
            "sqlite로 바꿔줘",
            "저장 상태를 파일 형태로 바꿔줘",
        ],
        "schema": {
            "tool": "set_storage_backend",
            "storage_backend": "sqlite | postgres",
        },
    },
    {
        "tool": "get_sqlite_file_info",
        "group": "storage",
        "intent_tags": ["추출", "파일", "경로", "정보", "내보내기"],
        "tags": ["sqlite", "db", "news_store.sqlite"],
        "description": (
            "로컬 SQLite DB 파일의 경로, 존재 여부, 파일 크기, 레코드 수 정보를 반환한다."
        ),
        "examples": [
            "sqlite 파일 정보 알려줘",
            "news_store.sqlite 경로 확인해줘",
            "db 파일 추출 정보 줘",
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
        "tags": ["sqlite", "파일", "로컬", "postgres", "네온", "디지털"],
        "description": (
            "로컬 SQLite 파일 데이터를 Neon DB(PostgreSQL)로 단방향 동기화한다."
        ),
        "examples": [
            "sqlite를 postgres로 동기화해줘",
            "로컬 데이터 네온으로 올려줘",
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
        "tags": ["postgres", "네온", "디지털", "sqlite", "파일", "로컬"],
        "description": (
            "Neon DB(PostgreSQL) 데이터를 로컬 SQLite 파일로 단방향 동기화한다."
        ),
        "examples": [
            "postgres를 sqlite로 동기화해줘",
            "네온 db 데이터를 로컬 파일로 가져와줘",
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
        "intent_tags": ["수집", "크롤링", "모아줘", "가져와", "긁어와"],
        "tags": ["저장", "뉴스", "기사", "정보", "rss", "언론사", "분야"],
        "description": (
            "자연어 요청을 해석해 언론사/분야별 RSS 뉴스를 크롤링 및 저장한다."
        ),
        "examples": [
            "언론사별 각 정보 4개씩 가져와",
            "국제 뉴스 3개 모아줘",
            "연합/경제 수집해줘",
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
        "intent_tags": ["조회", "불러와", "가져와", "찾아", "검색"],
        "tags": ["저장된", "뉴스", "기사", "요약", "관점", "원문", "분야", "키워드"],
        "description": (
            "저장된 뉴스 기사(요약, 기자 관점, 원문, 출처, URL, 키워드)를 "
            "분야·키워드·언론사·기간·건수 조건으로 조회한다."
        ),
        "examples": [
            "저장된 경제 뉴스 불러와줘",
            "반도체 관련 기존 기사 찾아줘",
            "최근 3일 저장된 기사 조회해줘",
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
        "intent_tags": ["이슈", "관점", "비교", "조회", "불러와"],
        "tags": ["이슈별", "기자", "입장", "팩트", "원문", "재작성"],
        "description": (
            "이슈 단위로 묶인 대표 요약·키워드와 각 언론사/기자별 관점·입장·원문·URL을 조회한다."
        ),
        "examples": [
            "금리 이슈별 관점 자료 가져와줘",
            "AI 정책 이슈와 기자 관점 조회해줘",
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
        "intent_tags": ["계획", "미리보기", "예정", "일정"],
        "tags": ["스케줄", "주기", "반복", "마다", "까지", "동안", "rss", "수집"],
        "description": (
            "실행 전 주기 RSS 수집 스케줄 계획(시작/종료 시각, 반복 간격, 정제된 수집 요청)만 생성·확인한다."
        ),
        "examples": [
            "내일 오후 6시까지 30분마다 IT 뉴스 수집 스케줄 계획만 짜줘",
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
        "tags": ["rss", "수집", "크롤링", "분마다", "시간마다", "초마다", "언론사", "분야"],
        "description": (
            "지정한 주기(간격)와 종료 시각/기간 동안 언론사·분야별 RSS 뉴스를 반복 수집하는 스케줄을 시작한다."
        ),
        "examples": [
            "오후 8시 30분까지 IT 관련 언론사들 5개씩 7분마다 해줘",
            "30분 동안 5분마다 경제 뉴스 3개씩 수집해줘",
            "밤 10시까지 15분마다 IT/과학 뉴스 크롤링 시작해줘",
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
        "intent_tags": ["중단", "멈춰", "정지", "취소", "꺼줘", "!stop"],
        "tags": ["스케줄", "주기", "반복", "수집", "크롤링", "rss"],
        "description": (
            "현재 실행 중인 주기 RSS 수집 스케줄을 즉시 중단한다."
        ),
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
        "intent_tags": ["상태", "현황", "진행", "남은", "회차"],
        "tags": ["스케줄", "주기", "반복", "수집", "rss"],
        "description": (
            "현재 실행 중인 주기 RSS 수집 스케줄의 진행 상태, 회차, 누적 저장 건수, 다음 실행 시각을 조회한다."
        ),
        "examples": [
            "현재 스케줄 상태 알려줘",
            "주기 수집 얼마나 진행됐어?",
        ],
        "schema": {"tool": "get_rss_schedule_status"},
    },
]

GROUP_HINTS: Dict[str, Set[str]] = {
    "storage": {
        "db", "sqlite", "postgres", "postgresql", "네온", "파일", "로컬",
        "디지털", "저장소", "동기화", "통계", "상태", "추출", "삭제", "지워", "비워",
    },
    "content": {
        "뉴스", "기사", "정보", "수집", "크롤링", "rss", "조회", "관점", "이슈", "언론사", "분야",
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
        elif tool_name == "get_sqlite_file_info":
            bonus -= 3.5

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