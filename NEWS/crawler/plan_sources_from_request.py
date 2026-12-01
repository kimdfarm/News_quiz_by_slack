import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

from NEWS.core.llm_router import extract_json, invoke_llm_with_fallback

from NEWS.core.storage_state import (
    is_mode_only_request,
    resolve_storage_mode_for_request,
)
from NEWS.crawler.rss_sources import load_press_rss_map

load_dotenv()


def _extract_explicit_limit(request_text: str) -> Optional[int]:
    if not request_text:
        return None
    m = re.search(r"(?:각\s*)?(\d+)\s*(?:개|건|기사|뉴스)", request_text)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 50:
            return val
    return None


def _parse_optional_limit(raw_val: Any) -> Optional[int]:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, int):
        return raw_val if raw_val > 0 else None
    if isinstance(raw_val, str):
        cleaned = raw_val.strip().lower()
        if not cleaned or cleaned in ("null", "none", "all", "unlimited"):
            return None
        if cleaned.isdigit():
            val = int(cleaned)
            return val if val > 0 else None
    return None


def _infer_llm_plan(
    request_text: str,
    available_summary: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    catalog_lines = [
        f'- 키(source_name): "{item["source_name"]}", 분야(category): "{item["category"]}"'
        for item in available_summary
    ]
    catalog_text = "\n".join(catalog_lines)

    system_prompt = (
        "당신은 RSS 뉴스 수집 요청을 분석해 등록된 RSS 소스 목록과 유연하게 매칭하는 플래너입니다.\n"
        "제공된 '등록된 RSS 소스 목록'의 키(source_name) 이름과 분야(category)를 보고 "
        "사용자 요청 의도에 가장 알맞은 소스들을 선택해 오직 순수 JSON 객체 1개만 출력하세요.\n"
        "마크다운 코드블록(```)이나 부가 설명은 절대 쓰지 마세요.\n\n"
        "출력 스키마:\n"
        "{\n"
        '  "default_limit": null,\n'
        '  "configs": [\n'
        '    {"source_name": "목록의 정확한 source_name", "category": "카테고리", "limit": null}\n'
        "  ],\n"
        '  "unsupported_items": []\n'
        "}\n\n"
        "판단 원칙:\n"
        "1. 요청에 '전부', '모두', '전체' 등 제한 없이 피드 내 항목을 가져오려는 의도가 있으면 "
        "limit와 default_limit을 작은 숫자로 고정하지 말고 null로 판단하세요.\n"
        "2. 요청에 구체적인 숫자가 있으면 그 개수를 limit와 default_limit에 반영하세요.\n"
        "3. 개수도 없고 제한 없는 수집 의도도 아닌 일반 요청일 때만 문맥에 맞게 적당한 개수를 정하세요.\n"
        "4. 특정 분야(예: IT, 경제, 정치, 스포츠 등)나 키워드가 있으면 목록에서 해당 분야/키워드와 관련된 "
        "source_name과 category를 우선 선택하세요.\n"
        "5. 등록된 RSS 목록에 없는 주제는 unsupported_items에 넣으세요."
    )
    user_prompt = (
        f"등록된 RSS 소스 목록:\n{catalog_text}\n\n"
        f"사용자 요청: {request_text}"
    )

    plan_max_tokens = min(int(os.getenv("PLAN_MAX_TOKENS", "600")), 1000)
    prefer_local = (
        (os.getenv("PREFER_LOCAL_LLM") or "true").strip().lower()
        not in ("0", "false", "no", "off")
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    for pref in ([prefer_local, False] if prefer_local else [False]):
        raw = invoke_llm_with_fallback(
            messages=messages,
            temperature=0.0,
            max_tokens=plan_max_tokens,
            prefer_local=pref,
        )
        parsed = extract_json(raw or "")
        if isinstance(parsed, dict) and isinstance(parsed.get("configs"), list):
            return parsed
        print(
            f"[DEBUG] _infer_llm_plan 파싱 실패 (prefer_local={pref}): raw={raw!r}",
            file=sys.stderr,
        )

    return None


def _build_status_message(
    configs: List[Dict[str, Any]], unsupported_items: List[str]
) -> str:
    unsupported_clean = [
        str(x).strip() for x in (unsupported_items or []) if str(x).strip()
    ]
    if not configs and unsupported_clean:
        return (
            f"요청하신 항목({', '.join(unsupported_clean)})은 RSS가 제공하지 않아"
            " 수집을 실행하지 않습니다."
        )
    if not configs:
        return "요청하신 내용에 맞는 RSS 소스를 찾지 못해 수집을 실행하지 않습니다."
    if unsupported_clean:
        return (
            f"일부분({', '.join(unsupported_clean)})은 RSS가 제공하지 않습니다."
            " 가능한 항목만 수집합니다."
        )
    return ""


def plan_sources_from_request(
    request_text: str,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    effective_mode = resolve_storage_mode_for_request(
        request_text=request_text,
        explicit_storage_mode=storage_mode,
        persist_command=True,
    )

    if is_mode_only_request(request_text):
        return {
            "storage_mode": effective_mode,
            "default_limit": None,
            "mode_updated": True,
            "configs": [],
            "unsupported_items": [],
            "message": f"저장 모드를 `{effective_mode}`로 변경했습니다.",
        }

    press_map = load_press_rss_map()
    available_summary = [
        {
            "source_name": name,
            "category": info.get("category", "종합"),
        }
        for name, info in press_map.items()
    ]

    parsed = _infer_llm_plan(
        request_text=request_text, available_summary=available_summary
    )
    if not parsed:
        return {
            "storage_mode": effective_mode,
            "default_limit": None,
            "mode_updated": False,
            "configs": [],
            "unsupported_items": (
                [request_text.strip()] if (request_text or "").strip() else []
            ),
            "message": "요청을 추론할 수 없어 수집을 실행하지 않았습니다.",
        }

    explicit_limit = _extract_explicit_limit(request_text)
    llm_default_limit = _parse_optional_limit(parsed.get("default_limit"))
    default_limit = (
        explicit_limit if explicit_limit is not None else llm_default_limit
    )
    raw_unsupported = parsed.get("unsupported_items")
    unsupported_items = (
        [str(x).strip() for x in raw_unsupported if str(x).strip()]
        if isinstance(raw_unsupported, list)
        else []
    )

    final_configs: List[Dict[str, Any]] = []
    seen_sources = set()

    for item in parsed.get("configs") or []:
        if not isinstance(item, dict):
            continue
        src_name = str(item.get("source_name") or "").strip()
        if not src_name or src_name not in press_map or src_name in seen_sources:
            continue

        base_entry = press_map[src_name]
        urls = list(base_entry.get("urls") or [])
        if not urls:
            continue

        seen_sources.add(src_name)
        raw_item_limit = (
            item.get("limit") if "limit" in item else default_limit
        )
        item_limit = (
            explicit_limit
            if explicit_limit is not None
            else _parse_optional_limit(raw_item_limit)
        )
        cfg: Dict[str, Any] = {
            "source_name": src_name,
            "category": str(
                item.get("category") or base_entry.get("category") or "종합"
            ).strip(),
            "rss_urls": urls,
            "storage_mode": effective_mode,
            "limit": item_limit,
        }
        if sqlite_path:
            cfg["sqlite_path"] = sqlite_path
        final_configs.append(cfg)

    status_message = _build_status_message(final_configs, unsupported_items)

    return {
        "storage_mode": effective_mode,
        "default_limit": default_limit,
        "mode_updated": False,
        "configs": final_configs,
        "unsupported_items": unsupported_items,
        "message": status_message,
    }


def execute_rss_request(
    request_text: str,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """요청 계획에 따라 RSS 뉴스를 수집하고 전체 메타데이터·수집 결과를 dict로 반환합니다."""
    from NEWS.crawler.rss_base_crawler import crawl_multiple_rss_sources

    planned = plan_sources_from_request(
        request_text=request_text,
        storage_mode=storage_mode,
        sqlite_path=sqlite_path,
    )

    if planned.get("mode_updated"):
        return {
            "status": "mode_updated",
            "planned": planned,
            "processed_total": 0,
            "skipped_crawl": True,
            "message": planned.get("message") or "",
            "articles": [],
        }

    configs = planned.get("configs") or []
    effective_mode = planned.get("storage_mode")
    message = planned.get("message") or ""

    if not configs:
        return {
            "status": "skipped",
            "planned": planned,
            "processed_total": 0,
            "skipped_crawl": True,
            "message": message
            or "요청하신 항목은 RSS가 제공하지 않아 수집을 실행하지 않습니다.",
            "articles": [],
        }

    crawl_res = crawl_multiple_rss_sources(
        sources_config=configs,
        limit=planned.get("default_limit"),
        storage_mode=effective_mode,
        sqlite_path=sqlite_path,
        on_progress=on_progress,
    )

    return {
        "status": "ok",
        "planned": planned,
        "processed_total": crawl_res.get("saved_total", 0),
        "skipped_total": crawl_res.get("skipped_total", 0),
        "backup_total": crawl_res.get("backup_total", 0),
        "sources": crawl_res.get("sources", []),
        "articles": crawl_res.get("articles", []),
        "skipped_crawl": False,
        "message": message,
    }


def parse_help_topic(text: str) -> Optional[str]:
    """
    예: "--help", "도움말", "--help rss", "도움말 저장소" 등에서 주제를 추출합니다.
    도움말 요청이 아니면 None을 반환합니다.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return None

    lowered = cleaned.lower()
    if lowered in ("--help", "-h", "help", "도움말"):
        return "all"

    for prefix in ("--help ", "-h ", "help ", "도움말 "):
        if lowered.startswith(prefix):
            topic = cleaned[len(prefix) :].strip()
            return topic or "all"

    return None


def get_rss_crawling_guide(topic: Optional[str] = None) -> str:
    """
    요청된 주제에 맞는 RSS 수집 및 저장소 안내 문구를 반환합니다.
    """
    t = (topic or "all").strip().lower()
    if t in ("storage", "db", "저장소", "sqlite", "postgres"):
        return (
            "*저장소 모드 안내*\n"
            "• `sqlite` 또는 `postgres`로 전환을 요청할 수 있습니다.\n"
            "• `.sqlite` / `.json` 파일 첨부를 통한 검증 및 병합도 지원합니다."
        )
    return (
        "*RSS 뉴스 수집 도움말*\n"
        "• 예: `연합/경제, 경향/IT 각각 3개씩 RSS 가져와줘`\n"
        "• 수집 진행 중에는 메시지 1개를 실시간 수정(`chat.update`)하고, 끝나면 완료 메시지 1개를 보냅니다.\n"
        "• 중단이 필요하면 `!stop`을 입력하세요."
    )