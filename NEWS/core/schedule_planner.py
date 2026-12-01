import re
import sys
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional


def to_nonneg_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(str(val).strip())
        return num if num >= 0 else default
    except Exception:
        return default


def format_seconds_hms(total_sec: float) -> str:
    sec_int = max(0, int(round(total_sec)))
    h, rem = divmod(sec_int, 3600)
    m, s = divmod(rem, 60)
    parts: List[str] = []
    if h:
        parts.append(f"{h}시간")
    if m:
        parts.append(f"{m}분")
    if s or not parts:
        parts.append(f"{s}초")
    return " ".join(parts)


def _parse_standard_datetime(val: Any) -> Optional[datetime]:
    if isinstance(val, datetime):
        return val
    if val is None:
        return None
    raw = str(val).strip()
    if not raw or raw.lower() in ("null", "none"):
        return None
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except Exception:
        return None


def _unit_to_seconds(val: float, unit: str) -> float:
    if unit == "시간":
        return val * 3600.0
    if unit == "분":
        return val * 60.0
    return val


def _extract_plan_with_llm(
    user_text: str,
    now: datetime,
    chosen: Optional[Dict[str, Any]],
    llm_json_fn: Callable[[str], Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    hint_json = ""
    if isinstance(chosen, dict) and chosen:
        hint_json = f"\n초기 추출 힌트: {chosen}"

    prompt = (
        "당신은 뉴스 RSS 주기 수집 요청을 표준 시간(ISO-8601) 계획으로 변환하는 파서입니다.\n"
        "현재 기준 시각을 참고해 시작 시각, 종료 시각, 반복 텀(초), 정제된 수집 요청을 JSON으로 반환하세요.\n\n"
        "반환 스키마:\n"
        "{\n"
        '  "started_at_iso": "YYYY-MM-DDTHH:MM:SS",\n'
        '  "deadline_iso": "YYYY-MM-DDTHH:MM:SS 또는 null",\n'
        '  "interval_seconds": 양수(초) 또는 null,\n'
        '  "request_text": "기간/반복 표현을 뺀 수집 대상·개수·키워드 요청 문장"\n'
        "}\n\n"
        "규칙:\n"
        "1. started_at_iso가 명시되지 않았으면 현재 시각을 그대로 사용하세요.\n"
        "2. 종료 시각('~까지')이나 지속 시간('~동안')이 있으면 이를 반영해 deadline_iso를 계산하세요. "
        "종료/지속 언급이 전혀 없으면 deadline_iso는 null로 두세요.\n"
        "3. 반복 텀('N분마다', 'N분에', 'N시간 간격' 등)이 있으면 interval_seconds를 초 단위 숫자로 계산하세요. "
        "언급이 없으면 interval_seconds는 null로 두세요.\n"
        "4. request_text에는 '까지/동안/마다/간격' 같은 스케줄 제어 표현을 빼고 "
        "수집할 언론사·분야·키워드·개수(N개씩 등)만 남기세요.\n"
        "5. 마크다운, 코드블록, 설명 없이 순수 JSON 1개만 출력하세요.\n\n"
        f"현재 기준 시각: {now.isoformat(timespec='seconds')}\n"
        f"사용자 원문: {user_text!r}{hint_json}"
    )
    parsed = llm_json_fn(prompt)
    return parsed if isinstance(parsed, dict) else None


def _fallback_interval_seconds(user_text: str, chosen: Optional[Dict[str, Any]]) -> Optional[float]:
    if isinstance(chosen, dict):
        h = to_nonneg_float(chosen.get("interval_hours"), 0.0) or 0.0
        m = to_nonneg_float(chosen.get("interval_minutes"), 0.0) or 0.0
        s = to_nonneg_float(chosen.get("interval_seconds"), 0.0) or 0.0
        total = h * 3600.0 + m * 60.0 + s
        if total > 0:
            return total

    m_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(시간|분|초)\s*(?:마다|텀|간격|에(?=\s|$|\d))",
        user_text or "",
    )
    if not m_match:
        return None
    return _unit_to_seconds(float(m_match.group(1)), m_match.group(2))


def _fallback_deadline(
    base_time: datetime,
    user_text: str,
    chosen: Optional[Dict[str, Any]],
) -> Optional[datetime]:
    if isinstance(chosen, dict):
        dt = _parse_standard_datetime(chosen.get("until_iso") or chosen.get("deadline_iso"))
        if dt is not None:
            return dt
        dh = to_nonneg_float(chosen.get("duration_hours"), 0.0) or 0.0
        dm = to_nonneg_float(chosen.get("duration_minutes"), 0.0) or 0.0
        ds = to_nonneg_float(chosen.get("duration_seconds"), 0.0) or 0.0
        dur = dh * 3600.0 + dm * 60.0 + ds
        if dur > 0:
            return base_time + timedelta(seconds=dur)

    d_match = re.search(r"(\d+(?:\.\d+)?)\s*(시간|분|초)\s*동안", user_text or "")
    if d_match:
        sec = _unit_to_seconds(float(d_match.group(1)), d_match.group(2))
        if sec > 0:
            return base_time + timedelta(seconds=sec)
    return None


def _clean_request_text_fallback(user_text: str, hint: str = "") -> str:
    if hint and hint.lower() not in ("null", "none"):
        return hint.strip()
    cleaned = re.sub(r"\d+(?:\.\d+)?\s*(?:시간|분|초)\s*동안", " ", user_text or "")
    cleaned = re.sub(
        r"\d+(?:\.\d+)?\s*(?:시간|분|초)\s*(?:마다|텀|간격|에(?=\s|$|\d))",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or (user_text or "").strip()


def build_schedule_request_with_llm(
    user_text: str,
    chosen: Optional[Dict[str, Any]] = None,
    call_llm_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> str:
    hint = str((chosen or {}).get("request_text") or "").strip()
    if callable(call_llm_fn):
        prompt = (
            "다음 요청에서 스케줄 기간('~까지', '~동안')과 반복 주기('~마다', '~간격', '~분에')만 제거하고 "
            "수집 대상·분야·언론사·개수·키워드는 유지한 한국어 한 문장만 출력하세요.\n"
            f"원문: {user_text}\n"
            f"힌트: {hint or '없음'}"
        )
        try:
            out = call_llm_fn(prompt)
            cleaned = str(out or "").strip().strip('"').strip("'").strip("`")
            if cleaned:
                return cleaned
        except Exception as e:
            print(f"[SCHEDULE_PLANNER] request text LLM error: {e}", file=sys.stderr)

    return _clean_request_text_fallback(user_text, hint)


def parse_schedule_plan(
    user_text: str,
    chosen: Optional[Dict[str, Any]] = None,
    llm_json_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    llm_text_fn: Optional[Callable[[str], Optional[str]]] = None,
    default_interval_sec: float = 600.0,
    default_duration_sec: float = 3600.0,
    reference_now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    시작 시각, 종료 시각, 반복 텀을 표준 시각(datetime / ISO / 초)으로 정규화합니다.
    """
    base_now = reference_now or datetime.now()
    regex_interval = _fallback_interval_seconds(user_text, chosen)
    regex_deadline = _fallback_deadline(base_now, user_text, chosen)

    need_llm = not (regex_interval and regex_deadline)
    llm_parsed = (
        _extract_plan_with_llm(user_text, base_now, chosen, llm_json_fn)
        if (need_llm and callable(llm_json_fn))
        else None
    )

    started_at = (
        _parse_standard_datetime((llm_parsed or {}).get("started_at_iso"))
        or _parse_standard_datetime((chosen or {}).get("started_at_iso"))
        or base_now
    )

    interval_raw = regex_interval
    if interval_raw is None:
        interval_raw = to_nonneg_float((llm_parsed or {}).get("interval_seconds"))
    if interval_raw is None or interval_raw <= 0:
        interval_raw = _fallback_interval_seconds(user_text, chosen)
    interval_sec = max(
        5.0,
        float(interval_raw if interval_raw and interval_raw > 0 else default_interval_sec),
    )

    deadline = regex_deadline
    if deadline is None:
        deadline = _parse_standard_datetime((llm_parsed or {}).get("deadline_iso"))
    if deadline is None:
        deadline = _fallback_deadline(started_at, user_text, chosen)
    if deadline is None:
        deadline = started_at + timedelta(seconds=max(interval_sec, default_duration_sec))

    # 파싱 지연 등으로 deadline이 이미 현재 시각 이하가 된 경우 최소 1회 실행 가능하도록 보정
    current_now = datetime.now()
    if deadline <= current_now:
        deadline = current_now + timedelta(seconds=interval_sec)

    llm_req = str((llm_parsed or {}).get("request_text") or "").strip()
    merged_chosen = dict(chosen or {})
    if llm_req and llm_req.lower() not in ("null", "none"):
        merged_chosen["request_text"] = llm_req

    request_text = build_schedule_request_with_llm(
        user_text=user_text,
        chosen=merged_chosen,
        call_llm_fn=llm_text_fn if need_llm else None,
    )

    return {
        "started_at": started_at,
        "started_at_iso": started_at.isoformat(timespec="seconds"),
        "deadline": deadline,
        "deadline_iso": deadline.isoformat(timespec="seconds"),
        "interval_sec": interval_sec,
        "interval_text": format_seconds_hms(interval_sec),
        "request_text": request_text,
    }


def build_multi_rss_configs(
    request_text: str,
    sqlite_path: str,
    mcp_tools: Any = None,
) -> List[Dict[str, Any]]:
    try:
        from NEWS.crawler.plan_sources_from_request import plan_sources_from_request

        planned = plan_sources_from_request(request_text)
        if isinstance(planned, dict) and planned.get("configs"):
            configs: List[Dict[str, Any]] = []
            for cfg in planned["configs"]:
                item = dict(cfg)
                item.setdefault("sqlite_path", sqlite_path)
                configs.append(item)
            return configs
    except Exception:
        pass

    if mcp_tools is not None and hasattr(mcp_tools, "build_rss_sources_config"):
        built = mcp_tools.build_rss_sources_config(request_text)
        if isinstance(built, list) and built:
            return built

    return []


def summarize_rss_configs(configs: List[Dict[str, Any]]) -> str:
    if not configs:
        return "자동 매칭"
    parts: List[str] = []
    for c in configs:
        name = str(c.get("source_name") or c.get("source") or "RSS").strip()
        cat = str(c.get("category") or "").strip()
        lim = c.get("limit")
        lim_str = "최대" if lim is None else f"{lim}개"
        label = f"{name}({cat})" if cat else name
        parts.append(f"{label} {lim_str}")
    return ", ".join(parts)