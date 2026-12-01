from datetime import datetime, timedelta
import re
import sys
import threading
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from NEWS.core.llm_router import extract_json, invoke_llm_with_fallback
from NEWS.core.schedule_planner import (
    _parse_standard_datetime,
    build_multi_rss_configs,
    build_schedule_request_with_llm as _core_build_schedule_request,
    format_seconds_hms,
    parse_schedule_plan as _core_parse_schedule_plan,
    summarize_rss_configs,
)
from NEWS.core.storage_backend import DEFAULT_SQLITE_PATH, get_active_storage_backend
from NEWS.crawler.plan_sources_from_request import execute_rss_request
from NEWS.crawler.rss_base_crawler import crawl_multiple_rss_sources

_CRAWL_LOCK = threading.Lock()
_CRAWL_STATE_LOCK = threading.Lock()
_IS_CRAWLING = False

_SCHEDULE_LOCK = threading.Lock()
_SCHEDULE_STOP_EVENT: Optional[threading.Event] = None
_SCHEDULE_THREAD: Optional[threading.Thread] = None
_SCHEDULE_INFO: Dict[str, Any] = {"active": False}
_SCHEDULE_HISTORY: List[str] = []


def is_crawling() -> bool:
    with _CRAWL_STATE_LOCK:
        return _IS_CRAWLING


def _set_crawling(active: bool) -> None:
    global _IS_CRAWLING
    with _CRAWL_STATE_LOCK:
        _IS_CRAWLING = active


def _default_llm_json(prompt: str) -> Optional[Dict[str, Any]]:
    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.0,
        max_tokens=180,
        prefer_local=None,
    )
    return extract_json(raw or "")


def _default_llm_text(prompt: str) -> Optional[str]:
    return invoke_llm_with_fallback(
        messages=[
            SystemMessage(content="오직 정제된 수집 요청 한 문장만 출력하세요."),
            HumanMessage(content=prompt),
        ],
        temperature=0.0,
        max_tokens=150,
        prefer_local=None,
    )


def _extract_saved_count(result: Any) -> int:
    if isinstance(result, bool) or result is None:
        return 0
    if isinstance(result, (int, float)):
        return max(0, int(result))
    if isinstance(result, dict):
        for key in (
            "saved_count",
            "saved_total",
            "saved",
            "inserted_count",
            "processed_total",
            "count",
        ):
            val = result.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return max(0, int(val))
    return 0


def plan_rss_schedule(
    user_request: str,
    *,
    interval_seconds: Optional[float] = None,
    until_iso: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    request_text: Optional[str] = None,
    limit: Optional[int] = None,
    reference_now: Optional[datetime] = None,
) -> Dict[str, Any]:
    chosen: Dict[str, Any] = {}
    if interval_seconds is not None:
        chosen["interval_seconds"] = interval_seconds
    if until_iso:
        chosen["until_iso"] = until_iso
    if duration_seconds is not None:
        chosen["duration_seconds"] = duration_seconds
    if request_text:
        chosen["request_text"] = request_text
    if limit is not None:
        chosen["limit"] = limit

    plan = _core_parse_schedule_plan(
        user_text=user_request,
        chosen=chosen,
        llm_json_fn=_default_llm_json,
        llm_text_fn=_default_llm_text,
        reference_now=reference_now,
    )
    cleaned_req = str(plan.get("request_text") or "").strip()
    if limit is not None and not isinstance(limit, bool):
        try:
            lim_int = int(str(limit).strip())
            if lim_int > 0 and cleaned_req and not re.search(r"\d+\s*개", cleaned_req):
                cleaned_req = f"{cleaned_req} {lim_int}개씩".strip()
        except Exception:
            pass
    plan["request_text"] = cleaned_req
    return plan


def ensure_schedule_plan(
    plan: Optional[Dict[str, Any]] = None,
    *,
    user_request: Optional[str] = None,
    chosen: Optional[Dict[str, Any]] = None,
    reference_now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """기존 plan이 없거나 불완전하면 요청 텍스트 기반으로 즉석 plan을 생성합니다."""
    base = dict(plan or {})
    raw_text = (
        user_request
        or base.get("user_request")
        or base.get("request_text")
        or ""
    ).strip()

    has_times = bool(
        (base.get("started_at") or base.get("started_at_iso"))
        and (base.get("deadline") or base.get("deadline_iso"))
        and (base.get("interval_sec") or base.get("interval_seconds"))
    )
    if has_times and base.get("request_text"):
        return base

    hint = dict(chosen or {})
    for k in ("interval_seconds", "until_iso", "duration_seconds", "request_text", "limit"):
        if base.get(k) is not None and k not in hint:
            hint[k] = base[k]

    built = plan_rss_schedule(
        user_request=raw_text or str(hint.get("request_text") or "뉴스 수집"),
        interval_seconds=hint.get("interval_seconds"),
        until_iso=hint.get("until_iso"),
        duration_seconds=hint.get("duration_seconds"),
        request_text=hint.get("request_text"),
        limit=hint.get("limit"),
        reference_now=reference_now,
    )
    built.update({k: v for k, v in base.items() if v is not None})
    return built


def _normalize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    now = datetime.now()
    started_at = (
        _parse_standard_datetime(plan.get("started_at"))
        or _parse_standard_datetime(plan.get("started_at_iso"))
        or now
    )
    deadline = (
        _parse_standard_datetime(plan.get("deadline"))
        or _parse_standard_datetime(plan.get("deadline_iso"))
    )
    interval_raw = plan.get("interval_sec")
    try:
        interval_sec = max(5.0, float(interval_raw)) if interval_raw is not None else 600.0
    except Exception:
        interval_sec = 600.0

    if deadline is None:
        deadline = started_at + timedelta(seconds=interval_sec * 6)
    if deadline <= now:
        deadline = now + timedelta(seconds=interval_sec)

    request_text = str(plan.get("request_text") or "").strip()
    return {
        "started_at": started_at,
        "started_at_iso": started_at.isoformat(timespec="seconds"),
        "deadline": deadline,
        "deadline_iso": deadline.isoformat(timespec="seconds"),
        "interval_sec": interval_sec,
        "interval_text": str(plan.get("interval_text") or format_seconds_hms(interval_sec)),
        "request_text": request_text,
    }


def _run_single_tick(
    *,
    request_text: str,
    run_idx: int,
    next_run_at: Optional[datetime],
    storage_mode: Optional[str],
    sqlite_path: str,
    on_tick_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> None:
    tick_start = datetime.now()
    next_str = next_run_at.isoformat(timespec="seconds") if next_run_at else None

    if not _CRAWL_LOCK.acquire(blocking=False):
        line = f"#{run_idx} ({tick_start.strftime('%H:%M:%S')}) 다른 수집 진행 중으로 건너뜀"
        with _SCHEDULE_LOCK:
            _SCHEDULE_HISTORY.append(line)
            _SCHEDULE_INFO["last_run_summary"] = line
            _SCHEDULE_INFO["next_run_at"] = next_str
        if on_tick_event:
            on_tick_event({"event": "skipped", "run_idx": run_idx, "summary": line})
        return

    _set_crawling(True)
    tick_saved = 0
    last_seen_source_saved: Dict[int, int] = {}

    try:
        configs = build_multi_rss_configs(request_text, sqlite_path, None)
        total_sources = len(configs)
        effective_mode = storage_mode or get_active_storage_backend()

        def _on_item_progress(
            src_idx: int,
            source_name: str,
            category: str,
            item_idx: int,
            item_total: int,
            source_saved: int,
        ) -> None:
            nonlocal tick_saved
            prev_saved = last_seen_source_saved.get(src_idx, 0)
            delta = max(0, source_saved - prev_saved)
            if delta > 0:
                last_seen_source_saved[src_idx] = source_saved
                tick_saved += delta

            with _SCHEDULE_LOCK:
                if _SCHEDULE_INFO.get("active"):
                    _SCHEDULE_INFO["run_idx"] = run_idx
                    _SCHEDULE_INFO["current_source"] = source_name
                    _SCHEDULE_INFO["current_category"] = category
                    _SCHEDULE_INFO["source_progress"] = f"{src_idx}/{total_sources}"
                    _SCHEDULE_INFO["item_progress"] = f"{item_idx}/{item_total}"
                    _SCHEDULE_INFO["current_tick_saved"] = tick_saved
                    _SCHEDULE_INFO["total_saved"] = int(_SCHEDULE_INFO.get("total_saved") or 0) + delta
                    _SCHEDULE_INFO["rss_retrieved_count"] = int(_SCHEDULE_INFO.get("rss_retrieved_count") or 0) + delta

            if on_tick_event:
                on_tick_event({
                    "event": "item_progress",
                    "run_idx": run_idx,
                    "src_idx": src_idx,
                    "total_sources": total_sources,
                    "source_name": source_name,
                    "category": category,
                    "item_idx": item_idx,
                    "item_total": item_total,
                    "delta_saved": delta,
                    "tick_saved": tick_saved,
                })

        if configs:
            raw_res = crawl_multiple_rss_sources(
                sources_config=configs,
                storage_mode=effective_mode,
                sqlite_path=sqlite_path,
                on_item_progress=_on_item_progress,
            )
            final_tick_saved = _extract_saved_count(raw_res)
        else:
            raw_res = execute_rss_request(
                request_text=request_text,
                storage_mode=effective_mode,
                sqlite_path=sqlite_path,
            )
            final_tick_saved = _extract_saved_count(raw_res)

        unaccounted_delta = max(0, final_tick_saved - tick_saved)
        tick_end = datetime.now()
        elapsed_str = format_seconds_hms((tick_end - tick_start).total_seconds())
        summary = (
            f"#{run_idx} ({tick_start.strftime('%H:%M:%S')}~{tick_end.strftime('%H:%M:%S')}, "
            f"{elapsed_str}) 저장 {final_tick_saved}건"
        )

        with _SCHEDULE_LOCK:
            _SCHEDULE_HISTORY.append(summary)
            _SCHEDULE_INFO["run_idx"] = run_idx
            _SCHEDULE_INFO["last_run_summary"] = summary
            _SCHEDULE_INFO["next_run_at"] = next_str
            if unaccounted_delta > 0:
                _SCHEDULE_INFO["total_saved"] = int(_SCHEDULE_INFO.get("total_saved") or 0) + unaccounted_delta
                _SCHEDULE_INFO["rss_retrieved_count"] = int(_SCHEDULE_INFO.get("rss_retrieved_count") or 0) + unaccounted_delta

        if on_tick_event:
            on_tick_event({
                "event": "tick_done",
                "run_idx": run_idx,
                "saved_count": final_tick_saved,
                "summary": summary,
            })
    except Exception as e:
        tick_err = datetime.now()
        print(f"[CORE_SCHED] tick #{run_idx} error: {type(e).__name__}: {e}", file=sys.stderr)
        err_line = f"#{run_idx} ({tick_start.strftime('%H:%M:%S')}~{tick_err.strftime('%H:%M:%S')}) 오류: {e}"
        with _SCHEDULE_LOCK:
            _SCHEDULE_HISTORY.append(err_line)
            _SCHEDULE_INFO["last_run_summary"] = err_line
            _SCHEDULE_INFO["next_run_at"] = next_str
        if on_tick_event:
            on_tick_event({"event": "tick_error", "run_idx": run_idx, "error": str(e)})
    finally:
        _set_crawling(False)
        _CRAWL_LOCK.release()


def start_core_rss_schedule(
    plan: Optional[Dict[str, Any]] = None,
    *,
    user_request: Optional[str] = None,
    chosen: Optional[Dict[str, Any]] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
    on_tick_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_finished: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    global _SCHEDULE_STOP_EVENT, _SCHEDULE_THREAD, _SCHEDULE_INFO, _SCHEDULE_HISTORY

    resolved_plan = ensure_schedule_plan(
        plan=plan,
        user_request=user_request,
        chosen=chosen,
    )
    norm = _normalize_plan(resolved_plan)
    effective_sqlite = (sqlite_path or "").strip() or DEFAULT_SQLITE_PATH
    effective_mode = (storage_mode or "").strip().lower() or get_active_storage_backend()
    configs = build_multi_rss_configs(norm["request_text"], effective_sqlite, None)
    target_summary = summarize_rss_configs(configs)

    with _SCHEDULE_LOCK:
        if _SCHEDULE_INFO.get("active"):
            return {
                "status": "already_active",
                "schedule": dict(_SCHEDULE_INFO),
            }

        stop_event = threading.Event()
        _SCHEDULE_STOP_EVENT = stop_event
        _SCHEDULE_HISTORY = []
        _SCHEDULE_INFO = {
            "active": True,
            "started_at": norm["started_at_iso"],
            "deadline": norm["deadline_iso"],
            "interval_sec": norm["interval_sec"],
            "interval_text": norm["interval_text"],
            "request_text": norm["request_text"],
            "target_summary": target_summary,
            "storage_mode": effective_mode,
            "sqlite_path": effective_sqlite,
            "run_idx": 0,
            "current_tick_saved": 0,
            "total_saved": 0,
            "rss_retrieved_count": 0,
            "last_run_summary": None,
            "next_run_at": norm["started_at_iso"],
        }

        def _runner() -> None:
            global _SCHEDULE_STOP_EVENT, _SCHEDULE_INFO
            run_idx = 0
            next_run_at = datetime.now()
            deadline_dt: datetime = norm["deadline"]
            interval_sec: float = norm["interval_sec"]

            while not stop_event.is_set():
                if datetime.now() > deadline_dt:
                    break

                run_idx += 1
                candidate_next = next_run_at + timedelta(seconds=interval_sec)
                while candidate_next <= datetime.now():
                    candidate_next += timedelta(seconds=interval_sec)
                upcoming_next = candidate_next if candidate_next <= deadline_dt else None

                _run_single_tick(
                    request_text=norm["request_text"],
                    run_idx=run_idx,
                    next_run_at=upcoming_next,
                    storage_mode=effective_mode,
                    sqlite_path=effective_sqlite,
                    on_tick_event=on_tick_event,
                )

                next_run_at = candidate_next
                if next_run_at > deadline_dt:
                    break

                wait_sec = (next_run_at - datetime.now()).total_seconds()
                if wait_sec > 0 and stop_event.wait(timeout=wait_sec):
                    break

            stopped_by_user = stop_event.is_set()
            with _SCHEDULE_LOCK:
                if _SCHEDULE_STOP_EVENT is stop_event:
                    final_snapshot = dict(_SCHEDULE_INFO)
                    final_snapshot["active"] = False
                    final_snapshot["stopped_by_user"] = stopped_by_user
                    final_snapshot["ended_at"] = datetime.now().isoformat(timespec="seconds")
                    final_snapshot["history"] = list(_SCHEDULE_HISTORY)
                    _SCHEDULE_INFO = {"active": False}
                    _SCHEDULE_STOP_EVENT = None
                else:
                    final_snapshot = {
                        "active": False,
                        "stopped_by_user": stopped_by_user,
                        "history": list(_SCHEDULE_HISTORY),
                    }

            if on_finished:
                on_finished(final_snapshot)

        t = threading.Thread(target=_runner, name="core-rss-schedule", daemon=True)
        _SCHEDULE_THREAD = t
        t.start()

    return {
        "status": "started",
        "started_at": norm["started_at_iso"],
        "deadline": norm["deadline_iso"],
        "interval_sec": norm["interval_sec"],
        "interval_text": norm["interval_text"],
        "request_text": norm["request_text"],
        "target_summary": target_summary,
        "storage_mode": effective_mode,
    }


def stop_core_rss_schedule() -> Dict[str, Any]:
    global _SCHEDULE_STOP_EVENT, _SCHEDULE_INFO

    with _SCHEDULE_LOCK:
        was_active = bool(_SCHEDULE_INFO.get("active"))
        prev_info = dict(_SCHEDULE_INFO)
        prev_info["history"] = list(_SCHEDULE_HISTORY)
        if _SCHEDULE_STOP_EVENT is not None:
            _SCHEDULE_STOP_EVENT.set()
            _SCHEDULE_STOP_EVENT = None
        _SCHEDULE_INFO = {"active": False}

    return {
        "status": "ok",
        "stopped": was_active,
        "is_crawling_now": is_crawling(),
        "prev_info": prev_info,
    }


def get_core_rss_schedule_status() -> Dict[str, Any]:
    with _SCHEDULE_LOCK:
        info = dict(_SCHEDULE_INFO)
        info["history"] = list(_SCHEDULE_HISTORY)
    info["is_crawling_now"] = is_crawling()
    return info