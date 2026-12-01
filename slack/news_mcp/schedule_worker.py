from datetime import datetime, timedelta
import re
import sys
import threading
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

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
from slack.llm_router import extract_json, invoke_llm_with_fallback

_CRAWL_LOCK = threading.Lock()
_CRAWL_STATE_LOCK = threading.Lock()
_IS_CRAWLING = False

_SCHEDULE_LOCK = threading.Lock()
_SCHEDULE_STOP_EVENT: Optional[threading.Event] = None
_SCHEDULE_THREAD: Optional[threading.Thread] = None
_SCHEDULE_INFO: Dict[str, Any] = {"active": False}


def is_crawling() -> bool:
    with _CRAWL_STATE_LOCK:
        return _IS_CRAWLING


def set_crawling(active: bool) -> None:
    global _IS_CRAWLING
    with _CRAWL_STATE_LOCK:
        _IS_CRAWLING = active


def _llm_json_helper(prompt: str) -> Optional[Dict[str, Any]]:
    raw = invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.0,
        max_tokens=180,
        prefer_local=True,
    )
    return extract_json(raw or "")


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


def _llm_text_helper(prompt: str) -> Optional[str]:
    return invoke_llm_with_fallback(
        messages=[
            SystemMessage(content="오직 정제된 수집 요청 한 문장만 출력하세요."),
            HumanMessage(content=prompt),
        ],
        temperature=0.0,
        max_tokens=150,
        prefer_local=True,
    )


def build_schedule_request_with_llm(
    user_text: str,
    chosen: Dict[str, Any],
    call_llm_fn: Optional[Any] = None,
) -> str:
    return _core_build_schedule_request(
        user_text=user_text,
        chosen=chosen,
        call_llm_fn=call_llm_fn or _llm_text_helper,
    )


def parse_schedule_plan(
    user_text: str,
    chosen: Dict[str, Any],
    reference_now: Optional[datetime] = None,
) -> Dict[str, Any]:
    return _core_parse_schedule_plan(
        user_text=user_text,
        chosen=chosen,
        llm_json_fn=_llm_json_helper,
        llm_text_fn=_llm_text_helper,
        reference_now=reference_now,
    )


def _normalize_worker_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """외부에서 전달된 plan의 시각/텀/개수 필드를 표준 타입으로 정규화합니다."""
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
    raw_limit = plan.get("limit")
    if raw_limit is not None and not isinstance(raw_limit, bool):
        try:
            lim_int = int(str(raw_limit).strip())
            if lim_int > 0 and request_text and not re.search(r"\d+\s*개", request_text):
                request_text = f"{request_text} {lim_int}개씩".strip()
        except Exception:
            pass

    return {
        "started_at": started_at,
        "started_at_iso": started_at.isoformat(timespec="seconds"),
        "deadline": deadline,
        "deadline_iso": deadline.isoformat(timespec="seconds"),
        "interval_sec": interval_sec,
        "interval_text": str(plan.get("interval_text") or format_seconds_hms(interval_sec)),
        "request_text": request_text,
    }


class _ScheduleTwoMessageReporter:
    """
    전체 주기 수집 동안
    [1] 진행 중 메시지 1개(chat.update로 갱신)
    [2] 최종 완료 메시지 1개(chat.postMessage 1회)
    총 2개의 메시지만 기록합니다.
    """

    def __init__(
        self,
        channel_id: Optional[str],
        client: Any,
        say: Any,
        request_text: str,
        target_summary: str,
        started_at: datetime,
        deadline: datetime,
        interval_text: str,
    ) -> None:
        self.channel_id = channel_id
        self.client = client
        self.say = say
        self.request_text = request_text
        self.target_summary = target_summary
        self.started_at = started_at
        self.deadline = deadline
        self.interval_text = interval_text

        self.progress_ts: Optional[str] = None
        self.current_status: str = "대기 중..."
        self.prev_run_summary: str = "없음 (첫 회차 진행 전)"
        self.next_run_text: str = started_at.strftime("%Y-%m-%d %H:%M:%S")
        self.run_idx: int = 0
        self.total_saved: int = 0
        self.history_lines: List[str] = []
        self._lock = threading.Lock()

    def _render_progress_text(self) -> str:
        now = datetime.now()
        rem_sec = max(0.0, (self.deadline - now).total_seconds())
        return (
            f"🔄 *[주기 RSS 수집 진행 중]* (텀: `{self.interval_text}`)\n"
            f"• 수집 요청: `{self.request_text}`\n"
            f"• 대상/개수: `{self.target_summary}`\n"
            f"• 현재 시각: `{now.strftime('%Y-%m-%d %H:%M:%S')}` | 남은 시간: `{format_seconds_hms(rem_sec)}`\n"
            f"• 스케줄 구간: `{self.started_at.strftime('%Y-%m-%d %H:%M:%S')}` ~ `{self.deadline.strftime('%Y-%m-%d %H:%M:%S')}`\n"
            f"• 이전 회차: {self.prev_run_summary}\n"
            f"• 현재 상태: {self.current_status}\n"
            f"• 누적 실적: `{self.run_idx}`회 실행 · `{self.total_saved}`건 저장 | 다음 예정: `{self.next_run_text}`"
        )

    def start(self) -> None:
        with self._lock:
            text = self._render_progress_text()
            if self.channel_id and self.client:
                try:
                    resp = self.client.chat_postMessage(channel=self.channel_id, text=text)
                    self.progress_ts = resp.get("ts")
                    return
                except Exception as e:
                    print(f"[SCHED_UI] initial post failed: {e}", file=sys.stderr)
            try:
                resp = self.say(text=text)
                if isinstance(resp, dict):
                    self.progress_ts = resp.get("ts")
            except Exception:
                pass

    def update(
        self,
        *,
        status: Optional[str] = None,
        prev_summary: Optional[str] = None,
        next_run_text: Optional[str] = None,
        run_idx: Optional[int] = None,
        total_saved: Optional[int] = None,
    ) -> None:
        with self._lock:
            if status is not None:
                self.current_status = status
            if prev_summary is not None:
                self.prev_run_summary = prev_summary
            if next_run_text is not None:
                self.next_run_text = next_run_text
            if run_idx is not None:
                self.run_idx = run_idx
            if total_saved is not None:
                self.total_saved = total_saved

            text = self._render_progress_text()
            if self.channel_id and self.client and self.progress_ts:
                try:
                    self.client.chat_update(
                        channel=self.channel_id,
                        ts=self.progress_ts,
                        text=text,
                    )
                except Exception as e:
                    print(f"[SCHED_UI] chat_update failed: {e}", file=sys.stderr)

    def record_tick_history(self, line: str) -> None:
        with self._lock:
            self.history_lines.append(line)

    def finish(self, stopped_by_user: bool = False) -> None:
        with self._lock:
            ended_at = datetime.now()
            end_str = ended_at.strftime("%Y-%m-%d %H:%M:%S")
            start_str = self.started_at.strftime("%Y-%m-%d %H:%M:%S")
            deadline_str = self.deadline.strftime("%Y-%m-%d %H:%M:%S")

            self.current_status = (
                f"🛑 사용자 중단 (`{end_str}`)"
                if stopped_by_user
                else f"🏁 스케줄 종료 (`{end_str}`)"
            )
            self.next_run_text = "종료됨"

            if self.channel_id and self.client and self.progress_ts:
                try:
                    self.client.chat_update(
                        channel=self.channel_id,
                        ts=self.progress_ts,
                        text=self._render_progress_text(),
                    )
                except Exception:
                    pass

            recent_logs = self.history_lines[-10:]
            history_block = (
                "\n".join(recent_logs)
                if recent_logs
                else "• 실행된 수집 이력이 없습니다."
            )
            if len(self.history_lines) > 10:
                history_block = (
                    f"• (이전 {len(self.history_lines) - 10}회차 생략)\n"
                    + history_block
                )

            title = (
                "🛑 *[주기 RSS 수집 중단 완료]*"
                if stopped_by_user
                else "✅ *[주기 RSS 수집 최종 완료]*"
            )
            final_msg = (
                f"{title}\n"
                f"• 수집 요청: `{self.request_text}` ({self.target_summary})\n"
                f"• 계획 구간: `{start_str}` ~ `{deadline_str}` (완료 시각: `{end_str}`, 텀: `{self.interval_text}`)\n"
                f"• 총 실행/저장: `{self.run_idx}`회 실행 · 총 `{self.total_saved}`건 저장\n"
                f"• 회차별 기록:\n{history_block}"
            )

            if self.channel_id and self.client:
                try:
                    self.client.chat_postMessage(channel=self.channel_id, text=final_msg)
                    return
                except Exception as e:
                    print(f"[SCHED_UI] final post failed: {e}", file=sys.stderr)
            try:
                self.say(text=final_msg)
            except Exception:
                pass


def _run_single_scheduled_tick(
    request_text: str,
    reporter: _ScheduleTwoMessageReporter,
    run_idx: int,
    next_run_at: Optional[datetime],
    mcp_tools: Any = None,
) -> None:
    tick_start = datetime.now()
    tick_start_str = tick_start.strftime("%H:%M:%S")
    next_str = next_run_at.strftime("%Y-%m-%d %H:%M:%S") if next_run_at else "이번 회차 후 종료"

    reporter.update(
        status=f"⏳ `#{run_idx}` 회차 수집 중 (시작 `{tick_start_str}`)",
        next_run_text=next_str,
        run_idx=run_idx,
    )

    if not _CRAWL_LOCK.acquire(blocking=False):
        skip_summary = f"`#{run_idx}` (`{tick_start_str}`) 다른 수집 진행 중으로 건너뜀"
        reporter.record_tick_history(f"• {skip_summary}")
        reporter.update(
            status=f"⏭️ `#{run_idx}` 건너뜀 — 다음 예정: `{next_str}`",
            prev_summary=skip_summary,
            next_run_text=next_str,
        )
        return

    set_crawling(True)
    try:
        def _on_step_progress(msg: str) -> None:
            clean = (msg or "").strip().splitlines()[0] if msg else ""
            if clean:
                reporter.update(
                    status=f"⏳ `#{run_idx}` 진행: {clean}",
                    next_run_text=next_str,
                )

        configs = build_multi_rss_configs(request_text, DEFAULT_SQLITE_PATH, mcp_tools)
        if configs:
            raw_result = crawl_multiple_rss_sources(
                sources_config=configs,
                storage_mode=get_active_storage_backend(),
                sqlite_path=DEFAULT_SQLITE_PATH,
                on_progress=_on_step_progress,
            )
            saved_total = _extract_saved_count(raw_result)
        else:
            data = execute_rss_request(
                request_text=request_text,
                sqlite_path=DEFAULT_SQLITE_PATH,
                on_progress=_on_step_progress,
            )
            saved_total = _extract_saved_count(data)

        tick_end = datetime.now()
        tick_end_str = tick_end.strftime("%H:%M:%S")
        elapsed_str = format_seconds_hms((tick_end - tick_start).total_seconds())
        new_total = reporter.total_saved + saved_total

        done_summary = (
            f"`#{run_idx}` (`{tick_start_str}~{tick_end_str}`, {elapsed_str}) "
            f"저장 `{saved_total}`건"
        )
        reporter.record_tick_history(f"• {done_summary}")
        reporter.update(
            status=(
                f"💤 `#{run_idx}` 완료 후 대기 (다음 실행: `{next_str}`)"
                if next_run_at
                else f"✅ `#{run_idx}` 마지막 회차 완료"
            ),
            prev_summary=done_summary,
            next_run_text=next_str,
            run_idx=run_idx,
            total_saved=new_total,
        )
    except Exception as e:
        tick_err_str = datetime.now().strftime("%H:%M:%S")
        print(f"[SCHED] tick #{run_idx} error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        err_summary = f"`#{run_idx}` (`{tick_start_str}~{tick_err_str}`) 오류: `{e}`"
        reporter.record_tick_history(f"• ⚠️ {err_summary}")
        reporter.update(
            status=f"⚠️ `#{run_idx}` 오류 후 대기 (다음 실행: `{next_str}`)",
            prev_summary=err_summary,
            next_run_text=next_str,
            run_idx=run_idx,
        )
    finally:
        set_crawling(False)
        _CRAWL_LOCK.release()


def run_once_rss_request(
    request_text: str,
    say: Any,
    mcp_tools: Any = None,
) -> Dict[str, Any]:
    if not _CRAWL_LOCK.acquire(blocking=False):
        say(text="현재 다른 뉴스 수집 작업이 진행 중이에요. 잠시 후 다시 시도해 주세요.")
        return {"busy": True}

    set_crawling(True)
    try:
        def _on_progress(msg: str) -> None:
            if msg and msg.strip():
                say(text=msg.strip())

        data = execute_rss_request(
            request_text=request_text,
            sqlite_path=DEFAULT_SQLITE_PATH,
            on_progress=_on_progress,
        )
    finally:
        set_crawling(False)
        _CRAWL_LOCK.release()

    if data.get("help"):
        say(text=data.get("guide", ""))
        return data

    planned = data.get("planned") or {}
    unsupported = planned.get("unsupported_items") or []
    if unsupported:
        say(text=f"⚠️ 일부 미지원 항목 제외: {', '.join(str(x) for x in unsupported)}")

    if data.get("skipped_crawl"):
        say(text=f"❌ {data.get('message') or '수집할 대상이 없어 건너뛰었어요.'}")
        return data

    sources = planned.get("configs") or []
    lines = [
        f"• {s['source_name']} ({s.get('category', '종합')}): {s.get('limit')}개"
        for s in sources
    ]
    say(
        text=(
            f"✅ 수집 완료 (처리 `{data.get('processed_total', 0)}`건)\n"
            + ("\n".join(lines) if lines else "• 매칭된 소스가 없어요.")
        )
    )
    return data


def start_rss_schedule(
    plan: Dict[str, Any],
    channel_id: Optional[str],
    client: Any,
    say: Any,
    mcp_tools: Any = None,
) -> Dict[str, Any]:
    global _SCHEDULE_STOP_EVENT, _SCHEDULE_THREAD, _SCHEDULE_INFO

    norm_plan = _normalize_worker_plan(plan)
    started_at: datetime = norm_plan["started_at"]
    deadline: datetime = norm_plan["deadline"]
    interval_sec: float = norm_plan["interval_sec"]
    interval_text: str = norm_plan["interval_text"]
    request_text: str = norm_plan["request_text"]

    preview_configs = build_multi_rss_configs(request_text, DEFAULT_SQLITE_PATH, mcp_tools)
    target_summary = summarize_rss_configs(preview_configs)
    norm_plan["target_summary"] = target_summary

    reporter = _ScheduleTwoMessageReporter(
        channel_id=channel_id,
        client=client,
        say=say,
        request_text=request_text,
        target_summary=target_summary,
        started_at=started_at,
        deadline=deadline,
        interval_text=interval_text,
    )
    reporter.start()

    with _SCHEDULE_LOCK:
        if _SCHEDULE_STOP_EVENT is not None:
            _SCHEDULE_STOP_EVENT.set()
        stop_event = threading.Event()
        _SCHEDULE_STOP_EVENT = stop_event
        _SCHEDULE_INFO = {
            "active": True,
            "started_at": norm_plan["started_at_iso"],
            "deadline": norm_plan["deadline_iso"],
            "interval_sec": interval_sec,
            "request_text": request_text,
            "target_summary": target_summary,
        }

        def _worker() -> None:
            global _SCHEDULE_STOP_EVENT, _SCHEDULE_INFO
            run_idx = 0
            next_run_at = datetime.now()

            while not stop_event.is_set():
                if datetime.now() > deadline:
                    break

                run_idx += 1
                candidate_next = next_run_at + timedelta(seconds=interval_sec)
                while candidate_next <= datetime.now():
                    candidate_next += timedelta(seconds=interval_sec)
                upcoming_next = candidate_next if candidate_next <= deadline else None

                _run_single_scheduled_tick(
                    request_text=request_text,
                    reporter=reporter,
                    run_idx=run_idx,
                    next_run_at=upcoming_next,
                    mcp_tools=mcp_tools,
                )

                next_run_at = candidate_next
                if next_run_at > deadline:
                    break

                wait_sec = (next_run_at - datetime.now()).total_seconds()
                if wait_sec > 0 and stop_event.wait(timeout=wait_sec):
                    break

            with _SCHEDULE_LOCK:
                if _SCHEDULE_STOP_EVENT is stop_event:
                    _SCHEDULE_INFO = {"active": False}
                    _SCHEDULE_STOP_EVENT = None

            reporter.finish(stopped_by_user=stop_event.is_set())

        t = threading.Thread(target=_worker, name="rss-periodic-collector", daemon=True)
        _SCHEDULE_THREAD = t
        t.start()

    return norm_plan


def stop_rss_schedule() -> Dict[str, Any]:
    global _SCHEDULE_STOP_EVENT, _SCHEDULE_INFO

    with _SCHEDULE_LOCK:
        was_active = bool(_SCHEDULE_INFO.get("active"))
        prev_info = dict(_SCHEDULE_INFO)
        if _SCHEDULE_STOP_EVENT is not None:
            _SCHEDULE_STOP_EVENT.set()
            _SCHEDULE_STOP_EVENT = None
        _SCHEDULE_INFO = {"active": False}

    return {
        "stopped": was_active,
        "prev_info": prev_info,
        "is_crawling_now": is_crawling(),
    }


def get_schedule_status() -> Dict[str, Any]:
    with _SCHEDULE_LOCK:
        info = dict(_SCHEDULE_INFO)
    info["is_crawling_now"] = is_crawling()
    return info


def handle_stop_command(say: Any) -> None:
    res = stop_rss_schedule()
    if res["stopped"]:
        extra = (
            "\n• (현재 실행 중이던 1회 수집만 마무리된 뒤 즉시 종료 메시지가 기록됩니다.)"
            if res["is_crawling_now"]
            else ""
        )
        say(text=f"🛑 *주기 RSS 수집을 즉시 중단했어요.*{extra}")
    elif res["is_crawling_now"]:
        say(text="🛑 예약된 주기 수집은 없지만, 현재 진행 중인 단발 수집이 끝나면 더 이상 실행되지 않아요.")
    else:
        say(text="ℹ️ 현재 실행 중인 주기 수집 작업이 없어요.")