import sys
import threading
from typing import Any, Dict, Optional

from NEWS.crawler.schedule import (
    ensure_schedule_plan,
    get_core_rss_schedule_status,
    is_crawling,
    plan_rss_schedule,
    start_core_rss_schedule,
    stop_core_rss_schedule,
)


class _WorkerProgressReporter:
    def __init__(
        self,
        *,
        channel_id: Optional[str],
        client: Any,
        say: Any,
        started_info: Dict[str, Any],
    ) -> None:
        self.channel_id = channel_id
        self.client = client
        self.say = say
        self.started_info = started_info
        self.progress_ts: Optional[str] = None
        self.current_step: str = "시작 대기"
        self.current_status: str = "대기 중..."
        self.run_idx: int = 0
        self.current_tick_saved: int = 0
        self.total_saved: int = 0
        self.prev_summary: str = "없음"
        self._lock = threading.Lock()

    def _render(self) -> str:
        return (
            f"🔄 *[주기 RSS 수집 진행 중]* (텀: `{self.started_info.get('interval_text', '')}`)\n"
            f"• 요청: `{self.started_info.get('request_text', '')}`\n"
            f"• 대상: `{self.started_info.get('target_summary', '자동 매칭')}`\n"
            f"• 구간: `{self.started_info.get('started_at', '')}` ~ `{self.started_info.get('deadline', '')}`\n"
            f"• 위치: `{self.current_step}`\n"
            f"• 상태: {self.current_status}\n"
            f"• 회차: `{self.run_idx}`회 | 이번 저장 `{self.current_tick_saved}건` | 누적 `{self.total_saved}건`\n"
            f"• 이전 회차: {self.prev_summary}"
        )

    def _push(self, force_new: bool = False) -> None:
        text = self._render()
        if self.channel_id and self.client:
            try:
                if not self.progress_ts or force_new:
                    resp = self.client.chat_postMessage(channel=self.channel_id, text=text)
                    self.progress_ts = resp.get("ts")
                else:
                    self.client.chat_update(
                        channel=self.channel_id,
                        ts=self.progress_ts,
                        text=text,
                    )
                return
            except Exception as e:
                print(f"[WORKER_UI] slack send/update failed: {e}", file=sys.stderr)
        if callable(self.say):
            try:
                self.say(text=text)
            except Exception:
                pass

    def start(self) -> None:
        with self._lock:
            self.current_status = "⏳ 스케줄 시작됨"
            self._push(force_new=True)

    def on_tick_event(self, ev: Dict[str, Any]) -> None:
        with self._lock:
            kind = ev.get("event")
            self.run_idx = int(ev.get("run_idx") or self.run_idx)
            if kind == "item_progress":
                self.current_step = (
                    f"{ev.get('source_name', '')}/{ev.get('category', '')} "
                    f"({ev.get('src_idx', '?')}/{ev.get('total_sources', '?')}) "
                    f"[{ev.get('item_idx', '?')}/{ev.get('item_total', '?')}]"
                )
                self.current_tick_saved = int(ev.get("tick_saved") or self.current_tick_saved)
                self.total_saved += int(ev.get("delta_saved") or 0)
                self.current_status = f"⏳ `#{self.run_idx}` 수집 중"
                self._push()
            elif kind == "tick_done":
                self.prev_summary = str(ev.get("summary") or "")
                self.current_tick_saved = 0
                self.current_status = f"💤 `#{self.run_idx}` 완료 후 대기"
                self._push()
            elif kind == "skipped":
                self.prev_summary = str(ev.get("summary") or "")
                self.current_status = f"⏭️ `#{self.run_idx}` 건너뜀"
                self._push()
            elif kind == "tick_error":
                self.current_status = f"⚠️ `#{self.run_idx}` 오류: `{ev.get('error', '')}`"
                self._push()

    def on_finished(self, snap: Dict[str, Any]) -> None:
        with self._lock:
            stopped = bool(snap.get("stopped_by_user"))
            title = "🛑 *[주기 RSS 수집 중단 완료]*" if stopped else "✅ *[주기 RSS 수집 최종 완료]*"
            history = snap.get("history") or []
            hist_text = "\n".join(f"• {h}" for h in history[-10:]) if history else "• 이력 없음"
            msg = (
                f"{title}\n"
                f"• 요청: `{snap.get('request_text', self.started_info.get('request_text', ''))}`\n"
                f"• 실행/누적: `{snap.get('run_idx', self.run_idx)}`회 / `{snap.get('total_saved', self.total_saved)}`건\n"
                f"• 회차 기록:\n{hist_text}"
            )
            if self.channel_id and self.client:
                try:
                    self.client.chat_postMessage(channel=self.channel_id, text=msg)
                    return
                except Exception:
                    pass
            if callable(self.say):
                try:
                    self.say(text=msg)
                except Exception:
                    pass


def start_rss_schedule(
    plan: Optional[Dict[str, Any]] = None,
    channel_id: Optional[str] = None,
    client: Any = None,
    say: Any = None,
    user_request: Optional[str] = None,
    chosen: Optional[Dict[str, Any]] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: Optional[str] = None,
) -> Dict[str, Any]:
    """`schedule.py`로 즉석 plan을 생성하고 코어 스케줄을 시작합니다."""
    resolved = ensure_schedule_plan(plan=plan, user_request=user_request, chosen=chosen)
    reporter_holder: Dict[str, Optional[_WorkerProgressReporter]] = {"reporter": None}

    def _on_tick(ev: Dict[str, Any]) -> None:
        if reporter_holder["reporter"] is not None:
            reporter_holder["reporter"].on_tick_event(ev)

    def _on_done(snap: Dict[str, Any]) -> None:
        if reporter_holder["reporter"] is not None:
            reporter_holder["reporter"].on_finished(snap)

    started = start_core_rss_schedule(
        plan=resolved,
        storage_mode=storage_mode,
        sqlite_path=sqlite_path,
        on_tick_event=_on_tick,
        on_finished=_on_done,
    )

    if started.get("status") == "already_active":
        if callable(say):
            say(text="⚠️ 이미 실행 중인 주기 RSS 수집 스케줄이 있어요.")
        return started

    rep = _WorkerProgressReporter(
        channel_id=channel_id,
        client=client,
        say=say,
        started_info=started,
    )
    reporter_holder["reporter"] = rep
    rep.start()
    return started


def stop_rss_schedule() -> Dict[str, Any]:
    return stop_core_rss_schedule()


def get_schedule_status() -> Dict[str, Any]:
    return get_core_rss_schedule_status()


def handle_stop_command(say: Any) -> None:
    res = stop_rss_schedule()
    if res.get("stopped"):
        extra = (
            "\n• (현재 실행 중이던 1회 수집만 마무리된 뒤 즉시 종료 메시지가 기록됩니다.)"
            if res.get("is_crawling_now")
            else ""
        )
        say(text=f"🛑 *주기 RSS 수집을 즉시 중단했어요.*{extra}")
    elif is_crawling():
        say(text="🛑 예약된 주기 수집은 없지만, 현재 진행 중인 단발 수집이 끝나면 더 이상 실행되지 않아요.")
    else:
        say(text="ℹ️ 현재 실행 중인 주기 수집 작업이 없어요.")