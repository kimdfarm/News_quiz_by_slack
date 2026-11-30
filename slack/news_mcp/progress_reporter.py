import os
import re
from typing import Any, Callable, Dict, Optional

import requests


class SlackTwoMessageProgressReporter:
    """
    1) 진행 중 메시지 1개를 chat.postMessage로 생성한 뒤 chat.update로 실시간 수정
    2) 종료 시 완료 메시지 1개를 chat.postMessage로 발송
    -> 여러 언론사를 얼마나 수집하든 총 메시지 수 2개 유지
    """

    def __init__(
        self,
        channel: str,
        bot_token: Optional[str] = None,
        thread_ts: Optional[str] = None,
    ) -> None:
        self.channel = (channel or "").strip()
        self.token = (bot_token or os.getenv("SLACK_BOT_TOKEN") or "").strip()
        self.thread_ts = (thread_ts or "").strip() or None
        self.progress_ts: Optional[str] = None
        self._last_rendered: str = ""

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json; charset=utf-8",
        }

    def _post_message(self, text: str) -> Optional[str]:
        if not self.token or not self.channel:
            return None
        payload: Dict[str, Any] = {
            "channel": self.channel,
            "text": text,
        }
        if self.thread_ts:
            payload["thread_ts"] = self.thread_ts

        resp = requests.post(
            "https://slack.com/api/chat.postMessage",
            headers=self._headers(),
            json=payload,
            timeout=10,
        )
        data = resp.json() if resp.content else {}
        if data.get("ok"):
            return data.get("ts")
        return None

    def _update_message(self, ts: str, text: str) -> None:
        if not self.token or not self.channel or not ts:
            return
        if text == self._last_rendered:
            return
        payload: Dict[str, Any] = {
            "channel": self.channel,
            "ts": ts,
            "text": text,
        }
        requests.post(
            "https://slack.com/api/chat.update",
            headers=self._headers(),
            json=payload,
            timeout=10,
        )
        self._last_rendered = text

    def start(self, total_sources: int, storage_mode: str) -> None:
        text = (
            f"RSS 뉴스 수집을 시작합니다. "
            f"(저장소: `{storage_mode}`, 진행: `0/{total_sources}개`)"
        )
        self.progress_ts = self._post_message(text)
        self._last_rendered = text

    def on_progress_event(self, event: str) -> None:
        """
        기대 포맷:
        "step=1|total=5|source=연합/경제|category=경제|saved_so_far=3"
        """
        if not self.progress_ts:
            self.progress_ts = self._post_message(f"RSS 수집 진행 중... (`{event}`)")
            self._last_rendered = event
            return

        parts: Dict[str, str] = {}
        for chunk in (event or "").split("|"):
            if "=" in chunk:
                k, v = chunk.split("=", 1)
                parts[k.strip()] = v.strip()

        if "source" in parts:
            step = parts.get("step", "?")
            total = parts.get("total", "?")
            source = parts.get("source", "")
            category = parts.get("category", "")
            saved_so_far = parts.get("saved_so_far", "0")
            cat_label = f" `[{category}]`" if category else ""
            text = (
                f"RSS 수집 중... (`{step}/{total}개`) — "
                f"현재 언론사: `{source}`{cat_label} (누적 저장: `{saved_so_far}건`)"
            )
        else:
            text = f"RSS 수집 중... — `{event}`"

        self._update_message(self.progress_ts, text)

    def finish(self, result: Dict[str, Any]) -> None:
        total_saved = int(result.get("processed_total") or 0)
        skipped_total = int(result.get("skipped_total") or 0)
        sources = result.get("sources") or []
        storage_mode = (
            (result.get("planned") or {}).get("storage_mode")
            or result.get("storage_mode")
            or ""
        )

        source_summary = ", ".join(
            f"{s.get('source_name')}({s.get('saved_count', 0)}건)"
            for s in sources
        )
        detail_line = f"\n• 언론사별: {source_summary}" if source_summary else ""
        mode_line = f" (`{storage_mode}`)" if storage_mode else ""

        done_text = (
            f"RSS 뉴스 수집이 완료되었습니다{mode_line}. "
            f"총 *{total_saved}건* 수집했습니다 (중복/스킵 {skipped_total}건).{detail_line}"
        )
        self._post_message(done_text)


def make_slack_progress_callback(
    reporter: SlackTwoMessageProgressReporter,
    state_holder: Dict[str, int],
) -> Callable[[str], None]:
    """
    crawl_multiple_rss_sources의 on_progress 콜백 문자열
    (예: '연합/경제/경제 수집 중 (1/5)')을 파싱해 단일 진행 메시지를 갱신합니다.
    """

    def _cb(msg: str) -> None:
        m = re.search(
            r"^(.*?)\s+수집 중\s*\((\d+)/(\d+)\)$", (msg or "").strip()
        )
        if m:
            label = m.group(1).strip()
            step = int(m.group(2))
            total = int(m.group(3))
            parts = label.split("/")
            if len(parts) >= 2:
                category = parts[-1]
                source = "/".join(parts[:-1])
            else:
                source = label
                category = ""
            state_holder["step"] = step
            state_holder["total"] = total
            reporter.on_progress_event(
                f"step={step}|total={total}|source={source}|category={category}|saved_so_far={state_holder.get('saved_so_far', 0)}"
            )
        else:
            reporter.on_progress_event(msg)

    return _cb