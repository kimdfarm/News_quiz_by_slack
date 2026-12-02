from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List
import urllib.request
import os
import re

from langchain_core.messages import HumanMessage

from QUIZ.quiz_json_dbms import QuizProjectDBMS
from slack.llm_router import invoke_llm_with_fallback

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
_PROJECT_DIR = str(_ROOT_DIR / "PROJECT")
quiz_dbms = QuizProjectDBMS(base_dir=_PROJECT_DIR)

_RECENT_SUBMISSIONS: Dict[str, float] = {}
_DEDUP_WINDOW_SEC = 5.0

_RECENT_QUIZ_GEN: Dict[str, float] = {}
_QUIZ_GEN_DEDUP_SEC = 25.0
_QUIZ_GEN_LOCK = threading.Lock()


def get_mcp_tools_fallback(mcp_tools: Any) -> Any:
    if mcp_tools is not None:
        return mcp_tools
    import importlib.util

    server_path = _ROOT_DIR / "mcp" / "news_mcp_server.py"
    if not server_path.is_file():
        server_path = _ROOT_DIR / "news_mcp_server.py"
    if not server_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("news_mcp_server", str(server_path))
    if not spec or not spec.loader:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_duplicate_submission(dedup_key: str) -> bool:
    """짧은 시간 내 동일 제출이 중복 수신되는 것을 막습니다."""
    now = time.monotonic()
    expired = [
        k for k, ts in _RECENT_SUBMISSIONS.items() if now - ts > _DEDUP_WINDOW_SEC
    ]
    for k in expired:
        _RECENT_SUBMISSIONS.pop(k, None)

    if dedup_key in _RECENT_SUBMISSIONS:
        return True
    _RECENT_SUBMISSIONS[dedup_key] = now
    return False


def is_duplicate_quiz_generation(dedup_key: str) -> bool:
    """Slack 이벤트 재전송 및 연타로 인한 퀴즈 중복 생성을 스레드 안전하게 차단합니다."""
    with _QUIZ_GEN_LOCK:
        now = time.monotonic()
        expired = [
            k for k, ts in _RECENT_QUIZ_GEN.items() if now - ts > _QUIZ_GEN_DEDUP_SEC
        ]
        for k in expired:
            _RECENT_QUIZ_GEN.pop(k, None)

        if dedup_key in _RECENT_QUIZ_GEN:
            return True
        _RECENT_QUIZ_GEN[dedup_key] = now
        return False


def llm_for_quiz_graph(prompt: str, max_tokens: int) -> str | None:
    prefer_local = (
        os.getenv("QUIZ_LLM_PROVIDER") or ""
    ).strip().lower() == "ollama"
    return invoke_llm_with_fallback(
        messages=[HumanMessage(content=prompt)],
        temperature=0.45,
        max_tokens=max(3200, int(max_tokens or 3200)),
        prefer_local=prefer_local,
    )


def normalize_article_url(art: Dict[str, Any]) -> Dict[str, Any]:
    """기사 객체의 여러 URL 후보 키를 최상위 'url' 필드로 정규화합니다."""
    if not isinstance(art, dict):
        return art
    meta = art.get("metadata") if isinstance(art.get("metadata"), dict) else {}
    url_val = (
        art.get("url")
        or art.get("link")
        or art.get("source_url")
        or art.get("article_url")
        or meta.get("url")
        or meta.get("link")
        or ""
    )
    clean_url = str(url_val).strip()
    if clean_url and art.get("url") != clean_url:
        copied = dict(art)
        copied["url"] = clean_url
        return copied
    return art


def extract_urls_from_record(rec: Dict[str, Any]) -> List[str]:
    """퀴즈 레코드 1건에 포함된 모든 출처 URL을 순서 유지 및 중복 제거하여 반환합니다."""
    urls: List[str] = []
    if not isinstance(rec, dict):
        return urls

    def _add(raw_u: Any) -> None:
        u = str(raw_u or "").strip()
        if u and u not in urls:
            urls.append(u)

    for key in ("source_urls", "used_urls", "urls"):
        val = rec.get(key)
        if isinstance(val, list):
            for item in val:
                _add(item)

    for key in ("url", "link", "source_url", "article_url"):
        _add(rec.get(key))

    excerpts = rec.get("source_excerpts")
    if isinstance(excerpts, list):
        for ex in excerpts:
            if isinstance(ex, dict):
                for k in ("url", "link", "source_url", "article_url"):
                    _add(ex.get(k))

    return urls


def collect_used_urls_from_project(project_dir: str = _PROJECT_DIR) -> set[str]:
    """PROJECT/ 폴더의 기존 퀴즈 JSON(최상위 source_urls + 각 레코드)에서 사용된 URL을 모두 모읍니다."""
    used_urls: set[str] = set()
    base = Path(project_dir)
    if not base.is_dir():
        return used_urls

    for fp in sorted(base.glob("*.json")):
        if (
            fp.name == "_index.json"
            or fp.name.startswith("bundle_")
            or fp.name.endswith(".tmp")
        ):
            continue
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        if isinstance(data, dict):
            top_urls = data.get("source_urls")
            if isinstance(top_urls, list):
                for u in top_urls:
                    u_clean = str(u or "").strip()
                    if u_clean:
                        used_urls.add(u_clean)

        recs = (
            data.get("records")
            if isinstance(data, dict) and isinstance(data.get("records"), list)
            else data.get("quizzes")
            if isinstance(data, dict) and isinstance(data.get("quizzes"), list)
            else data
            if isinstance(data, list)
            else []
        )
        for rec in recs:
            used_urls.update(extract_urls_from_record(rec))

    return used_urls


def attach_top_level_source_urls(
    json_file_path: str,
    new_urls: List[str],
    rec: Dict[str, Any],
) -> None:
    """저장된 PROJECT/<주제>.json 파일 최상위('records'와 같은 레벨)에 source_urls를 기록합니다."""
    if not json_file_path or not os.path.isfile(json_file_path):
        return

    with open(json_file_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        return

    existing_top = payload.get("source_urls")
    merged: List[str] = []
    if isinstance(existing_top, list):
        for u in existing_top:
            u_clean = str(u or "").strip()
            if u_clean and u_clean not in merged:
                merged.append(u_clean)

    for u in list(new_urls or []) + extract_urls_from_record(rec):
        u_clean = str(u or "").strip()
        if u_clean and u_clean not in merged:
            merged.append(u_clean)

    payload["source_urls"] = merged

    tmp_path = f"{json_file_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as out_f:
        json.dump(payload, out_f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, json_file_path)


def fetch_url_bytes(url: str, headers: Dict[str, str], timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def clean_text_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())