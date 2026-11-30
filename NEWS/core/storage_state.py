from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

try:
    from slack.llm_router import extract_json, invoke_llm_with_fallback
except ImportError:
    from llm_router import extract_json, invoke_llm_with_fallback

load_dotenv()

# NEWS/core/storage_state.py 기준:
# parents[0] = NEWS/core, parents[1] = NEWS, parents[2] = 프로젝트 루트
_THIS_FILE = Path(__file__).resolve()
if _THIS_FILE.parent.name == "core" and _THIS_FILE.parent.parent.name == "NEWS":
    PROJECT_ROOT = _THIS_FILE.parent.parent.parent
else:
    PROJECT_ROOT = _THIS_FILE.parent.parent

STATE_FILE_PATH = PROJECT_ROOT / "storage_mode_state.json"
VALID_MODES: Tuple[str, str] = ("postgres", "sqlite")

_SQLITE_ALIASES = {
    "sqlite",
    "file",
    "local_file",
    "sq",
    "로컬",
    "로컬파일",
    "파일",
}
_POSTGRES_ALIASES = {
    "postgres",
    "postgresql",
    "db",
    "pg",
    "neon",
    "neondb",
    "네온",
    "네온db",
    "디비",
    "데이터베이스",
}


def normalize_storage_mode(raw: Optional[str]) -> Optional[str]:
    """문자열을 'postgres' 또는 'sqlite'로 정규화합니다. 알 수 없는 값이면 None을 반환합니다."""
    if raw is None:
        return None
    val = str(raw).strip().strip('"').strip("'").lower()
    if not val:
        return None
    if val in _SQLITE_ALIASES:
        return "sqlite"
    if val in _POSTGRES_ALIASES:
        return "postgres"
    return None


def normalize_storage_backend(backend: Optional[str]) -> str:
    """엄격한 백엔드 정규화: 유효하지 않으면 ValueError를 발생시킵니다."""
    normalized = normalize_storage_mode(backend)
    if normalized in VALID_MODES:
        return normalized
    raise ValueError(
        f"지원하지 않는 STORAGE_BACKEND 값입니다: {backend} (사용 가능: postgres, sqlite)"
    )


def read_persisted_storage_mode(default: str = "postgres") -> str:
    """storage_mode_state.json -> 환경변수 STORAGE_BACKEND -> 기본값 순으로 모드를 읽습니다."""
    if STATE_FILE_PATH.exists():
        try:
            payload = json.loads(STATE_FILE_PATH.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("storage_mode"):
                mode = normalize_storage_mode(str(payload["storage_mode"]))
                if mode in VALID_MODES:
                    return mode
        except Exception:
            pass

    env_mode = normalize_storage_mode(os.getenv("STORAGE_BACKEND"))
    if env_mode in VALID_MODES:
        return env_mode

    fallback = normalize_storage_mode(default)
    return fallback if fallback in VALID_MODES else "postgres"


def write_persisted_storage_mode(mode: str) -> str:
    """저장소 모드를 storage_mode_state.json에 기록하고 환경변수도 동기화합니다."""
    normalized = normalize_storage_backend(mode)
    STATE_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "storage_mode": normalized,
        "updated_at": datetime.now().isoformat(),
    }
    STATE_FILE_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.environ["STORAGE_BACKEND"] = normalized
    return normalized


# 기존 모듈과의 호환 별칭
get_persisted_storage_mode = read_persisted_storage_mode
set_persisted_storage_mode = write_persisted_storage_mode
get_active_storage_backend = read_persisted_storage_mode
set_active_storage_backend = write_persisted_storage_mode


def resolve_target_backend(target_backend: Optional[str]) -> str:
    """명시적 대상 백엔드 지정이 있으면 정규화해 반환하고, 없으면 저장된 활성 모드를 따릅니다."""
    persisted = read_persisted_storage_mode()
    if target_backend is None:
        return persisted
    raw = str(target_backend).strip()
    if not raw or "|" in raw or raw.lower() in ("null", "none", "auto", "default"):
        return persisted
    normalized = normalize_storage_mode(raw)
    return normalized if normalized in VALID_MODES else persisted


def _infer_storage_intent_with_llm(request_text: str) -> Optional[Dict[str, Any]]:
    """자연어 요청에서 저장소 전환 여부와 '모드 변경 전용 요청 여부'를 판별합니다."""
    text = (request_text or "").strip()
    if not text:
        return None

    system_prompt = (
        "당신은 사용자의 자연어 요청에서 '저장소 백엔드 변경 의도'를 판별하는 분류기입니다.\n"
        "유효한 JSON만 출력하세요.\n"
        "출력 스키마:\n"
        '{"target_mode": "sqlite" | "postgres" | null, "mode_only": true | false}\n\n'
        "판별 기준:\n"
        "1. 사용자가 저장 위치/방식/DB를 바꾸려 하면 target_mode를 정하세요.\n"
        '   - sqlite, 로컬 파일, 파일 저장 등 -> "sqlite"\n'
        '   - postgres, postgresql, neon, 네온 DB, db, 디비, 데이터베이스 등 -> "postgres"\n'
        "   - 저장소 변경 의도가 전혀 없으면 -> null\n"
        "2. mode_only:\n"
        "   - 저장소 변경만 요청하고 뉴스 수집/크롤링/퀴즈 조회 등 다른 작업 요청이 없으면 true\n"
        "   - 저장소 변경과 뉴스 수집·조회 요청이 함께 있거나 저장소 변경 요청이 아니면 false"
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"사용자 요청: {text}"),
    ]

    prefer_local = (os.getenv("PREFER_LOCAL_LLM") or "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    raw = invoke_llm_with_fallback(
        messages=messages,
        temperature=0.0,
        max_tokens=200,
        prefer_local=prefer_local,
    )
    parsed = extract_json(raw or "")
    if isinstance(parsed, dict):
        return parsed

    if raw:
        cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw, flags=re.IGNORECASE).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                fallback_obj = json.loads(match.group(0))
                if isinstance(fallback_obj, dict):
                    return fallback_obj
            except Exception:
                return None
    return None


def analyze_storage_request(request_text: str) -> Tuple[Optional[str], bool]:
    """(target_mode, mode_only)를 반환합니다. 모드 변경 요청이 아니면 (None, False)를 반환합니다."""
    inferred = _infer_storage_intent_with_llm(request_text)
    if not inferred:
        return None, False

    raw_target = inferred.get("target_mode")
    if raw_target is None or str(raw_target).strip().lower() in ("null", "none", ""):
        return None, False

    normalized = normalize_storage_mode(str(raw_target))
    if normalized not in VALID_MODES:
        return None, False

    return normalized, bool(inferred.get("mode_only"))


def parse_storage_mode_command(request_text: str) -> Optional[str]:
    """요청 문장에 저장소 전환이 포함되면 'sqlite' 또는 'postgres'를 반환합니다."""
    mode, _ = analyze_storage_request(request_text)
    return mode


def is_mode_only_request(request_text: str) -> bool:
    """다른 작업 없이 저장 모드 변경만 요청한 경우인지 판별합니다."""
    mode, mode_only = analyze_storage_request(request_text)
    return mode in VALID_MODES and mode_only


def resolve_storage_mode_for_request(
    request_text: str = "",
    explicit_storage_mode: Optional[str] = None,
    persist_command: bool = True,
) -> str:
    """요청별 적용할 storage_mode를 결정하고, 필요 시 영속화한 뒤 반환합니다."""
    explicit = normalize_storage_mode(explicit_storage_mode)
    if explicit in VALID_MODES:
        return explicit

    commanded = parse_storage_mode_command(request_text)
    if commanded in VALID_MODES:
        if persist_command:
            return write_persisted_storage_mode(commanded)
        return commanded

    return read_persisted_storage_mode()