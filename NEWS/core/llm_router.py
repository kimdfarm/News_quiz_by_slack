import asyncio
import json
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
import requests

_LAST_USED_MODEL: Optional[str] = None
_GROQ_COOLDOWN_UNTIL: float = 0.0


def get_last_used_model() -> Optional[str]:
    return _LAST_USED_MODEL


def extract_json(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = re.sub(
        r"```(?:json)?\s*|\s*```", "", raw_text, flags=re.IGNORECASE
    ).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
        return None


def is_ollama_enabled() -> bool:
    raw = (os.getenv("USE_OLLAMA") or "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _detect_gpu_vram_gb() -> Tuple[bool, float]:
    env_vram = (os.getenv("GPU_VRAM_GB") or "").strip()
    if env_vram:
        try:
            vram = float(env_vram)
            return (vram > 0), max(0.0, vram)
        except Exception:
            pass

    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8", errors="ignore")
        vals = [
            float(line.strip()) / 1024.0
            for line in out.strip().splitlines()
            if line.strip()
        ]
        if vals:
            return True, max(vals)
    except Exception:
        pass

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(getattr(props, "total_memory", 0)) / (1024**3)
            return True, vram_gb
    except Exception:
        pass

    return False, 0.0


def _estimate_model_param_b(model_name: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?:\b|[:_-])", model_name or "")
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _resolve_prefer_local(
    ollama_model: str,
    explicit_prefer_local: Optional[bool] = None,
) -> bool:
    if explicit_prefer_local is not None:
        return bool(explicit_prefer_local)

    raw_pref = (os.getenv("PREFER_LOCAL_LLM") or "").strip().lower()
    if raw_pref in ("1", "true", "yes", "on"):
        return True
    if raw_pref in ("0", "false", "no", "off"):
        return False

    has_gpu, vram_gb = _detect_gpu_vram_gb()
    if not has_gpu or vram_gb <= 0:
        return False

    param_b = _estimate_model_param_b(ollama_model)
    if param_b is not None:
        needed_gb = param_b * 1.3 + 1.5
        return vram_gb >= needed_gb

    return vram_gb >= 8.0


def _default_prefer_local() -> bool:
    ollama_model = (os.getenv("OLLAMA_MODEL") or "gemma3:4b").strip()
    return _resolve_prefer_local(ollama_model, explicit_prefer_local=None)


def _is_excluded_model(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    return (
        not low
        or low.startswith("qwen")
        or "/qwen" in low
        or low.startswith("deepseek")
        or "/deepseek" in low
    )


def get_groq_models() -> List[str]:
    raw_list = (os.getenv("GROQ_MODELS") or "").strip()
    if raw_list:
        models = [
            m.strip()
            for m in raw_list.split(",")
            if m.strip() and not _is_excluded_model(m)
        ]
        if models:
            return list(dict.fromkeys(models))

    candidates = [
        (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip(),
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
    ]
    return list(dict.fromkeys(m for m in candidates if m and not _is_excluded_model(m)))


def _groq_cooldown_seconds() -> float:
    raw = (os.getenv("GROQ_COOLDOWN_SEC") or "60").strip()
    try:
        return max(5.0, min(float(raw), 600.0))
    except Exception:
        return 60.0


def _groq_step_delay_seconds() -> float:
    raw = (os.getenv("GROQ_STEP_DELAY_SEC") or "1.0").strip()
    try:
        return max(0.0, min(float(raw), 15.0))
    except Exception:
        return 1.0


def _is_groq_in_cooldown(now: Optional[float] = None) -> bool:
    current = time.monotonic() if now is None else now
    return current < _GROQ_COOLDOWN_UNTIL


def _trip_groq_cooldown(reason: str = "") -> None:
    global _GROQ_COOLDOWN_UNTIL
    cd_sec = _groq_cooldown_seconds()
    _GROQ_COOLDOWN_UNTIL = time.monotonic() + cd_sec
    print(
        f"[i] Groq 한도/429 감지 -> {cd_sec:.0f}초간 Groq 일시 중단 후 로컬 우선 전환"
        f"{f' ({reason})' if reason else ''}",
        file=sys.stderr,
    )


def _is_rate_limit_error(err: Exception) -> bool:
    msg = f"{type(err).__name__} {err}".lower()
    keywords = (
        "429",
        "rate_limit",
        "rate limit",
        "ratelimit",
        "tokens per minute",
        "tokens per min",
        "tpm",
        "token limit",
        "quota",
        "insufficient_quota",
        "exceeded",
        "resource_exhausted",
        "too many requests",
    )
    return any(k in msg for k in keywords)


def _is_ollama_model_available(
    model_name: str, base_url: str, timeout: float = 1.5
) -> bool:
    target = (model_name or "").strip().lower()
    if not target:
        return False
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return False
        payload = resp.json() if resp.content else {}
        for item in payload.get("models") or []:
            name = (
                str((item or {}).get("name") or (item or {}).get("model") or "")
                .strip()
                .lower()
            )
            if name == target or name.startswith(f"{target}:"):
                return True
        return False
    except Exception:
        return False


def invoke_llm_with_meta(
    messages: List[BaseMessage],
    temperature: float = 0.0,
    max_tokens: int = 600,
    prefer_local: Optional[bool] = None,
) -> Tuple[Optional[str], Optional[str]]:
    global _LAST_USED_MODEL

    ollama_enabled = is_ollama_enabled()
    ollama_model = (os.getenv("OLLAMA_MODEL") or "gemma3:4b").strip()
    ollama_base_url = (
        os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
    ).strip()

    use_local_first = _resolve_prefer_local(
        ollama_model=ollama_model,
        explicit_prefer_local=prefer_local,
    )
    groq_api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    groq_models = get_groq_models()
    step_delay = _groq_step_delay_seconds()
    safe_max_tokens = min(
        max_tokens if max_tokens and max_tokens > 0 else 600, 800
    )

    def _run_groq() -> Tuple[Optional[str], Optional[str]]:
            if not groq_api_key:
                return None, None
            if _is_groq_in_cooldown():
                remain = max(0.0, _GROQ_COOLDOWN_UNTIL - time.monotonic())
                print(
                    f"[i] Groq 쿨다운 중({remain:.0f}초 남음) -> Groq 호출 생략",
                    file=sys.stderr,
                )
                return None, None

            for idx, model_name in enumerate(groq_models):
                if _is_excluded_model(model_name):
                    continue
                if idx > 0 and step_delay > 0:
                    time.sleep(step_delay)
                try:
                    llm = ChatGroq(
                        model=model_name,
                        api_key=groq_api_key,
                        temperature=temperature,
                        max_tokens=safe_max_tokens,
                        max_retries=0,
                    )
                    resp = llm.invoke(messages)
                    content = (
                        resp.content
                        if isinstance(resp.content, str)
                        else str(resp.content)
                    ).strip()
                    if content:
                        label = f"groq:{model_name}"
                        _LAST_USED_MODEL = label
                        return content, label
                except Exception as e:
                    print(
                        f"[!] Groq({model_name}) 호출 실패: {e}",
                        file=sys.stderr,
                    )
                    if _is_rate_limit_error(e):
                        _trip_groq_cooldown(f"429/rate_limit on {model_name}")
                        return None, None

            return None, None
    def _run_ollama() -> Tuple[Optional[str], Optional[str]]:
        if not ollama_enabled:
            return None, None
        if not _is_ollama_model_available(ollama_model, ollama_base_url):
            print(
                f"[i] 로컬 Ollama에 '{ollama_model}' 모델이 없어 가동하지 않습니다.",
                file=sys.stderr,
            )
            return None, None
        try:
            llm = ChatOllama(
                model=ollama_model,
                base_url=ollama_base_url,
                temperature=temperature,
            )
            resp = llm.invoke(messages)
            content = (
                resp.content
                if isinstance(resp.content, str)
                else str(resp.content)
            ).strip()
            if content:
                label = f"ollama:{ollama_model}"
                _LAST_USED_MODEL = label
                return content, label
            return None, None
        except Exception as e:
            print(
                f"[!] Ollama({ollama_model}) 호출 실패: {e}",
                file=sys.stderr,
            )
            return None, None

    if use_local_first:
        text, label = _run_ollama()
        if text is not None:
            return text, label
        return _run_groq()

    text, label = _run_groq()
    if text is not None:
        return text, label
    if _is_groq_in_cooldown():
        print(
            "[i] Groq 429/토큰 제한 감지 -> 다음 Groq 모델 대신 로컬(Ollama)로 즉시 처리합니다.",
            file=sys.stderr,
        )
    return _run_ollama()





def invoke_llm_with_fallback(
    messages: List[BaseMessage],
    temperature: float = 0.0,
    max_tokens: int = 2000,
    prefer_local: Optional[bool] = None,
) -> Optional[str]:
    text, _ = invoke_llm_with_meta(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        prefer_local=prefer_local,
    )
    return text


def _coerce_to_messages(input_data: Any) -> List[BaseMessage]:
    if isinstance(input_data, PromptValue):
        return list(input_data.to_messages())
    if isinstance(input_data, list):
        msgs: List[BaseMessage] = []
        for item in input_data:
            if isinstance(item, BaseMessage):
                msgs.append(item)
            elif isinstance(item, dict) and "content" in item:
                role = (item.get("role") or "user").lower()
                content = str(item["content"])
                if role in ("system", "developer"):
                    msgs.append(SystemMessage(content=content))
                elif role in ("assistant", "ai"):
                    msgs.append(AIMessage(content=content))
                else:
                    msgs.append(HumanMessage(content=content))
            else:
                msgs.append(HumanMessage(content=str(item)))
        return msgs
    if isinstance(input_data, str):
        return [HumanMessage(content=input_data)]
    return [HumanMessage(content=str(input_data))]


class RouterChatRunnable(Runnable[Any, AIMessage]):
    def __init__(
        self,
        temperature: float = 0.0,
        max_tokens: int = 600,
        prefer_local: Optional[bool] = None,
    ):
        super().__init__()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prefer_local = prefer_local

    def invoke(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        cfg = config or {}
        configurable = cfg.get("configurable") or {}

        temp = float(
            kwargs.get(
                "temperature", configurable.get("temperature", self.temperature)
            )
        )
        max_tok = int(
            kwargs.get(
                "max_tokens", configurable.get("max_tokens", self.max_tokens)
            )
        )
        raw_pref = kwargs.get(
            "prefer_local",
            configurable.get("prefer_local", self.prefer_local),
        )
        pref_local = (
            _default_prefer_local() if raw_pref is None else bool(raw_pref)
        )

        messages = _coerce_to_messages(input)
        text, model_label = invoke_llm_with_meta(
            messages=messages,
            temperature=temp,
            max_tokens=max_tok,
            prefer_local=pref_local,
        )
        if text is None:
            raise RuntimeError(
                "RouterChatRunnable: 모든 LLM 백엔드 호출에 실패했습니다."
            )
        return AIMessage(
            content=text,
            response_metadata={"model_used": model_label or "news_llm_router"},
        )

    async def ainvoke(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        return await asyncio.to_thread(self.invoke, input, config, **kwargs)


def get_router_llm(
    temperature: float = 0.0,
    max_tokens: int = 600,
    prefer_local: Optional[bool] = None,
) -> Runnable[Any, AIMessage]:
    return RouterChatRunnable(
        temperature=temperature,
        max_tokens=max_tokens,
        prefer_local=prefer_local,
    ).with_config({"run_name": "news_llm_router"})