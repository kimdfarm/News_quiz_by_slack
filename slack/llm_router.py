import asyncio
from datetime import datetime
import json
import math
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

from NEWS.router.tool_rag_router import MCP_TOOL_REGISTRY
from QUIZ.router.quiz_tool_router import QUIZ_TOOL_REGISTRY, route_quiz_tool
from slack.news_mcp.slack_news_mcp_tools import SLACK_NEWS_MCP_REGISTRY

ALL_TOOLS_REGISTRY: List[Dict[str, Any]] = [
    *MCP_TOOL_REGISTRY,
    *SLACK_NEWS_MCP_REGISTRY,
    *QUIZ_TOOL_REGISTRY,
]
QUIZ_TOOL_NAMES = {
    str(item.get("tool") or "").strip()
    for item in QUIZ_TOOL_REGISTRY
    if str(item.get("tool") or "").strip()
}
VALID_TOOLS = {item["tool"] for item in ALL_TOOLS_REGISTRY} | {"none"}

_LAST_USED_MODEL: Optional[str] = None
_GROQ_COOLDOWN_UNTIL: float = 0.0

_TOOL_EMBED_LOCK = threading.Lock()
_TOOL_EMBED_CACHE: Dict[str, Any] = {
    "backend": None,
    "vectors": [],  # List[Tuple[Dict[str, Any], List[float]]]
}

_QUIZ_INTENT_RE = re.compile(
    r"(퀴즈|문제|출제|객관식|주관식|서술형|단답형|채점|수능|모의고사|정답|오답|해설|퀴즈\s*db|quiz)",
    re.IGNORECASE,
)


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


def unwrap_tool_args(chosen: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(chosen or {})
    nested = merged.get("inputs")
    if isinstance(nested, dict):
        for k, v in nested.items():
            if k not in merged or merged[k] is None:
                merged[k] = v
    return merged


def clean_str_arg(val: Any) -> Optional[str]:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s or s.lower() in ("null", "none") or "|" in s:
        return None
    return s


def to_nonneg_float(val: Any, default: float = 0.0) -> float:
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
    parts = []
    if h:
        parts.append(f"{h}시간")
    if m:
        parts.append(f"{m}분")
    if s or not parts:
        parts.append(f"{s}초")
    return " ".join(parts)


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
        vals = []
        for line in out.strip().splitlines():
            line = line.strip()
            if line:
                vals.append(float(line) / 1024.0)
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


def _is_excluded_groq_model(model_name: str) -> bool:
    return _is_excluded_model(model_name)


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
    return list(
        dict.fromkeys(
            m for m in candidates if m and not _is_excluded_model(m)
        )
    )


def _groq_cooldown_seconds() -> float:
    raw = (os.getenv("GROQ_COOLDOWN_SEC") or "60").strip()
    try:
        val = float(raw)
        return max(5.0, min(val, 600.0))
    except Exception:
        return 60.0


def _groq_step_delay_seconds() -> float:
    raw = (os.getenv("GROQ_STEP_DELAY_SEC") or "1.0").strip()
    try:
        val = float(raw)
        return max(0.0, min(val, 15.0))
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
    msg = str(err).lower()
    return (
        "429" in msg
        or "rate_limit" in msg
        or "rate limit" in msg
        or "tokens per minute" in msg
        or "too many requests" in msg
    )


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


# ---------------------------------------------------------------------------
# CPU 임베딩 기반 Top-K 도구 검색기
# ---------------------------------------------------------------------------

def _build_tool_embed_text(tool_spec: Dict[str, Any]) -> str:
    name = str(tool_spec.get("tool") or "").strip()
    desc = str(tool_spec.get("description") or "").strip()
    examples = [
        str(e).strip() for e in (tool_spec.get("examples") or []) if str(e).strip()
    ]
    tags = [
        str(t).strip()
        for t in (tool_spec.get("intent_tags") or []) + (tool_spec.get("tags") or [])
        if str(t).strip()
    ]
    schema = tool_spec.get("schema") or {}
    schema_parts = (
        [f"{k}: {v}" for k, v in schema.items()] if isinstance(schema, dict) else []
    )

    lines = [
        f"도구명: {name}",
        f"설명: {desc}",
    ]
    if tags:
        lines.append(f"키워드/의도: {', '.join(dict.fromkeys(tags))}")
    if examples:
        lines.append("사용 예시:\n- " + "\n- ".join(examples))
    if schema_parts:
        lines.append("입력 인자: " + ", ".join(schema_parts))
    return "\n".join(lines)


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return vec
    return [x / norm for x in vec]


def _cosine_sim(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


_ST_MODEL_INSTANCE: Any = None
_ST_MODEL_TRIED: bool = False
_ST_MODEL_NAME: str = ""


def _embed_via_cpu_sentence_transformers(
    texts: List[str],
) -> Optional[Tuple[str, List[List[float]]]]:
    global _ST_MODEL_INSTANCE, _ST_MODEL_TRIED, _ST_MODEL_NAME
    if _ST_MODEL_INSTANCE is None and not _ST_MODEL_TRIED:
        _ST_MODEL_TRIED = True
        model_id = (
            os.getenv("TOOL_EMBED_MODEL")
            or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ).strip()
        if _is_excluded_model(model_id):
            return None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            _ST_MODEL_INSTANCE = SentenceTransformer(model_id, device="cpu")
            _ST_MODEL_NAME = model_id
        except Exception as e:
            print(
                f"[i] CPU SentenceTransformer({model_id}) 로드 실패 -> 폴백 전환: {e}",
                file=sys.stderr,
            )
            _ST_MODEL_INSTANCE = None

    if _ST_MODEL_INSTANCE is None:
        return None
    try:
        vecs = _ST_MODEL_INSTANCE.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return (
            f"cpu-st:{_ST_MODEL_NAME}",
            [[float(v) for v in row] for row in vecs],
        )
    except Exception as e:
        print(
            f"[!] CPU SentenceTransformer 인코딩 실패 -> 폴백 전환: {e}",
            file=sys.stderr,
        )
        return None


def _resolve_ollama_embed_model(base_url: str) -> Optional[str]:
    if not is_ollama_enabled():
        return None
    env_model = (os.getenv("OLLAMA_EMBED_MODEL") or "").strip()
    candidates = [
        env_model,
        "nomic-embed-text",
        "mxbai-embed-large",
        "snowflake-arctic-embed",
    ]
    for m in candidates:
        if m and not _is_excluded_model(m) and _is_ollama_model_available(m, base_url):
            return m
    return None


def _embed_via_ollama(
    texts: List[str], model_name: str, base_url: str
) -> Optional[List[List[float]]]:
    url_embed = f"{base_url.rstrip('/')}/api/embed"
    try:
        resp = requests.post(
            url_embed,
            json={"model": model_name, "input": texts},
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json() if resp.content else {}
            embs = data.get("embeddings")
            if isinstance(embs, list) and len(embs) == len(texts):
                return [_l2_normalize([float(v) for v in vec]) for vec in embs]
    except Exception:
        pass

    url_legacy = f"{base_url.rstrip('/')}/api/embeddings"
    out: List[List[float]] = []
    try:
        for t in texts:
            resp = requests.post(
                url_legacy,
                json={"model": model_name, "prompt": t},
                timeout=10,
            )
            if resp.status_code != 200:
                return None
            vec = (resp.json() or {}).get("embedding")
            if not isinstance(vec, list) or not vec:
                return None
            out.append(_l2_normalize([float(v) for v in vec]))
        return out
    except Exception:
        return None


def _hash_ngram_embed(text: str, dim: int = 512) -> List[float]:
    clean = re.sub(r"\s+", " ", (text or "").strip().lower())
    vec = [0.0] * dim
    if not clean:
        return vec
    tokens = re.findall(r"[가-힣a-z0-9_]+", clean)
    grams: List[str] = []
    for tok in tokens:
        grams.append(f"w:{tok}")
        for n in (2, 3):
            if len(tok) >= n:
                for i in range(len(tok) - n + 1):
                    grams.append(f"c{n}:{tok[i:i+n]}")
    for g in grams:
        idx = hash(g) % dim
        vec[idx] += 1.0
    return _l2_normalize(vec)


def _embed_texts(texts: List[str]) -> Tuple[str, List[List[float]]]:
    st_res = _embed_via_cpu_sentence_transformers(texts)
    if st_res is not None:
        backend, vecs = st_res
        if vecs and len(vecs) == len(texts):
            return backend, vecs

    base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip()
    ollama_embed_model = _resolve_ollama_embed_model(base_url)
    if ollama_embed_model:
        vecs = _embed_via_ollama(texts, ollama_embed_model, base_url)
        if vecs and len(vecs) == len(texts):
            return f"ollama:{ollama_embed_model}", vecs

    return "hash-ngram", [_hash_ngram_embed(t) for t in texts]


def _get_indexed_tool_vectors() -> Tuple[str, List[Tuple[Dict[str, Any], List[float]]]]:
    with _TOOL_EMBED_LOCK:
        if _TOOL_EMBED_CACHE["vectors"]:
            return _TOOL_EMBED_CACHE["backend"], _TOOL_EMBED_CACHE["vectors"]

        valid_specs = [
            item for item in ALL_TOOLS_REGISTRY if str(item.get("tool") or "").strip()
        ]
        docs = [_build_tool_embed_text(item) for item in valid_specs]
        backend, vectors = _embed_texts(docs)
        paired = list(zip(valid_specs, vectors))
        _TOOL_EMBED_CACHE["backend"] = backend
        _TOOL_EMBED_CACHE["vectors"] = paired
        return backend, paired


def retrieve_top_tools_by_embedding(
    user_text: str,
    top_k: int = 4,
    min_sim: float = 0.12,
) -> Tuple[str, List[Tuple[Dict[str, Any], float]]]:
    query = (user_text or "").strip()
    if not query:
        return "none", []

    backend, indexed = _get_indexed_tool_vectors()
    if not indexed:
        return backend, []

    if backend.startswith("cpu-st:"):
        st_res = _embed_via_cpu_sentence_transformers([query])
        q_vec = st_res[1][0] if st_res and st_res[1] else _hash_ngram_embed(query)
    elif backend.startswith("ollama:"):
        model_name = backend.split(":", 1)[1]
        base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip()
        q_vecs = _embed_via_ollama([query], model_name, base_url)
        q_vec = q_vecs[0] if q_vecs else _hash_ngram_embed(query)
    else:
        q_vec = _hash_ngram_embed(query)

    scored: List[Tuple[Dict[str, Any], float]] = []
    for spec, vec in indexed:
        sim = _cosine_sim(q_vec, vec)
        if sim >= min_sim:
            scored.append((spec, sim))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    limit = max(1, top_k)
    selected = scored[:limit]

    # 퀴즈 관련 요청일 때 퀴즈 도구 후보가 top_k에서 밀리지 않도록 일부 슬롯 보장
    if _QUIZ_INTENT_RE.search(query):
        selected_names = {str(s.get("tool") or "") for s, _ in selected}
        quiz_candidates = [
            (s, sim)
            for s, sim in scored[limit:]
            if str(s.get("tool") or "") in QUIZ_TOOL_NAMES
        ]
        if not quiz_candidates:
            quiz_candidates = [
                (s, _cosine_sim(q_vec, vec))
                for s, vec in indexed
                if str(s.get("tool") or "") in QUIZ_TOOL_NAMES
                and str(s.get("tool") or "") not in selected_names
            ]
            quiz_candidates.sort(key=lambda pair: pair[1], reverse=True)

        inject_count = min(2, max(0, limit - 1), len(quiz_candidates))
        if inject_count > 0:
            keep_count = max(1, limit - inject_count)
            merged: List[Tuple[Dict[str, Any], float]] = list(selected[:keep_count])
            seen = {str(s.get("tool") or "") for s, _ in merged}
            for q_spec, q_sim in quiz_candidates:
                q_name = str(q_spec.get("tool") or "")
                if q_name and q_name not in seen:
                    merged.append((q_spec, q_sim))
                    seen.add(q_name)
                if len(merged) >= limit:
                    break
            for s, sim in scored:
                s_name = str(s.get("tool") or "")
                if s_name and s_name not in seen:
                    merged.append((s, sim))
                    seen.add(s_name)
                if len(merged) >= limit:
                    break
            selected = merged[:limit]

    return backend, selected


# ---------------------------------------------------------------------------
# LLM 호출 및 라우팅
# ---------------------------------------------------------------------------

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

        hit_rate_limit = False
        for idx, model_name in enumerate(groq_models):
            if _is_excluded_groq_model(model_name):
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
                    hit_rate_limit = True

        if hit_rate_limit:
            _trip_groq_cooldown("429/rate_limit")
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
    """invoke_llm_with_meta를 LangChain Runnable로 제공하는 LLM 래퍼."""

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
            response_metadata={"model_used": model_label or "llm_router"},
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
    ).with_config({"run_name": "llm_router"})


def _build_candidate_input_specs(
    scored_tools: List[Tuple[Dict[str, Any], float]],
) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for t, score in scored_tools:
        specs.append({
            "tool": t.get("tool"),
            "similarity": round(score, 4),
            "description": t.get("description", ""),
            "examples": (t.get("examples") or [])[:3],
            "inputs": t.get("schema") or {},
        })
    return specs

def _format_candidate_scores(
    scored_tools: List[Tuple[Dict[str, Any], float]],
) -> List[str]:
    return [
        f"{spec.get('tool')}({sim:.3f}{'*' if str(spec.get('tool') or '') in QUIZ_TOOL_NAMES else ''})"
        for spec, sim in scored_tools
    ]


def _merge_quiz_route_result(
    user_text: str,
    base_choice: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """퀴즈 의도가 있거나 base_choice가 none일 때 route_quiz_tool과 통합 판정합니다."""
    base_tool = str((base_choice or {}).get("tool") or "none").strip()
    has_quiz_intent = bool(_QUIZ_INTENT_RE.search(user_text or ""))

    if not has_quiz_intent and base_tool not in ("none", "") and base_tool not in QUIZ_TOOL_NAMES:
        return base_choice, "all_tools_llm"

    if not has_quiz_intent and base_tool == "none":
        return {"tool": "none"}, "none_no_quiz_intent"

    quiz_routed = route_quiz_tool(
        user_text=user_text,
        context=context or {},
    ) or {"tool": "none"}
    quiz_tool = str(quiz_routed.get("tool") or "none").strip()

    if quiz_tool and quiz_tool != "none":
        merged_quiz = dict(quiz_routed)
        # 기존 전체 도구 라우터에서 뽑은 부가 인자 중 누락된 값이 있으면 보완
        for k, v in (base_choice or {}).items():
            if k != "tool" and v is not None and merged_quiz.get(k) is None:
                merged_quiz[k] = v
        if base_tool in ("none", ""):
            return merged_quiz, "quiz_router_fallback"
        if base_tool in QUIZ_TOOL_NAMES:
            return merged_quiz, "quiz_router_refined"
        return merged_quiz, "quiz_router_override"

    if base_tool and base_tool != "none":
        return base_choice, "all_tools_llm_kept"

    return {"tool": "none"}, "none"


def _finalize_tool_choice(
    user_text: str,
    stage: str,
    chosen: Dict[str, Any],
    embed_backend: str = "",
    candidates: Optional[List[str]] = None,
) -> Dict[str, Any]:
    final_dict = chosen if isinstance(chosen, dict) and chosen.get("tool") else {"tool": "none"}
    cand_str = f" candidates={candidates}" if candidates is not None else ""
    print(
        f"[FINAL_TOOL] text={user_text!r} embed={embed_backend or 'n/a'}{cand_str} "
        f"stage={stage} -> tool={final_dict.get('tool')} args={final_dict}",
        file=sys.stderr,
    )
    return final_dict


def choose_mcp_tool(
    user_text: str,
    top_k: int = 4,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """전체 도구(뉴스/저장소/Slack뉴스/QUIZ)와 none을 비교해 최종 도구를 선택합니다."""
    embed_backend, top_scored = retrieve_top_tools_by_embedding(
        user_text=user_text,
        top_k=top_k,
        min_sim=0.12,
    )
    candidate_names = _format_candidate_scores(top_scored)

    if not top_scored:
        print(
            f"[DEBUG] text={user_text!r} embed={embed_backend} candidates=[] -> no embedding candidates",
            file=sys.stderr,
        )
        merged, stage = _merge_quiz_route_result(
            user_text=user_text,
            base_choice={"tool": "none"},
            context=context,
        )
        return _finalize_tool_choice(
            user_text=user_text,
            stage=f"no_embed:{stage}",
            chosen=merged,
            embed_backend=embed_backend,
            candidates=[],
        )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    candidate_inputs = _build_candidate_input_specs(top_scored)

    system_prompt = (
        "당신은 사용자 요청의 최종 의도를 파악해 후보 도구 목록 중 가장 알맞은"
        " 도구 1개와 입력 인자를 JSON으로 출력하는 라우터입니다.\n"
        f"현재 시각(KST): {now_str}\n"
        "판단 규칙:\n"
        "1. 각 후보 도구의 description, examples, inputs 스키마를 비교해 사용자"
        " 의도와 가장 잘 일치하는 도구를 선택하세요.\n"
        "2. 사용자가 명시한 조건만 각 도구의 inputs 스키마에 맞춰 추출하고,"
        " 언급되지 않은 선택 인자는 생략하거나 null로 두세요.\n"
        "3. 후보 도구 중 사용자 요청과 맞는 기능이 전혀 없거나 단순 잡담/인사이면"
        ' {"tool": "none"}을 출력하세요.\n'
        "4. 마크다운, 코드블록, 부가 설명 없이 오직 순수 JSON 객체 1개만"
        " 출력하세요.\n\n"
        f"임베딩 검색 상위 후보 도구 목록:\n{json.dumps(candidate_inputs, ensure_ascii=False)}"
    )

    for attempt in range(2):
        active_prompt = (
            system_prompt
            if attempt == 0
            else (
                system_prompt
                + "\n\n주의: 직전 출력이 JSON 파싱에 실패했습니다. 다른 말은"
                ' 일절 쓰지 말고 {"tool": "...", ...} 형식의 JSON만 출력하세요.'
            )
        )
        raw = invoke_llm_with_fallback(
            messages=[
                SystemMessage(content=active_prompt),
                HumanMessage(content=user_text),
            ],
            temperature=0.0,
            max_tokens=2700,
            prefer_local=None,
        )
        parsed = extract_json(raw or "")
        print(
            f"[DEBUG] text={user_text!r} embed={embed_backend}"
            f" candidates={candidate_names} attempt={attempt+1} -> parsed={parsed}",
            file=sys.stderr,
        )
        if parsed and parsed.get("tool") in VALID_TOOLS:
            merged, stage = _merge_quiz_route_result(
                user_text=user_text,
                base_choice=parsed,
                context=context,
            )
            return _finalize_tool_choice(
                user_text=user_text,
                stage=f"attempt_{attempt+1}:{stage}",
                chosen=merged,
                embed_backend=embed_backend,
                candidates=candidate_names,
            )

    merged, stage = _merge_quiz_route_result(
        user_text=user_text,
        base_choice={"tool": "none"},
        context=context,
    )
    return _finalize_tool_choice(
        user_text=user_text,
        stage=f"parse_fallback:{stage}",
        chosen=merged,
        embed_backend=embed_backend,
        candidates=candidate_names,
    )

def resolve_backend_value_with_llm(
    raw_val: Any,
    user_text: str = "",
    default: Optional[str] = None,
) -> Optional[str]:
    if raw_val is None or isinstance(raw_val, bool):
        raw_str = ""
    else:
        raw_str = str(raw_val).strip()

    if not raw_str and not (user_text or "").strip():
        return default

    prompt = (
        "당신은 저장소 백엔드 대상을 판별하는 분류기입니다.\n"
        "후보 값과 사용자 원문을 보고 아래 세 값 중 하나만 JSON으로"
        " 출력하세요:\n"
        '- "sqlite": 로컬 파일 기반 SQLite 저장소(예: sqlite, 파일, 로컬 파일,'
        " news_store.sqlite 등)\n"
        '- "postgres": 원격 DB 저장소(예: postgres, postgresql, neon, 네온,'
        " 네온db, db 등)\n"
        "- null: 특정 저장소가 명시되지 않았거나 미지정/자동/null인 경우\n\n"
        "규칙:\n"
        "1. 마크다운, 코드블록, 설명 없이 오직 JSON 1개만 출력하세요.\n"
        '출력 형식: {"backend": "sqlite"} 또는 {"backend": "postgres"} 또는'
        ' {"backend": null}\n\n'
        f"후보 값: {raw_val!r}\n"
        f"사용자 원문: {user_text!r}"
    )

    parsed = extract_json(
        invoke_llm_with_fallback(
            messages=[HumanMessage(content=prompt)],
            temperature=0.0,
            max_tokens=100,
            prefer_local=None,
        )
        or ""
    )

    if isinstance(parsed, dict) and "backend" in parsed:
        b = parsed.get("backend")
        if b is None:
            return None
        b_clean = str(b).strip().lower()
        if b_clean in ("sqlite", "postgres"):
            return b_clean

    low = f"{raw_str} {user_text}".lower()
    if "sqlite" in low:
        return "sqlite"
    if "postgres" in low or "neon" in low or "네온" in low:
        return "postgres"
    return default


def resolve_positive_int_with_llm(
    raw_val: Any,
    user_text: str = "",
    field_name: str = "count",
    default: Optional[int] = None,
) -> Optional[int]:
    if raw_val is None or isinstance(raw_val, bool):
        return default

    raw_str = str(raw_val).strip()
    if not raw_str:
        return default

    prompt = (
        "당신은 사용자 요청과 추출된 값을 보고 양의 정수(1 이상의 정수)를"
        " 확정하는 판별기입니다.\n"
        "규칙:\n"
        "1. '전체', '모두', '다', '전부', '제한없음', '미지정', 'null', 'none',"
        " 0 이하, 음수 등 구체적인 양의 개수가 아니거나 전체 대상이면 반드시"
        " null을 출력하세요.\n"
        "2. 명확한 양의 정수(예: 1, 3, 5, '3개', '최근 7일')라면 해당 정수만"
        " 숫자로 출력하세요.\n"
        "3. 마크다운, 코드블록, 설명 없이 오직 JSON 1개만 출력하세요.\n"
        '출력 형식: {"value": 3} 또는 {"value": null}\n\n'
        f"필드명: {field_name}\n"
        f"후보 값: {raw_val!r}\n"
        f"사용자 원문: {user_text!r}"
    )

    parsed = extract_json(
        invoke_llm_with_fallback(
            messages=[HumanMessage(content=prompt)],
            temperature=0.0,
            max_tokens=100,
            prefer_local=None,
        )
        or ""
    )

    if isinstance(parsed, dict) and "value" in parsed:
        val = parsed.get("value")
        if val is None:
            return None
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
        if isinstance(val, str) and val.strip().isdigit():
            num = int(val.strip())
            return num if num > 0 else None

    if isinstance(raw_val, int):
        return raw_val if raw_val > 0 else None
    if raw_str.isdigit():
        num = int(raw_str)
        return num if num > 0 else None
    return default


def resolve_quiz_keyword_with_llm(
    raw_kw: Optional[str],
    user_text: str = "",
) -> Optional[str]:
    cleaned_kw = (raw_kw or "").strip()
    cleaned_user = (user_text or "").strip()
    if not cleaned_kw and not cleaned_user:
        return None

    prompt = (
        "당신은 뉴스 퀴즈 생성의 주제/키워드 필터를 판별하는 분류기입니다.\n"
        "후보 키워드와 사용자 원문을 보고 특정 주제/키워드로 좁혀야 하면 해당"
        " 키워드 문자열을, 전체/랜덤/아무거나/일반 등 특정 주제 제한이 없으면"
        " null을 반환하세요.\n\n"
        "규칙:\n"
        "1. '전체', '모두', '일반', '랜덤', '아무거나', '최근 뉴스'처럼 특정"
        " 주제/키워드가 아닌 경우 반드시 null을 출력하세요.\n"
        "2. '반도체', '금리', 'AI', '정치', '경제'처럼 특정 주제나 키워드가"
        " 명확하면 핵심 키워드만 문자열로 출력하세요.\n"
        "3. 마크다운, 코드블록, 설명 없이 오직 JSON 1개만 출력하세요.\n"
        '출력 형식: {"keyword": "반도체"} 또는 {"keyword": null}\n\n'
        f"후보 키워드: {cleaned_kw!r}\n"
        f"사용자 원문: {cleaned_user!r}"
    )

    parsed = extract_json(
        invoke_llm_with_fallback(
            messages=[HumanMessage(content=prompt)],
            temperature=0.0,
            max_tokens=100,
            prefer_local=None,
        )
        or ""
    )

    if isinstance(parsed, dict) and "keyword" in parsed:
        val = parsed.get("keyword")
        if val is None:
            return None
        val_str = str(val).strip()
        if not val_str or val_str.lower() in ("null", "none"):
            return None
        return val_str

    return cleaned_kw or None


def extract_delete_args_with_llm(
    user_text: str, chosen: Dict[str, Any]
) -> Dict[str, Any]:
    merged = unwrap_tool_args(chosen)
    schema = {
        "target_backend": "sqlite | postgres | null",
        "source": "언론사/섹션명만 (예: '연합', '조선일보', '동아/스포츠') | null",
        "category": "분야명 (예: '경제', '정치', 'IT', '과학', '스포츠') | null",
        "keyword": "본문/제목/키워드 검색어 | null",
        "days": "최근 N일 기준 정수 | null",
        "limit": "삭제할 건수 정수 | null",
        "order": "oldest | newest",
        "delete_all": (
            "boolean (전체/전부/모두/다 삭제면 true, 조건/건수/키워드/언론사"
            " 삭제면 false)"
        ),
    }

    system_prompt = (
        "당신은 delete_news_records 도구의 인자를 사용자 요청에서 추출하는"
        " JSON 추출기입니다.\n"
        "규칙:\n"
        "1. 마크다운, 코드블록, 설명 없이 순수 JSON 객체 1개만 출력하세요.\n"
        "2. 전체/전부/모두/다 삭제 요청이면 delete_all=true로 두고 나머지"
        " 필터(source, category, keyword, days, limit)는 null로 두세요.\n"
        "3. '오래된/옛날/먼저 들어온' 표현이 있으면 order='oldest', 그 외에는"
        " 'newest'로 설정하세요.\n"
        "4. 요청에 없는 값은 null로 채우세요.\n\n"
        f"추출 스키마:\n{json.dumps(schema, ensure_ascii=False)}"
    )

    raw = invoke_llm_with_fallback(
        messages=[
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_text),
        ],
        temperature=0.0,
        max_tokens=3000,
        prefer_local=None,
    )
    extracted = extract_json(raw or "") or {}

    result = dict(merged)
    for k, v in extracted.items():
        if v is not None:
            result[k] = v
    result["tool"] = "delete_news_records"
    return result


