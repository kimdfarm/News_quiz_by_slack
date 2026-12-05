from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

from slack.quiz_mcp.runtime import log_stderr

try:
    from langsmith import Client as LangSmithClient
    from langsmith.run_helpers import traceable, tracing_context
except Exception:  # pragma: no cover
    LangSmithClient = None  # type: ignore[assignment]
    tracing_context = None  # type: ignore[assignment]

    def traceable(*args: Any, **kwargs: Any):  # type: ignore[no-redef]
        def _decorator(fn: Any) -> Any:
            return fn

        return _decorator


def _get_langsmith_client() -> Optional[Any]:
    if LangSmithClient is None:
        return None
    api_key = (
        os.getenv("LANGSMITH_API_KEY")
        or os.getenv("LANGCHAIN_API_KEY")
        or ""
    ).strip()
    if not api_key:
        return None
    try:
        return LangSmithClient(api_key=api_key)
    except Exception as exc:
        log_stderr(f"[LANGSMITH_CLIENT_ERR]: {exc}")
        return None


def _resolve_project_name() -> str:
    return (
        os.getenv("LANGSMITH_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT")
        or "default"
    ).strip()


def build_title_project_name(
    *,
    title: Optional[str] = None,
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    fallback: Optional[str] = None,
) -> str:
    """퀴즈의 title을 최우선으로 사용해 읽기 쉬운 LangSmith project_name을 생성합니다."""
    raw = (
        str(title or "").strip()
        or str(topic or "").strip()
        or str(quiz_id or "").strip()
        or str(fallback or "").strip()
        or _resolve_project_name()
    )
    cleaned = re.sub(r"\s+", "-", raw).strip("-")
    cleaned = re.sub(r"[^0-9A-Za-z가-힣._-]", "", cleaned)
    return cleaned[:100] or "quiz-project"


@traceable(name="quiz_grading_explanation", run_type="chain")
def _traced_grading_explanation_impl(
    *,
    quiz_id: str,
    quiz_title: str,
    user_id: str,
    user_answer: str,
    explanation_text: str,
    raw_eval: Optional[Dict[str, Any]] = None,
) -> str:
    return explanation_text


def traced_grading_explanation(
    *,
    quiz_id: str,
    user_id: str,
    user_answer: str,
    explanation_text: str,
    raw_eval: Optional[Dict[str, Any]] = None,
    quiz_record: Optional[Dict[str, Any]] = None,
) -> str:
    """채점 및 해설 생성 결과를 title 기반 LangSmith 프로젝트 트레이스로 기록합니다."""
    rec = quiz_record or {}
    ls_meta = rec.get("langsmith") if isinstance(rec.get("langsmith"), dict) else {}
    quiz_title = str(rec.get("title") or "").strip()
    project_name = build_title_project_name(
        title=quiz_title,
        topic=rec.get("topic"),
        quiz_id=quiz_id,
        fallback=ls_meta.get("project_name"),
    )
    run_name = f"grading_{quiz_title or quiz_id}"[:80]

    if tracing_context is not None:
        with tracing_context(
            project_name=project_name,
            metadata={
                "quiz_id": quiz_id,
                "quiz_title": quiz_title,
                "topic": rec.get("topic") or "",
                "user_id": user_id,
            },
        ):
            return _traced_grading_explanation_impl(
                quiz_id=quiz_id,
                quiz_title=quiz_title,
                user_id=user_id,
                user_answer=user_answer,
                explanation_text=explanation_text,
                raw_eval=raw_eval,
                langsmith_extra={"name": run_name},
            )

    return _traced_grading_explanation_impl(
        quiz_id=quiz_id,
        quiz_title=quiz_title,
        user_id=user_id,
        user_answer=user_answer,
        explanation_text=explanation_text,
        raw_eval=raw_eval,
    )


def record_quiz_feedback_to_langsmith(
    *,
    key: str,
    comment: str,
    quiz_id: str,
    user_id: str,
    channel_id: str = "",
    thread_ts: str = "",
    score: Optional[float] = None,
    run_id: Optional[str] = None,
    quiz_record: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """스레드 피드백·반박·비평을 title 기반 LangSmith 프로젝트 Feedback으로 저장합니다."""
    client = _get_langsmith_client()
    if client is None:
        return False

    rec = quiz_record or {}
    ls_meta = rec.get("langsmith") if isinstance(rec.get("langsmith"), dict) else {}
    quiz_title = str(rec.get("title") or (extra_metadata or {}).get("quiz_title") or "").strip()
    topic = str(rec.get("topic") or (extra_metadata or {}).get("topic") or "").strip()
    project_name = build_title_project_name(
        title=quiz_title,
        topic=topic,
        quiz_id=quiz_id,
        fallback=ls_meta.get("project_name"),
    )

    payload: Dict[str, Any] = {
        "quiz_id": quiz_id,
        "quiz_title": quiz_title,
        "topic": topic,
        "user_id": user_id,
        "channel_id": channel_id,
        "thread_ts": thread_ts,
        **(extra_metadata or {}),
    }

    title_prefix = f"[{quiz_title}]" if quiz_title else f"[quiz_id={quiz_id}]"
    try:
        if run_id:
            client.create_feedback(
                run_id=run_id,
                key=key,
                score=score,
                comment=f"{title_prefix} {comment or ''}".strip()[:2000],
                value=payload,
            )
        else:
            client.create_feedback(
                run_id=None,
                key=key,
                score=score,
                comment=f"[{key}]{title_prefix}[user={user_id}] {comment or ''}"[:2000],
                source_run_id=None,
                project_name=project_name,
                value=payload,
            )
        return True
    except Exception as exc:
        log_stderr(f"[LANGSMITH_FEEDBACK_ERR] key={key}: {exc}")
        return False


def append_feedback_example_to_langsmith_dataset(
    *,
    feedback_type: str,
    quiz_id: str,
    user_id: str,
    user_input: str,
    model_output: Dict[str, Any],
    quiz_record: Optional[Dict[str, Any]] = None,
    dataset_name: Optional[str] = None,
) -> bool:
    """스레드 피드백·반박·비평 사례를 LangSmith Dataset 예제로 누적합니다."""
    client = _get_langsmith_client()
    if client is None:
        return False

    ds_name = (
        dataset_name
        or os.getenv("LANGSMITH_QUIZ_FEEDBACK_DATASET")
        or "slack-thread-feedback-critique"
    ).strip()
    if not ds_name:
        return False

    rec = quiz_record or {}
    questions = rec.get("questions") or []
    first_q = questions[0] if questions and isinstance(questions[0], dict) else {}

    inputs: Dict[str, Any] = {
        "feedback_type": feedback_type,
        "quiz_id": quiz_id,
        "topic": rec.get("topic") or "",
        "title": rec.get("title") or "",
        "user_id": user_id,
        "user_input": user_input,
        "question": first_q.get("stem") or first_q.get("question") or "",
    }
    outputs: Dict[str, Any] = {
        "model_output": model_output,
        "reference_answer": first_q.get("answer") or first_q.get("answer_indices"),
        "reference_explanation": first_q.get("explanation") or "",
    }

    try:
        try:
            dataset = client.read_dataset(dataset_name=ds_name)
        except Exception:
            dataset = client.create_dataset(
                dataset_name=ds_name,
                description="Slack 퀴즈 스레드 피드백·반박·비평 전용 데이터셋",
            )

        client.create_example(
            dataset_id=dataset.id,
            inputs=inputs,
            outputs=outputs,
        )
        return True
    except Exception as exc:
        log_stderr(f"[LANGSMITH_DATASET_ERR] dataset={ds_name}: {exc}")
        return False