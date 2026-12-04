from __future__ import annotations

import os
from typing import Any, Dict, Optional

from slack.quiz_mcp.runtime import log_stderr

try:
    from langsmith import Client as LangSmithClient
    from langsmith.run_helpers import traceable
except Exception:  # pragma: no cover
    LangSmithClient = None  # type: ignore[assignment]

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


@traceable(name="quiz_grading_explanation", run_type="chain")
def traced_grading_explanation(
    *,
    quiz_id: str,
    user_id: str,
    user_answer: str,
    explanation_text: str,
    raw_eval: Optional[Dict[str, Any]] = None,
) -> str:
    """채점 및 해설 생성 결과를 LangSmith 트레이스로 기록합니다."""
    return explanation_text


def record_quiz_feedback_to_langsmith(
    *,
    key: str,  # 예: "user_feedback", "rebuttal", "critique"
    comment: str,
    quiz_id: str,
    user_id: str,
    channel_id: str = "",
    thread_ts: str = "",
    score: Optional[float] = None,
    run_id: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """스레드 피드백·반박·비평을 LangSmith Feedback으로 저장합니다."""
    client = _get_langsmith_client()
    if client is None:
        return False

    payload: Dict[str, Any] = {
        "quiz_id": quiz_id,
        "user_id": user_id,
        "channel_id": channel_id,
        "thread_ts": thread_ts,
        **(extra_metadata or {}),
    }

    try:
        if run_id:
            client.create_feedback(
                run_id=run_id,
                key=key,
                score=score,
                comment=(comment or "")[:2000],
                value=payload,
            )
        else:
            client.create_feedback(
                run_id=None,
                key=key,
                score=score,
                comment=f"[{key}][quiz_id={quiz_id}][user={user_id}] {comment or ''}"[:2000],
                source_run_id=None,
                project_name=_resolve_project_name(),
                value=payload,
            )
        return True
    except Exception as exc:
        log_stderr(f"[LANGSMITH_FEEDBACK_ERR] key={key}: {exc}")
        return False


def append_feedback_example_to_langsmith_dataset(
    *,
    feedback_type: str,  # 예: "user_feedback", "rebuttal", "critique"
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
        "user_id": user_id,
        "user_input": user_input,
        "title": rec.get("title") or "",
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