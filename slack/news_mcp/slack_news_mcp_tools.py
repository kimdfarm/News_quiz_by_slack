from typing import Any, Dict, List

SLACK_NEWS_MCP_REGISTRY: List[Dict[str, Any]] = [
    {
        "tool": "collect_rss_for_slack_tool",
        "group": "slack_news",
        "intent_tags": ["수집", "크롤링", "가져와", "긁어와", "모아줘"],
        "tags": ["rss", "언론사", "카테고리", "뉴스", "진행", "슬랙"],
        "description": (
            "Slack에서 언론사·카테고리 RSS 피드를 수집하면서 진행 중 메시지 1개를 "
            "실시간 수정(chat.update)하고 완료 요약 메시지 1개를 추가해 "
            "총 2개 메시지로 안내하는 Slack 전용 수집 도구."
        ),
        "examples": [
            "언론사별 각 정보 4개씩 가져와",
            "연합/경제 수집해줘",
        ],
        "schema": {
            "tool": "collect_rss_for_slack_tool",
            "request_text": "문자열",
            "channel": "문자열",
            "thread_ts": "문자열 | null",
            "storage_mode": "sqlite | postgres | null",
            "sqlite_path": "문자열 | null",
        },
    },
    {
        "tool": "open_rss_picker_for_slack_tool",
        "group": "slack_news",
        "intent_tags": ["직접", "선택", "골라", "수동", "커스텀"],
        "tags": ["rss", "언론사", "카테고리", "목록", "ui", "체크박스", "슬랙"],
        "description": (
            "사용자가 언론사 또는 카테고리를 직접 고르려 할 때 Slack에 "
            "인터랙티브 선택 UI(1개 메시지)를 띄우는 도구. 일반 요청이나 "
            "도구 없음('none')과는 구분된다."
        ),
        "examples": [
            "RSS 언론 수집을 내가 직접 할게 줘",
            "언론사나 카테고리 직접 고를래",
        ],
        "schema": {
            "tool": "open_rss_picker_for_slack_tool",
            "channel": "문자열",
            "limit": "정수 | null",
            "storage_mode": "sqlite | postgres | null",
        },
    },
]