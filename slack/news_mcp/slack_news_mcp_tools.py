from typing import Any, Dict, List

SLACK_NEWS_MCP_REGISTRY: List[Dict[str, Any]] = [
    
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