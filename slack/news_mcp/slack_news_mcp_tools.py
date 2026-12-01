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
    {
        "tool": "start_periodic_rss_schedule",
        "group": "slack_news",
        "intent_tags": ["스케줄", "주기", "반복", "예약", "간격", "마다"],
        "tags": ["스케줄", "주기", "반복", "rss", "예약", "간격", "마다", "슬랙"],
        "description": (
            "Slack에서 schedule_planner의 표준 시간 계획(시작/종료 시각, 반복 텀, 정제된 요청, 개수)을 "
            "받아 주기적으로 RSS 뉴스를 수집하고, 진행 중 메시지 1개(chat.update)와 "
            "완료 메시지 1개(chat.postMessage)로 2-메시지 리포팅을 수행하는 Slack 전용 스케줄 시작 도구."
        ),
        "examples": [
            "14시까지 5분마다 IT 뉴스 3개씩 모아줘",
            "오후 1시 10분까지 it관련 언론사들 1개씩 7분마다 해줘",
            "30분마다 연합뉴스 정치 5개씩 2시간 동안 가져와",
        ],
        "schema": {
            "tool": "start_periodic_rss_schedule",
            "user_request": "string (원본 스케줄 요청 문장)",
            "interval_seconds": "number | null (반복 텀, 초 단위)",
            "until_iso": "string | null (종료 시각 ISO-8601)",
            "duration_seconds": "number | null (지속 시간, 초 단위)",
            "limit": "integer | null (수집 개수 제한, 'N개씩' 요청 시 정수)",
            "request_text": "string | null (정제된 RSS 수집 요청)",
        },
    },
    {
        "tool": "stop_periodic_rss_schedule",
        "group": "slack_news",
        "intent_tags": ["중단", "멈춰", "정지", "취소", "그만"],
        "tags": ["스케줄 중단", "멈춤", "정지", "취소", "슬랙"],
        "description": (
            "Slack에서 현재 실행 중인 주기 RSS 수집 스케줄을 즉시 중단하고 "
            "중단 완료 메시지를 2-메시지 리포터 흐름에 맞춰 보고하는 Slack 전용 중단 도구."
        ),
        "examples": [
            "주기 수집 멈춰",
            "스케줄 중단해줘",
            "반복 뉴스 수집 그만해",
        ],
        "schema": {
            "tool": "stop_periodic_rss_schedule",
        },
    },
    {
        "tool": "get_periodic_rss_schedule_status",
        "group": "slack_news",
        "intent_tags": ["상태", "현황", "확인", "조회"],
        "tags": ["스케줄 상태", "확인", "조회", "슬랙"],
        "description": (
            "Slack에서 현재 진행 중인 주기 RSS 수집 스케줄의 활성 여부, "
            "시작/종료 시각, 반복 텀, 누적 실행/저장 현황을 조회해 안내하는 Slack 전용 상태 도구."
        ),
        "examples": [
            "지금 스케줄 돌고 있어?",
            "주기 수집 상태 알려줘",
        ],
        "schema": {
            "tool": "get_periodic_rss_schedule_status",
        },
    },
]