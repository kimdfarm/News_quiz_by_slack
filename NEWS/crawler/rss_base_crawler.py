from datetime import datetime
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Union
import xml.etree.ElementTree as ET
import traceback
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import feedparser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
import requests
import trafilatura

load_dotenv()

_THIS_FILE = Path(__file__).resolve()
if _THIS_FILE.parent.name == "crawler" and _THIS_FILE.parent.parent.name == "NEWS":
    PROJECT_ROOT = _THIS_FILE.parent.parent.parent
else:
    PROJECT_ROOT = _THIS_FILE.parent.parent

SQLITE_DIR = PROJECT_ROOT / "SQLITE"
SQLITE_DIR.mkdir(parents=True, exist_ok=True)

_raw_sqlite_name = os.path.basename(
    (os.getenv("NEWS_SQLITE_PATH") or "news_store.sqlite").strip()
)
if not _raw_sqlite_name.endswith((".sqlite", ".db", ".sqlite3")):
    _raw_sqlite_name = f"{_raw_sqlite_name}.sqlite"

DEFAULT_SQLITE_PATH = str(SQLITE_DIR / _raw_sqlite_name)

from database import (
    generate_content_hash,
    get_db_connection,
    save_news_article,
)
from NEWS.core.storage_state import (
    get_persisted_storage_mode,
    normalize_storage_mode,
)
from NEWS.crawler.sqlite_store import (
    get_existing_urls_sqlite,
    init_sqlite_db,
    save_news_article_sqlite,
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml, text/html, */*;q=0.8",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
}
_CACHED_CHAIN = None
MIN_LLM_CONTENT_CHARS = int(os.getenv("MIN_LLM_CONTENT_CHARS", "120"))


def _resolve_storage_mode(storage_mode: Optional[str] = None) -> str:
    explicit = normalize_storage_mode(storage_mode)
    if explicit in ("sqlite", "postgres"):
        return explicit
    return get_persisted_storage_mode()


def _resolve_sqlite_path(sqlite_path: Optional[str] = None) -> str:
    cleaned = (sqlite_path or "").strip()
    return cleaned if cleaned else DEFAULT_SQLITE_PATH


def _fetch_existing_urls_by_mode(
    urls: List[str], mode: str, sqlite_path: Optional[str]
) -> set:
    try:
        if mode == "sqlite":
            effective_sqlite = _resolve_sqlite_path(sqlite_path)
            init_sqlite_db(effective_sqlite)
            result = get_existing_urls_sqlite(urls, db_path=effective_sqlite)
        else:
            result = get_existing_urls(urls)
        return set(result) if result else set()
    except Exception as e:
        print(
            f"  [!] 기존 URL 조회 실패 ({mode}), 중복 체크를 건너뜁니다: {e}",
            file=sys.stderr,
        )
        return set()


def _persist_article_by_mode(
    article_data: Dict[str, Any], mode: str, sqlite_path: Optional[str]
) -> None:
    if mode == "sqlite":
        effective_sqlite = _resolve_sqlite_path(sqlite_path)
        save_news_article_sqlite(article_data, db_path=effective_sqlite)
        return
    save_news_article(article_data)


def _get_router_llm_callable():
    from NEWS.core.llm_router import get_last_used_model, get_router_llm
    return get_router_llm, get_last_used_model


def _resolve_env_prefer_local() -> Optional[bool]:
    raw = (os.getenv("PREFER_LOCAL_LLM") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def _get_or_build_chain():
    global _CACHED_CHAIN
    if _CACHED_CHAIN is not None:
        return _CACHED_CHAIN

    get_router_llm, _ = _get_router_llm_callable()
    parser = JsonOutputParser()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "뉴스 기사 및 기자 관점 분석기입니다. 유효한 JSON만 출력하세요. "
            "키: summary_facts(문자열), author_opinion(문자열), "
            "stance_type('긍정'|'부정'|'비판'|'중립'), keywords(문자열 리스트,"
            " 최대 5개).",
        ),
        (
            "human",
            "제목: {title}\n"
            "본문: {content}\n\n"
            "1. summary_facts: 핵심 사실 요약(3문장 이내)\n"
            "2. author_opinion: 기자 관점·전망·비판('기자는 ~평가한다' 같은"
            ' 설명투 지양, 없으면 "")\n'
            "3. stance_type: 긍정, 부정, 비판, 중립 중 1개\n"
            "4. keywords: 핵심 키워드(최대 5개)\n"
            'JSON 예시: {{"summary_facts":"...","author_opinion":"...","stance_type":"중립","keywords":["..."]}}',
        ),
    ])

    max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "700"))
    router_llm = get_router_llm(
        temperature=0.1,
        max_tokens=max_tokens,
        prefer_local=_resolve_env_prefer_local(),
    )

    _CACHED_CHAIN = (prompt | router_llm | parser).with_config({
        "run_name": "rss_article_chain"
    })
    return _CACHED_CHAIN

def get_existing_urls(urls: List[str]) -> set:
    """여러 URL 중 이미 news_perspectives에 존재하는 URL 집합을 반환합니다."""
    clean_urls = list(
        {(u or "").strip() for u in (urls or []) if (u or "").strip()}
    )
    if not clean_urls:
        return set()

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT url FROM news_perspectives WHERE url = ANY(%s);",
            (clean_urls,),
        )
        return {row[0] for row in cur.fetchall() if row and row[0]}
    finally:
        cur.close()
        conn.close()


def _clean_text(text: Optional[str]) -> str:
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    return re.sub(r"\s+", " ", unescaped).strip()


def _parse_pub_date(raw_date: Optional[str], entry=None) -> datetime:
    if entry is not None:
        for attr in ("published_parsed", "updated_parsed"):
            parsed_tuple = getattr(entry, attr, None)
            if parsed_tuple:
                try:
                    return datetime(*parsed_tuple[:6])
                except Exception:
                    pass

    if raw_date:
        s = _clean_text(raw_date)
        s_no_tz = re.sub(
            r"\s*(KST|UTC|GMT|[+-]\d{2}:?\d{2})$", "", s, flags=re.IGNORECASE
        ).strip()
        for fmt in (
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d",
            "%Y/%m/%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y.%m.%d %H:%M:%S",
            "%Y.%m.%d %H:%M",
        ):
            try:
                return datetime.strptime(s_no_tz, fmt)
            except ValueError:
                continue
        try:
            dt = parsedate_to_datetime(s)
            return dt.replace(tzinfo=None) if dt.tzinfo else dt
        except Exception:
            pass

    return datetime.now()


def _fetch_xml_bytes(rss_url: str) -> Optional[bytes]:
    headers = {
        **DEFAULT_HEADERS,
        "Referer": "https://www.hankyung.com/feed",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "same-origin",
        "DNT": "1",
    }

    last_err: Optional[Exception] = None
    try:
        with requests.Session() as sess:
            resp = sess.get(
                rss_url, headers=headers, timeout=15, allow_redirects=True
            )
            resp.raise_for_status()
            return resp.content
    except Exception as e:
        last_err = e

    try:
        import cloudscraper  # type: ignore

        scraper = cloudscraper.create_scraper(
            browser={
                "browser": "chrome",
                "platform": "windows",
                "desktop": True,
            }
        )
        resp = scraper.get(rss_url, timeout=15)
        resp.raise_for_status()
        return resp.content
    except ImportError:
        pass
    except Exception as e:
        last_err = e

    try:
        from curl_cffi import requests as cffi_requests  # type: ignore

        resp = cffi_requests.get(rss_url, impersonate="chrome124", timeout=15)
        resp.raise_for_status()
        return resp.content
    except ImportError:
        pass
    except Exception as e:
        last_err = e

    print(f"  [!] RSS HTTP 요청 실패 ({rss_url}): {last_err}", file=sys.stderr)
    return None


def parse_rss_items(rss_url: str) -> List[Dict[str, Any]]:
    raw_xml = _fetch_xml_bytes(rss_url)
    if not raw_xml:
        return []

    items: List[Dict[str, Any]] = []
    feed = feedparser.parse(raw_xml) if raw_xml else feedparser.parse(rss_url)
    for entry in getattr(feed, "entries", []) or []:
        title = _clean_text(entry.get("title")) or "제목 없음"
        link = _clean_text(entry.get("link"))
        description = _clean_text(
            entry.get("summary") or entry.get("description")
        )
        author = _clean_text(entry.get("author"))
        raw_pub = _clean_text(
            entry.get("published") or entry.get("updated")
        )
        items.append({
            "title": title,
            "link": link,
            "description": description,
            "author": author,
            "pub_date_raw": raw_pub,
            "published_at": _parse_pub_date(raw_pub, entry=entry),
        })

    if raw_xml:
        try:
            root = ET.fromstring(raw_xml)
            xml_items = root.findall(".//item")
            if xml_items and (not items or len(xml_items) > len(items)):
                items = []
                for node in xml_items:
                    raw_pub = _clean_text(node.findtext("pubDate"))
                    items.append({
                        "title": _clean_text(node.findtext("title"))
                        or "제목 없음",
                        "link": _clean_text(node.findtext("link")),
                        "description": _clean_text(
                            node.findtext("description")
                        ),
                        "author": _clean_text(node.findtext("author")),
                        "pub_date_raw": raw_pub,
                        "published_at": _parse_pub_date(raw_pub),
                    })
            elif xml_items and items:
                for idx, node in enumerate(xml_items):
                    if idx >= len(items):
                        break
                    if not items[idx]["link"]:
                        items[idx]["link"] = _clean_text(
                            node.findtext("link")
                        )
                    if not items[idx]["author"]:
                        items[idx]["author"] = _clean_text(
                            node.findtext("author")
                        )
                    if not items[idx]["description"]:
                        items[idx]["description"] = _clean_text(
                            node.findtext("description")
                        )
                    if not items[idx]["pub_date_raw"]:
                        raw_pub = _clean_text(node.findtext("pubDate"))
                        items[idx]["pub_date_raw"] = raw_pub
                        items[idx]["published_at"] = _parse_pub_date(raw_pub)
        except Exception as e:
            print(
                f"  [!] XML ElementTree 보조 파싱 스킵: {e}", file=sys.stderr
            )

    return items


def _extract_arc_fusion_content(html_text: str) -> str:
    """Arc Publishing(<script id='fusion-metadata'>) JSON에서 본문 텍스트를 추출합니다."""
    soup = BeautifulSoup(html_text, "html.parser")
    script_tag = soup.find("script", id="fusion-metadata")
    script_body = (
        script_tag.string or script_tag.get_text() if script_tag else html_text
    )

    marker = "Fusion.globalContent="
    idx = script_body.find(marker)
    if idx == -1:
        marker = "Fusion.globalContent ="
        idx = script_body.find(marker)
    if idx == -1:
        return ""

    json_start = script_body.find("{", idx)
    if json_start == -1:
        return ""

    try:
        decoder = json.JSONDecoder()
        data, _ = decoder.raw_decode(script_body, json_start)
    except Exception:
        return ""

    if not isinstance(data, dict):
        return ""

    paragraphs: List[str] = []
    for el in data.get("content_elements") or []:
        if not isinstance(el, dict):
            continue
        el_type = el.get("type")
        if el_type in ("text", "raw_html", "header"):
            raw = el.get("content") or ""
            clean = _clean_text(
                BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)
            )
            if clean:
                paragraphs.append(clean)

    return "\n".join(paragraphs)


def fetch_article_details(url: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "raw_content": "",
        "author": "",
        "thumbnail": "",
        "final_url": url,
    }
    if not url:
        return result

    try:
        response = requests.get(
            url, headers=DEFAULT_HEADERS, timeout=15, allow_redirects=True
        )
        result["final_url"] = response.url or url
        if response.status_code != 200:
            print(
                f"    [debug] status={response.status_code}"
                f" url={result['final_url']} len=0",
                file=sys.stderr,
            )
            return result

        if not response.encoding or response.encoding.lower() in (
            "iso-8859-1",
            "windows-1252",
        ):
            response.encoding = response.apparent_encoding or "utf-8"

        html_text = response.text
        extracted_json = trafilatura.extract(
            html_text,
            output_format="json",
            include_comments=False,
            include_tables=False,
            favor_precision=False,
        )
        if extracted_json:
            data = json.loads(extracted_json)
            result["raw_content"] = (data.get("text") or "").strip()
            result["author"] = _clean_text(data.get("author"))
            result["thumbnail"] = (data.get("image") or "").strip()

        if len(result["raw_content"]) < 80:
            arc_text = _extract_arc_fusion_content(html_text)
            if len(arc_text) > len(result["raw_content"]):
                result["raw_content"] = arc_text

        print(
            f"    [debug] status={response.status_code}"
            f" url={result['final_url']} len={len(result['raw_content'])}",
            file=sys.stderr,
        )
        return result
    except Exception as e:
        print(
            f"    [debug] request_error url={result['final_url']} err={e}",
            file=sys.stderr,
        )
        print(f"  [!] 본문 스크래핑 실패 ({url}): {e}", file=sys.stderr)
        return result


def _build_default_analysis(
    title: str, raw_content: str, category: str
) -> Dict[str, Any]:
    clean_text = (raw_content or title or "").strip()
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?다])\s+", clean_text)
        if s.strip()
    ]
    summary = " ".join(sentences[:3]) if sentences else clean_text[:300]
    return {
        "summary_facts": summary[:450],
        "author_opinion": "",
        "stance_type": "중립",
        "keywords": [category] if category else ["뉴스"],
        "model_used": "fallback_raw",
    }


def analyze_article_with_llm(
    title: str, raw_content: str, category: str = "뉴스"
) -> Dict[str, Any]:
    default_res = _build_default_analysis(title, raw_content, category)
    if not raw_content or len(raw_content.strip()) < MIN_LLM_CONTENT_CHARS:
        return default_res

    text = re.sub(r"\s+", " ", raw_content).strip()
    max_input_chars = int(os.getenv("LLM_MAX_INPUT_CHARS", "4000"))
    if len(text) > max_input_chars:
        head_len = int(max_input_chars * 0.7)
        tail_len = max_input_chars - head_len
        content_for_llm = f"{text[:head_len]} ... {text[-tail_len:]}"
    else:
        content_for_llm = text

    try:
        _, get_last_used_model = _get_router_llm_callable()
        chain = _get_or_build_chain()
        result = chain.invoke({
            "title": (title or "")[:120],
            "content": content_for_llm,
        })
        if isinstance(result, dict) and result.get("summary_facts"):
            keywords = result.get("keywords")
            if not isinstance(keywords, list) or not keywords:
                keywords = default_res["keywords"]
            return {
                "summary_facts": str(result.get("summary_facts")).strip(),
                "author_opinion": str(
                    result.get("author_opinion") or ""
                ).strip(),
                "stance_type": str(
                    result.get("stance_type") or "중립"
                ).strip(),
                "keywords": [
                    str(k).strip() for k in keywords if str(k).strip()
                ][:5],
                "model_used": get_last_used_model() or "llm_router",
            }
    except Exception as e:
        print(
            f"  [!] LangChain 체인 상세 에러: {type(e).__name__}: {e}",
            file=sys.stderr,
        )

    return default_res


def _compose_raw_content(
    rss_description: str, scraped_content: str, fallback_title: str
) -> str:
    desc = (rss_description or "").strip()
    body = (scraped_content or "").strip()
    if body and desc:
        probe = re.sub(r"\.{2,}$|…$", "", desc).strip()
        if probe and probe[:40] in body:
            return body
        return f"[RSS 요약] {desc}\n\n[본문]\n{body}"
    return body or desc or fallback_title


def _build_fallback_url(source_name: str, title: str, link: str) -> str:
    digest = hashlib.sha256(
        f"{source_name}|{title}|{link}".encode("utf-8")
    ).hexdigest()[:16]
    return f"rss://{source_name}/{digest}"


def _build_article_record(
    item: Dict[str, Any],
    scraped: Dict[str, Any],
    llm_result: Dict[str, Any],
    category: str,
    source_name: str,
    feed_url: str,
) -> Dict[str, Any]:
    title = item["title"]
    link = item["link"]
    rss_summary = item["description"]
    raw_content = _compose_raw_content(
        rss_summary, scraped.get("raw_content", ""), title
    )
    author_name = item["author"] or scraped.get("author") or "기자 미상"
    final_url = (
        scraped.get("final_url")
        or link
        or _build_fallback_url(source_name, title, link)
    )

    return {
        "title": title,
        "summary_facts": llm_result.get("summary_facts")
        or rss_summary
        or title,
        "author_opinion": llm_result.get("author_opinion") or "",
        "stance_type": llm_result.get("stance_type") or "중립",
        "category": category,
        "keywords": llm_result.get("keywords") or [category],
        "source": source_name,
        "url": final_url,
        "author_name": author_name,
        "published_at": item["published_at"],
        "thumbnail_url": scraped.get("thumbnail") or "",
        "raw_content": raw_content,
        "content_hash": (
            generate_content_hash(raw_content) if raw_content else None
        ),
        "model_version": llm_result.get("model_used") or "llm_router",
        "metadata": {
            "collector": "rss_xml_bs4_trafilatura_langchain",
            "rss_feed_url": feed_url,
            "original_link": link,
            "pub_date_raw": item.get("pub_date_raw", ""),
            "rss_description": rss_summary,
            "scraped_success": bool(scraped.get("raw_content")),
        },
    }


def crawl_and_save_rss(
    rss_urls: Union[str, List[str]],
    category: str,
    source_name: str,
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: str = DEFAULT_SQLITE_PATH,
    on_item_progress: Optional[Callable[[int, int, int, str], None]] = None,
) -> Dict[str, Any]:
    """RSS URL들을 수집·분석해 저장하고 수집 상세 결과를 dict로 반환합니다."""
    mode = _resolve_storage_mode(storage_mode)
    urls = [rss_urls] if isinstance(rss_urls, str) else list(rss_urls)
    saved_count = 0
    backup_count = 0
    skipped_count = 0
    saved_articles: List[Dict[str, Any]] = []

    for feed_url in urls:
        if not feed_url:
            continue
        print(
            f"\n[{source_name}] RSS 수집 시작 ({mode}): {feed_url}",
            file=sys.stderr,
        )
        all_items = parse_rss_items(feed_url)
        items = (
            all_items[:limit]
            if (limit is not None and limit > 0)
            else all_items
        )
        print(
            f"  └─ 발견된 <item> 수: {len(all_items)}건 / 처리 대상:"
            f" {len(items)}건",
            file=sys.stderr,
        )

        existing_urls = _fetch_existing_urls_by_mode(
            [it.get("link", "") for it in items],
            mode=mode,
            sqlite_path=sqlite_path,
        )
        seen_in_feed = set()

        for idx, item in enumerate(items, start=1):
            if on_item_progress:
                on_item_progress(idx, len(items), saved_count, item.get("title") or "")

            link = (item.get("link") or "").strip()
            if link and (link in existing_urls or link in seen_in_feed):
                skipped_count += 1
                continue
            if link:
                seen_in_feed.add(link)

            scraped = (
                fetch_article_details(link)
                if link
                else {
                    "raw_content": "",
                    "author": "",
                    "thumbnail": "",
                    "final_url": "",
                }
            )
            final_url = (scraped.get("final_url") or "").strip()
            if (
                final_url
                and final_url != link
                and (final_url in existing_urls or final_url in seen_in_feed)
            ):
                skipped_count += 1
                continue
            if final_url:
                seen_in_feed.add(final_url)

            raw_content = _compose_raw_content(
                item["description"],
                scraped.get("raw_content", ""),
                item["title"],
            )
            llm_result = analyze_article_with_llm(
                item["title"], raw_content, category=category
            )
            article_data = _build_article_record(
                item, scraped, llm_result, category, source_name, feed_url
            )

            try:
                _persist_article_by_mode(
                    article_data, mode=mode, sqlite_path=sqlite_path
                )
                saved_count += 1
                if on_item_progress:
                    on_item_progress(idx, len(items), saved_count, article_data["title"])
                saved_articles.append({
                    "title": article_data["title"],
                    "url": article_data["url"],
                    "source": article_data["source"],
                    "category": article_data["category"],
                    "summary_facts": article_data["summary_facts"],
                    "author_opinion": article_data["author_opinion"],
                    "stance_type": article_data["stance_type"],
                    "keywords": article_data["keywords"],
                    "published_at": (
                        article_data["published_at"].isoformat()
                        if isinstance(article_data["published_at"], datetime)
                        else str(article_data["published_at"])
                    ),
                })
            except Exception as e:
                print(
        f"  [!] 저장 오류 발생, 백업 로그에 기록합니다: {e}",
        file=sys.stderr,
    )
                traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
                _append_backup_record(article_data)
                backup_count += 1

    return {
        "source_name": source_name,
        "category": category,
        "storage_mode": mode,
        "saved_count": saved_count,
        "skipped_count": skipped_count,
        "backup_count": backup_count,
        "articles": saved_articles,
    }


def crawl_multiple_rss_sources(
    sources_config: List[Dict[str, Any]],
    limit: Optional[int] = None,
    storage_mode: Optional[str] = None,
    sqlite_path: str = DEFAULT_SQLITE_PATH,
    on_progress: Optional[Callable[[str], None]] = None,
    on_item_progress: Optional[Callable[[int, str, str, int, int, int], None]] = None,
) -> Dict[str, Any]:
    grand_total = 0
    total_skipped = 0
    total_backup = 0
    per_source: List[Dict[str, Any]] = []
    all_saved_articles: List[Dict[str, Any]] = []
    total_sources = len(sources_config)

    for idx, cfg in enumerate(sources_config, start=1):
        source_name = cfg["source_name"]
        category = cfg.get("category", "종합")
        if on_progress:
            on_progress(
                f"{source_name}/{category} 수집 중 ({idx}/{total_sources})"
            )

        effective_limit = (
            cfg.get("limit") if cfg.get("limit") is not None else limit
        )
        effective_mode = cfg.get("storage_mode") or storage_mode
        effective_sqlite = cfg.get("sqlite_path") or sqlite_path
        def _item_cb(item_idx: int, item_total: int, source_saved: int, title: str) -> None:
            if on_item_progress:
                on_item_progress(idx, source_name, category, item_idx, item_total, source_saved)

        res = crawl_and_save_rss(
            rss_urls=cfg["rss_urls"],
            category=category,
            source_name=source_name,
            limit=effective_limit,
            storage_mode=effective_mode,
            sqlite_path=effective_sqlite,
            on_item_progress=_item_cb,
        )
        grand_total += int(res.get("saved_count") or 0)
        total_skipped += int(res.get("skipped_count") or 0)
        total_backup += int(res.get("backup_count") or 0)
        all_saved_articles.extend(res.get("articles") or [])
        per_source.append({
            "source_name": source_name,
            "category": category,
            "storage_mode": res.get("storage_mode"),
            "saved_count": res.get("saved_count", 0),
            "skipped_count": res.get("skipped_count", 0),
            "backup_count": res.get("backup_count", 0),
        })

    return {
        "saved_total": grand_total,
        "skipped_total": total_skipped,
        "backup_total": total_backup,
        "sources": per_source,
        "articles": all_saved_articles,
    }


def _append_backup_record(record: Dict[str, Any]) -> None:
    try:
        backup_dir = PROJECT_ROOT / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / "failed_db_inserts.jsonl"
        safe_record = {
            k: (v.isoformat() if isinstance(v, datetime) else v)
            for k, v in record.items()
        }
        with open(backup_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(safe_record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"  [!] 백업 파일 기록 실패: {e}", file=sys.stderr)