import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from QUIZ.storage.quiz_json_dbms import QuizProjectDBMS, sanitize_topic_filename

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_PROJECT_DIR = Path(os.getenv("QUIZ_PROJECT_DIR") or (_ROOT_DIR / "PROJECT"))


def _resolve_project_dir(project_dir: Optional[str] = None) -> Path:
    base = Path(project_dir) if project_dir else _DEFAULT_PROJECT_DIR
    base.mkdir(parents=True, exist_ok=True)
    return base


def _load_json_records(file_path: Path) -> Tuple[List[Dict[str, Any]], str]:
    """
    실제 PROJECT/<주제>.json 구조(최상위 dict의 'records' 배열)를 우선 지원합니다.
    container_mode: 'records_dict' | 'quizzes_dict' | 'list' | 'single_dict'
    """
    with open(file_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        if isinstance(raw.get("records"), list):
            return [x for x in raw["records"] if isinstance(x, dict)], "records_dict"
        if isinstance(raw.get("quizzes"), list):
            return [x for x in raw["quizzes"] if isinstance(x, dict)], "quizzes_dict"
        if "quiz_id" in raw or "questions" in raw:
            return [raw], "single_dict"
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)], "list"
    return [], "records_dict"


def _save_json_records(
    file_path: Path,
    records: List[Dict[str, Any]],
    container_mode: str = "records_dict",
    original_raw: Optional[Dict[str, Any]] = None,
) -> None:
    tmp_path = file_path.with_suffix(".json.tmp")
    if container_mode == "records_dict":
        payload = dict(original_raw or {})
        payload["records"] = records
    elif container_mode == "quizzes_dict":
        payload = dict(original_raw or {})
        payload["quizzes"] = records
    elif container_mode == "single_dict" and len(records) == 1:
        payload = records[0]
    else:
        payload = records

    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(str(tmp_path), str(file_path))


def _sync_index_after_delete(base_dir: Path, deleted_ids: List[str], dry_run: bool) -> None:
    """삭제된 quiz_id가 있으면 PROJECT/_index.json의 quizzes 및 threads 항목도 정리합니다."""
    if dry_run or not deleted_ids:
        return
    index_path = base_dir / "_index.json"
    if not index_path.is_file():
        return

    with open(index_path, "r", encoding="utf-8") as f:
        idx_data = json.load(f)
    if not isinstance(idx_data, dict):
        return

    deleted_set = {str(qid).strip() for qid in deleted_ids if str(qid).strip()}
    quizzes_map = idx_data.get("quizzes")
    if isinstance(quizzes_map, dict):
        for qid in list(quizzes_map.keys()):
            if qid in deleted_set:
                quizzes_map.pop(qid, None)

    threads_map = idx_data.get("threads")
    if isinstance(threads_map, dict):
        for ts_key, meta in list(threads_map.items()):
            if isinstance(meta, dict) and str(meta.get("quiz_id") or "") in deleted_set:
                threads_map.pop(ts_key, None)

    tmp_path = index_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(idx_data, f, ensure_ascii=False, indent=2)
    os.replace(str(tmp_path), str(index_path))


def _iter_project_files(project_dir: Path, topic: Optional[str] = None) -> List[Path]:
    all_json = sorted(
        p for p in project_dir.glob("*.json")
        if p.name != "_index.json"
        and not p.name.startswith("bundle_")
        and not p.name.endswith(".tmp")
    )
    if not topic or not topic.strip():
        return all_json

    t_clean = topic.strip().lower()
    sanitized = sanitize_topic_filename(topic.strip()).lower()
    matched: List[Path] = []
    for p in all_json:
        stem_low = p.stem.lower()
        if stem_low == t_clean or stem_low == sanitized or t_clean in stem_low or stem_low in t_clean:
            matched.append(p)
    return matched or all_json


def _extract_by_path(data: Any, field_path: str) -> Any:
    """'questions[0].choices', 'questions[0].answer', 'langsmith.project_name' 경로로 값을 추출합니다."""
    cur = data
    for tok in re.split(r"\.", (field_path or "").strip()):
        if not tok:
            continue
        m = re.match(r"^([^\[\]]+)\[(\d+)\]$", tok)
        if m:
            key_name, idx_str = m.group(1), m.group(2)
            if isinstance(cur, dict):
                cur = cur.get(key_name)
            if isinstance(cur, list) and int(idx_str) < len(cur):
                cur = cur[int(idx_str)]
            else:
                return None
        elif tok.isdigit() and isinstance(cur, list):
            idx = int(tok)
            cur = cur[idx] if 0 <= idx < len(cur) else None
        elif isinstance(cur, dict):
            cur = cur.get(tok)
        else:
            return None
    return cur


def query_project_quizzes(
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    question_type: Optional[str] = None,
    keyword_in_text: Optional[str] = None,
    include_full_record: bool = False,
    limit: int = 20,
    project_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """PROJECT/ 폴더의 퀴즈 JSON(records 배열)에서 조건에 맞는 항목을 조회합니다."""
    base_dir = _resolve_project_dir(project_dir)
    dbms = QuizProjectDBMS(base_dir=str(base_dir))
    topic_summaries = dbms.list_topics()

    files = _iter_project_files(base_dir, topic=topic)
    kw_low = (keyword_in_text or "").strip().lower()
    qtype_low = (question_type or "").strip().lower()
    qid_clean = (quiz_id or "").strip()
    max_n = max(1, int(limit or 20))

    matched_items: List[Dict[str, Any]] = []
    for fp in files:
        recs, _ = _load_json_records(fp)
        for rec in recs:
            rec_id = str(rec.get("quiz_id") or "")
            rec_topic = str(rec.get("topic") or fp.stem)
            rec_type = str(rec.get("question_type") or "")

            if qid_clean and rec_id != qid_clean:
                continue
            if topic and topic.strip():
                t_low = topic.strip().lower()
                if t_low not in rec_topic.lower() and t_low not in fp.stem.lower():
                    continue
            if qtype_low and qtype_low not in rec_type.lower():
                continue
            if kw_low and kw_low not in json.dumps(rec, ensure_ascii=False).lower():
                continue

            q0 = (rec.get("questions") or [{}])[0] if isinstance(rec.get("questions"), list) else {}
            row: Dict[str, Any] = {
                "file": fp.name,
                "quiz_id": rec_id,
                "topic": rec_topic,
                "title": rec.get("title") or "",
                "question_type": rec_type,
                "is_essay": bool(rec.get("is_essay")),
                "stem_preview": str(q0.get("stem") or "")[:120],
                "choices_count": len(q0.get("choices") or []),
            }
            if include_full_record:
                row["record"] = rec
            matched_items.append(row)

            if len(matched_items) >= max_n:
                break
        if len(matched_items) >= max_n:
            break

    return {
        "project_dir": str(base_dir),
        "topics": topic_summaries,
        "matched_count": len(matched_items),
        "items": matched_items,
    }


def delete_project_quizzes(
    quiz_id: Optional[str] = None,
    topic: Optional[str] = None,
    delete_entire_topic_file: bool = False,
    dry_run: bool = False,
    delete_all: bool = False,
    project_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """PROJECT/ 폴더의 records에서 quiz_id 또는 topic(또는 delete_all) 기준으로 항목/파일을 삭제하고 _index.json을 동기화합니다."""
    base_dir = _resolve_project_dir(project_dir)
    qid_clean = (quiz_id or "").strip()
    topic_clean = (topic or "").strip()

    if not qid_clean and not topic_clean and not delete_all:
        return {
            "deleted_count": 0,
            "deleted_files": [],
            "dry_run": dry_run,
            "error": "오작동 방지를 위해 quiz_id, topic 또는 delete_all 중 하나를 지정해야 합니다.",
        }

    files = _iter_project_files(base_dir, topic=topic_clean if topic_clean else None)
    deleted_count = 0
    deleted_files: List[str] = []
    deleted_ids: List[str] = []

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            raw_obj = json.load(f)
        recs, mode = _load_json_records(fp)

        if delete_all or (delete_entire_topic_file and topic_clean and not qid_clean):
            rec_topic = str((recs[0].get("topic") if recs else fp.stem) or fp.stem)
            if delete_all or (
                topic_clean.lower() in rec_topic.lower()
                or topic_clean.lower() in fp.stem.lower()
            ):
                deleted_count += len(recs)
                deleted_files.append(fp.name)
                deleted_ids.extend(str(r.get("quiz_id") or "") for r in recs)
                if not dry_run:
                    fp.unlink(missing_ok=True)
            continue

        kept: List[Dict[str, Any]] = []
        removed_in_file = 0
        for rec in recs:
            rec_id = str(rec.get("quiz_id") or "")
            rec_topic = str(rec.get("topic") or fp.stem)

            match_id = bool(qid_clean and rec_id == qid_clean)
            match_topic = bool(
                not qid_clean
                and topic_clean
                and (
                    topic_clean.lower() in rec_topic.lower()
                    or topic_clean.lower() in fp.stem.lower()
                )
            )

            if match_id or match_topic:
                removed_in_file += 1
                deleted_ids.append(rec_id)
            else:
                kept.append(rec)

        if removed_in_file > 0:
            deleted_count += removed_in_file
            if not dry_run:
                if len(kept) == 0:
                    fp.unlink(missing_ok=True)
                    deleted_files.append(fp.name)
                else:
                    _save_json_records(
                        fp,
                        kept,
                        container_mode=mode,
                        original_raw=raw_obj if isinstance(raw_obj, dict) else None,
                    )

    _sync_index_after_delete(base_dir, deleted_ids=deleted_ids, dry_run=dry_run)

    return {
        "deleted_count": deleted_count,
        "deleted_ids": deleted_ids,
        "deleted_files": deleted_files,
        "dry_run": dry_run,
    }

from datetime import datetime

def extract_project_quiz_values(
    fields: Optional[List[str]] = None,
    topic: Optional[str] = None,
    quiz_id: Optional[str] = None,
    limit: int = 100,
    save_to_file: bool = True,
    output_path: Optional[str] = None,
    project_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    PROJECT/ 퀴즈 JSON의 records에서 조건에 맞는 전체 JSON 레코드(또는 지정 필드)를 추출하고
    재사용 가능한 .json 파일로 저장합니다.
    """
    base_dir = _resolve_project_dir(project_dir)
    req_fields = [str(f).strip() for f in (fields or []) if str(f).strip()]
    extract_full = len(req_fields) == 0

    files = _iter_project_files(base_dir, topic=topic)
    qid_clean = (quiz_id or "").strip()
    max_n = max(1, int(limit or 100))

    full_records: List[Dict[str, Any]] = []
    extracted_rows: List[Dict[str, Any]] = []

    for fp in files:
        recs, _ = _load_json_records(fp)
        for rec in recs:
            rec_id = str(rec.get("quiz_id") or "")
            rec_topic = str(rec.get("topic") or fp.stem)
            if qid_clean and rec_id != qid_clean:
                continue
            if topic and topic.strip():
                t_low = topic.strip().lower()
                if t_low not in rec_topic.lower() and t_low not in fp.stem.lower():
                    continue

            full_records.append(rec)
            if extract_full:
                extracted_rows.append(rec)
            else:
                row: Dict[str, Any] = {"_file": fp.name}
                for fpath in req_fields:
                    row[fpath] = _extract_by_path(rec, fpath)
                extracted_rows.append(row)

            if len(full_records) >= max_n:
                break
        if len(full_records) >= max_n:
            break

    saved_file_path: Optional[str] = None
    if save_to_file:
        if output_path and output_path.strip():
            out_fp = Path(output_path.strip())
            if not out_fp.is_absolute():
                out_fp = base_dir / out_fp
        else:
            tag = sanitize_topic_filename(topic.strip()) if (topic and topic.strip()) else "all"
            if qid_clean:
                tag = f"{tag}_{qid_clean}"
            ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_fp = base_dir / f"bundle_extract_{tag}_{ts_str}.json"

        out_fp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "topic": topic.strip() if (topic and topic.strip()) else "all",
            "extracted_at": datetime.now().isoformat(),
            "count": len(full_records),
            "records": full_records,
        }
        tmp_fp = out_fp.with_suffix(".json.tmp")
        with open(tmp_fp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(str(tmp_fp), str(out_fp))
        saved_file_path = str(out_fp)

    return {
        "mode": "full_json" if extract_full else "selected_fields",
        "fields": req_fields,
        "count": len(full_records),
        "saved_file_path": saved_file_path,
        "records": full_records,
        "rows": extracted_rows,
    }