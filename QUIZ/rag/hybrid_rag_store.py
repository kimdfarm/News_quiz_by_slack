from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_EMBED_DIM = int(os.getenv("QUIZ_RAG_EMBED_DIM") or 384)
_DEFAULT_MODEL_NAME = os.getenv("QUIZ_RAG_EMBED_MODEL") or "paraphrase-multilingual-MiniLM-L12-v2"
_ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_COOKIE_RAG_FAISS_DIR = os.getenv(
    "QUIZ_RAG_FAISS_DIR",
    str(_ROOT_DIR / "cookie" / "faiss_quiz_rag"),
)
# 기존 코드 호환용 별칭
DEFAULT_COOKIE_RAG_SQLITE_PATH = DEFAULT_COOKIE_RAG_FAISS_DIR

_cached_embedder: Optional[Callable[[List[str]], List[List[float]]]] = None


def _get_default_embedder() -> Callable[[List[str]], List[List[float]]]:
    """SentenceTransformer가 있으면 다국어 임베딩을 사용하고, 없으면 경량 해시 벡터로 폴백합니다[cite: 17]."""
    global _cached_embedder
    if _cached_embedder is not None:
        return _cached_embedder

    try:
        from sentence_transformers import SentenceTransformer

        device = "cpu" if os.getenv("CUDA_VISIBLE_DEVICES", "") == "" else None
        model = (
            SentenceTransformer(_DEFAULT_MODEL_NAME, device=device)
            if device
            else SentenceTransformer(_DEFAULT_MODEL_NAME)
        )

        def _encode(texts: List[str]) -> List[List[float]]:
            vecs = model.encode(texts, normalize_embeddings=True)
            return [v.tolist() for v in vecs]

        _cached_embedder = _encode
        return _cached_embedder
    except Exception:

        def _hash_encode(texts: List[str]) -> List[List[float]]:
            out: List[List[float]] = []
            for t in texts:
                vec = [0.0] * _EMBED_DIM
                tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", (t or "").lower())
                for tok in tokens:
                    h = int(
                        hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(),
                        16,
                    )
                    idx = h % _EMBED_DIM
                    sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                    vec[idx] += sign
                norm = sum(x * x for x in vec) ** 0.5 or 1.0
                out.append([x / norm for x in vec])
            return out

        _cached_embedder = _hash_encode
        return _cached_embedder


def _article_doc_key(article: Dict[str, Any]) -> str:
    raw = (
        article.get("doc_key")
        or article.get("url")
        or f"{article.get('title') or ''}|{article.get('pub_dt') or ''}"
    )
    return hashlib.sha256(str(raw).strip().encode("utf-8")).hexdigest()[:32]


def _article_to_embed_text(article: Dict[str, Any]) -> str:
    parts = [
        str(article.get("category") or article.get("category_name") or ""),
        str(article.get("title") or article.get("issue_title") or ""),
        str(
            article.get("facts")
            or article.get("summary")
            or article.get("content")
            or ""
        ),
        str(article.get("opinion") or ""),
    ]
    return "\n".join(p.strip() for p in parts if p and p.strip())[:2000]


def _vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _normalize_matrix(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat.astype(np.float32)
    arr = mat.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def normalize_storage_mode(storage_mode: Optional[str]) -> str:
    """입력받은 저장소 모드를 'sqlite'(로컬 FAISS) 또는 'postgres'로 정규화합니다[cite: 17]."""
    mode = (storage_mode or os.getenv("QUIZ_RAG_STORAGE_MODE") or "sqlite").strip().lower()
    if mode in ("postgres", "postgresql", "pg", "neon", "supabase"):
        return "postgres"
    return "sqlite"


def decide_index_sync_timing_with_llm(
    keyword: Optional[str],
    user_text: str,
    storage_mode: str,
    indexed_count: int,
    pending_articles: List[Dict[str, Any]],
    llm_call_fn: Callable[[str, int], Optional[str]],
) -> Dict[str, Any]:
    """새 기사/문서 증분 갱신을 지금 수행할지, 생략할지, 별도 동기화로 돌릴지 LLM이 판단합니다[cite: 17]."""
    pending_cnt = len(pending_articles)
    if pending_cnt == 0:
        return {"action": "skip_up_to_date", "reason": "미색인 신규 데이터가 없습니다."}

    sample_titles = [
        str(a.get("title") or a.get("issue_title") or "")[:60]
        for a in pending_articles[:5]
    ]
    prompt = (
        "당신은 하이브리드 RAG(벡터+키워드) 인덱스 갱신 스케줄러입니다. JSON만 출력하세요.\n"
        '출력 형식: {"action": "incremental_now | skip_up_to_date | defer_sync", "reason": "짧은 이유"}\n'
        "규칙:\n"
        "- incremental_now: 미색인 신규 데이터가 적정량(1~50건)이고 현재 요청 주제 반영에 유리할 때\n"
        "- defer_sync: 미색인 신규 데이터가 대량(50건 초과)이라 실시간 퀴즈 응답을 지연시키지 않고 별도 동기화로 넘길 때\n"
        "- skip_up_to_date: 기존 색인 데이터만으로 충분하거나 지금 갱신이 불필요할 때\n\n"
        f"백엔드: {normalize_storage_mode(storage_mode)} | 기존 색인 수: {indexed_count} | 미색인 신규 수: {pending_cnt}\n"
        f"요청 키워드: {keyword or '전체'} | 사용자 요청: {user_text[:100]}\n"
        f"신규 데이터 샘플: {json.dumps(sample_titles, ensure_ascii=False)}"
    )
    raw = llm_call_fn(prompt, 120) or ""
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        action = str((parsed or {}).get("action") or "").strip()
        if action in ("incremental_now", "skip_up_to_date", "defer_sync"):
            return {"action": action, "reason": str((parsed or {}).get("reason") or "")}
    except Exception:
        pass

    if pending_cnt > 50:
        return {"action": "defer_sync", "reason": "미색인 데이터가 많아 별도 동기화로 분리"}
    return {"action": "incremental_now", "reason": "소량 신규 데이터를 즉시 증분 색인"}


class PostgresHybridRAGStore:
    """PostgreSQL(pgvector) 기반 하이브리드 RAG 스토어[cite: 17]."""

    def __init__(
        self,
        dsn: Optional[str] = None,
        table_name: str = "rag_quiz_documents",
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
        fetch_pending_fn: Optional[
            Callable[[Any, Set[str], int], List[Dict[str, Any]]]
        ] = None,
    ) -> None:
        self.dsn = (
            dsn
            or os.getenv("DATABASE_URL")
            or os.getenv("NEON_DATABASE_URL")
            or os.getenv("POSTGRES_URL")
        )
        self.table_name = re.sub(r"[^a-zA-Z0-9_]", "", table_name) or "rag_quiz_documents"
        self.embed_fn = embed_fn or _get_default_embedder()
        self._fetch_pending_fn = fetch_pending_fn
        self._embed_dim: int = _EMBED_DIM

    def _connect(self) -> Any:
        if not self.dsn:
            raise RuntimeError("PostgreSQL 연결 문자열(DATABASE_URL 등)이 설정되지 않았습니다.")
        import psycopg2

        return psycopg2.connect(self.dsn)

    def set_pending_fetcher(
        self,
        fetch_pending_fn: Callable[[Any, Set[str], int], List[Dict[str, Any]]],
    ) -> None:
        """외부 DB 테이블이나 소스에서 미색인 문서를 조회할 커스텀 함수를 등록합니다[cite: 17]."""
        self._fetch_pending_fn = fetch_pending_fn

    @staticmethod
    def _build_source_key(row: Dict[str, Any]) -> str:
        if row.get("_source_key"):
            return str(row["_source_key"])
        if row.get("perspective_id") is not None:
            return f"perspective:{row['perspective_id']}"
        return _article_doc_key(row)

    def ensure_schema(self, conn: Optional[Any] = None) -> None:
        own_conn = conn is None
        active_conn = conn or self._connect()
        try:
            with active_conn.cursor() as cur:
                try:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                except Exception:
                    pass
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        source_key TEXT PRIMARY KEY,
                        source TEXT,
                        category TEXT,
                        title TEXT,
                        facts TEXT,
                        opinion TEXT,
                        summary TEXT,
                        url TEXT,
                        pub_dt TEXT,
                        embedding vector({self._embed_dim})
                    )
                    """
                )
            if own_conn:
                active_conn.commit()
        finally:
            if own_conn:
                active_conn.close()

    def get_status_and_pending(
        self,
        max_fetch: int = 500,
        fetch_pending_fn: Optional[
            Callable[[Any, Set[str], int], List[Dict[str, Any]]]
        ] = None,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """색인 현황과 아직 색인되지 않은 문서 목록을 반환합니다[cite: 17]."""
        from psycopg2.extras import RealDictCursor

        own_conn = conn is None
        active_conn = conn or self._connect()
        try:
            self.ensure_schema(active_conn)
            with active_conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(f"SELECT source_key FROM {self.table_name}")
                indexed_keys: Set[str] = {
                    r["source_key"] for r in cur.fetchall() if r.get("source_key")
                }

                active_fetcher = fetch_pending_fn or self._fetch_pending_fn
                if callable(active_fetcher):
                    raw_rows = active_fetcher(active_conn, indexed_keys, max_fetch) or []
                else:
                    cur.execute("SELECT to_regclass('public.news_perspectives') AS tbl")
                    has_news_tbl = bool((cur.fetchone() or {}).get("tbl"))
                    if not has_news_tbl:
                        raw_rows = []
                    else:
                        cur.execute(
                            """
                            SELECT
                                np.perspective_id,
                                ni.title AS title,
                                c.name AS category,
                                s.name AS source,
                                np.article_url AS url,
                                np.published_at AS pub_dt,
                                np.facts,
                                np.opinion,
                                np.summary
                            FROM news_perspectives np
                            JOIN news_issues ni ON np.issue_id = ni.issue_id
                            LEFT JOIN categories c ON ni.category_id = c.category_id
                            LEFT JOIN sources s ON np.source_id = s.source_id
                            ORDER BY np.perspective_id DESC
                            LIMIT %s
                            """,
                            (max_fetch,),
                        )
                        raw_rows = cur.fetchall()

            pending_rows: List[Dict[str, Any]] = []
            for row in raw_rows:
                r = dict(row)
                skey = self._build_source_key(r)
                if skey not in indexed_keys:
                    r["_source_key"] = skey
                    r.setdefault("doc_key", skey)
                    pending_rows.append(r)

            if own_conn:
                active_conn.commit()

            return {
                "total_source_rows": len(raw_rows),
                "indexed_count": len(indexed_keys),
                "pending_count": len(pending_rows),
                "pending_rows": pending_rows,
            }
        finally:
            if own_conn:
                active_conn.close()

    def upsert_articles(
        self,
        articles: List[Dict[str, Any]],
        conn: Optional[Any] = None,
    ) -> int:
        if not articles or not self.embed_fn:
            return 0
        own_conn = conn is None
        active_conn = conn or self._connect()
        try:
            self.ensure_schema(active_conn)
            texts = [_article_to_embed_text(a) for a in articles]
            vecs = _normalize_matrix(np.asarray(self.embed_fn(texts), dtype=np.float32))
            count = 0
            with active_conn.cursor() as cur:
                for art, vec in zip(articles, vecs):
                    skey = self._build_source_key(art)
                    facts_val = str(
                        art.get("facts")
                        or art.get("summary")
                        or art.get("content")
                        or ""
                    )
                    summary_val = str(art.get("summary") or facts_val[:500])
                    cur.execute(
                        f"""
                        INSERT INTO {self.table_name} (
                            source_key, source, category, title, facts, opinion, summary, url, pub_dt, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (source_key) DO UPDATE SET
                            source = EXCLUDED.source,
                            category = EXCLUDED.category,
                            title = EXCLUDED.title,
                            facts = EXCLUDED.facts,
                            opinion = EXCLUDED.opinion,
                            summary = EXCLUDED.summary,
                            url = EXCLUDED.url,
                            pub_dt = EXCLUDED.pub_dt,
                            embedding = EXCLUDED.embedding
                        """,
                        (
                            skey,
                            str(art.get("source") or art.get("press") or "자료"),
                            str(art.get("category") or "일반"),
                            str(art.get("title") or art.get("issue_title") or ""),
                            facts_val,
                            str(art.get("opinion") or ""),
                            summary_val,
                            str(art.get("url") or ""),
                            str(art.get("pub_dt") or ""),
                            _vector_literal(vec.tolist()),
                        ),
                    )
                    count += 1
            if own_conn:
                active_conn.commit()
            return count
        finally:
            if own_conn:
                active_conn.close()

    def hybrid_search(
        self,
        query_text: str,
        keyword: Optional[str],
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        if not self.embed_fn:
            return []
        from psycopg2.extras import RealDictCursor

        q_str = f"{keyword or ''} {query_text or ''}".strip() or "핵심 쟁점"
        q_vec = _normalize_matrix(np.asarray(self.embed_fn([q_str]), dtype=np.float32))[0]
        vec_lit = _vector_literal(q_vec.tolist())

        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT
                    source_key AS doc_key,
                    source,
                    category,
                    title,
                    facts,
                    opinion,
                    summary,
                    url,
                    pub_dt,
                    GREATEST(0.0, LEAST(1.0, (1.0 - (embedding <=> %s::vector)))) AS vec_score
                FROM {self.table_name}
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_lit, vec_lit, max(top_k * 3, 20)),
            )
            rows = [dict(r) for r in cur.fetchall()]

        terms = list(
            dict.fromkeys(re.findall(r"[가-힣A-Za-z0-9]{2,}", q_str.lower()))
        )[:8]
        for r in rows:
            v_score = float(r.pop("vec_score", 0.0) or 0.0)
            if terms:
                haystack = " ".join(
                    [
                        str(r.get("category") or ""),
                        str(r.get("title") or ""),
                        str(r.get("facts") or ""),
                        str(r.get("opinion") or ""),
                        str(r.get("summary") or ""),
                    ]
                ).lower()
                kw_score = sum(1 for t in terms if t in haystack) / len(terms)
            else:
                kw_score = 0.0
            r["rag_score"] = round(v_score * 0.72 + kw_score * 0.28, 4)

        rows.sort(key=lambda x: x["rag_score"], reverse=True)
        return rows[:top_k]

    def search(
        self,
        query_text: str,
        keyword: Optional[str] = None,
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        return self.hybrid_search(query_text=query_text, keyword=keyword, top_k=top_k)


class FAISSHybridRAGStore:
    """로컬 파일 기반 FAISS 벡터 + 키워드 하이브리드 스토어(sqlite 모드 기본)[cite: 17]."""

    _io_lock = threading.RLock()

    def __init__(
        self,
        index_dir: str = DEFAULT_COOKIE_RAG_FAISS_DIR,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.index_dir = Path(index_dir or DEFAULT_COOKIE_RAG_FAISS_DIR)
        self.embed_fn = embed_fn or _get_default_embedder()
        self.index_path = self.index_dir / "quiz_rag.index"
        self.meta_path = self.index_dir / "quiz_rag_meta.pkl"
        self._faiss_available = self._check_faiss()

    @staticmethod
    def _check_faiss() -> bool:
        try:
            import faiss  # noqa: F401

            return True
        except Exception:
            return False

    def _new_empty_index(self, dim: int) -> Any:
        if not self._faiss_available:
            return None
        import faiss

        return faiss.IndexFlatIP(dim)

    def _load_state(self) -> Tuple[Any, List[Dict[str, Any]], np.ndarray]:
        docs: List[Dict[str, Any]] = []
        mat = np.zeros((0, _EMBED_DIM), dtype=np.float32)

        if self.meta_path.is_file():
            try:
                with open(self.meta_path, "rb") as f:
                    payload = pickle.load(f)
                if isinstance(payload, dict):
                    raw_docs = payload.get("docs") or []
                    raw_vecs = payload.get("vectors")
                    if isinstance(raw_docs, list):
                        docs = [d for d in raw_docs if isinstance(d, dict)]
                    if raw_vecs is not None:
                        arr = np.asarray(raw_vecs, dtype=np.float32)
                        if arr.ndim == 2 and arr.shape[1] > 0:
                            mat = _normalize_matrix(arr)
            except Exception as e:
                print(f"[FAISS 메타데이터 로드 실패, 빈 상태로 재시작]: {e}")
                docs = []
                mat = np.zeros((0, _EMBED_DIM), dtype=np.float32)

        if len(docs) != len(mat):
            n = min(len(docs), len(mat))
            docs = docs[:n]
            mat = mat[:n]

        dim = mat.shape[1] if mat.ndim == 2 and mat.shape[1] > 0 else _EMBED_DIM
        faiss_idx = self._new_empty_index(dim)

        if self._faiss_available and faiss_idx is not None:
            loaded_from_disk = False
            if self.index_path.is_file() and len(mat) > 0:
                try:
                    import faiss

                    idx = faiss.read_index(str(self.index_path))
                    if idx.ntotal == len(mat) and idx.d == dim:
                        faiss_idx = idx
                        loaded_from_disk = True
                except Exception:
                    loaded_from_disk = False

            if not loaded_from_disk and len(mat) > 0:
                faiss_idx.add(_normalize_matrix(mat))

        return faiss_idx, docs, mat

    def _save_state(
        self, faiss_idx: Any, docs: List[Dict[str, Any]], mat: np.ndarray
    ) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        norm_mat = (
            _normalize_matrix(mat)
            if len(mat) > 0
            else np.zeros((0, _EMBED_DIM), dtype=np.float32)
        )

        tmp_meta = self.meta_path.with_suffix(".pkl.tmp")
        with open(tmp_meta, "wb") as f:
            pickle.dump({"docs": docs, "vectors": norm_mat}, f)
        os.replace(str(tmp_meta), str(self.meta_path))

        if self._faiss_available and faiss_idx is not None:
            import faiss

            tmp_idx = self.index_dir / "quiz_rag.index.tmp"
            faiss.write_index(faiss_idx, str(tmp_idx))
            os.replace(str(tmp_idx), str(self.index_path))

    def ensure_schema(self) -> None:
        with self._io_lock:
            faiss_idx, docs, mat = self._load_state()
            self._save_state(faiss_idx, docs, mat)

    def get_indexed_keys(self) -> set[str]:
        with self._io_lock:
            _, docs, _ = self._load_state()
            return {
                str(d.get("doc_key") or _article_doc_key(d))
                for d in docs
                if (d.get("doc_key") or _article_doc_key(d))
            }

    def upsert_articles(self, articles: List[Dict[str, Any]]) -> int:
        if not articles or not self.embed_fn:
            return 0
        with self._io_lock:
            faiss_idx, docs, mat = self._load_state()
            key_to_pos: Dict[str, int] = {
                str(d.get("doc_key") or _article_doc_key(d)): i
                for i, d in enumerate(docs)
            }

            to_add_arts: List[Dict[str, Any]] = []
            to_update_pairs: List[Tuple[int, Dict[str, Any]]] = []

            for art in articles:
                dkey = _article_doc_key(art)
                facts_str = str(
                    art.get("facts")
                    or art.get("summary")
                    or art.get("content")
                    or ""
                )
                summary_str = str(art.get("summary") or facts_str[:500])
                record = {
                    "doc_key": dkey,
                    "source": str(art.get("source") or art.get("press") or "자료"),
                    "category": str(art.get("category") or "일반"),
                    "title": str(art.get("title") or art.get("issue_title") or ""),
                    "facts": facts_str,
                    "summary": summary_str,
                    "content": facts_str,
                    "opinion": str(art.get("opinion") or ""),
                    "stance_type": str(art.get("stance_type") or "중립"),
                    "url": str(art.get("url") or ""),
                    "pub_dt": str(art.get("pub_dt") or ""),
                }
                if dkey in key_to_pos:
                    to_update_pairs.append((key_to_pos[dkey], record))
                else:
                    to_add_arts.append(record)

            updated_cnt = 0
            if to_update_pairs:
                upd_texts = [_article_to_embed_text(rec) for _, rec in to_update_pairs]
                upd_vecs = _normalize_matrix(
                    np.asarray(self.embed_fn(upd_texts), dtype=np.float32)
                )
                for (pos, rec), vec in zip(to_update_pairs, upd_vecs):
                    docs[pos] = rec
                    if len(mat) > pos and mat.shape[1] == vec.shape[0]:
                        mat[pos] = vec
                    updated_cnt += 1

            added_cnt = 0
            if to_add_arts:
                add_texts = [_article_to_embed_text(rec) for rec in to_add_arts]
                add_vecs = _normalize_matrix(
                    np.asarray(self.embed_fn(add_texts), dtype=np.float32)
                )
                if len(mat) == 0:
                    mat = add_vecs
                elif mat.shape[1] == add_vecs.shape[1]:
                    mat = np.vstack([mat, add_vecs])
                docs.extend(to_add_arts)
                added_cnt = len(to_add_arts)

            if updated_cnt > 0 or added_cnt > 0:
                dim = mat.shape[1] if len(mat) > 0 else _EMBED_DIM
                new_idx = self._new_empty_index(dim)
                if self._faiss_available and new_idx is not None and len(mat) > 0:
                    new_idx.add(_normalize_matrix(mat))
                self._save_state(new_idx, docs, mat)

            return added_cnt + updated_cnt

    def hybrid_search(
        self,
        query_text: str,
        keyword: Optional[str],
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        if not self.embed_fn:
            return []
        with self._io_lock:
            faiss_idx, docs, mat = self._load_state()
            if not docs or len(mat) == 0:
                return []

            q_str = f"{keyword or ''} {query_text or ''}".strip() or "핵심 쟁점"
            q_vec = _normalize_matrix(
                np.asarray(self.embed_fn([q_str]), dtype=np.float32)
            )
            if q_vec.shape[1] != mat.shape[1]:
                return []

            vec_scores: Dict[int, float] = {}
            k_search = min(len(docs), max(top_k * 3, 20))
            if (
                self._faiss_available
                and faiss_idx is not None
                and faiss_idx.ntotal == len(docs)
            ):
                sims, idxs = faiss_idx.search(q_vec, k_search)
                for pos, sim in zip(idxs[0], sims[0]):
                    if int(pos) >= 0:
                        vec_scores[int(pos)] = max(
                            0.0, min(1.0, (float(sim) + 1.0) * 0.5)
                        )
            else:
                sims_arr = (mat @ q_vec[0].T).reshape(-1)
                top_pos = np.argsort(-sims_arr)[:k_search]
                for pos in top_pos:
                    vec_scores[int(pos)] = max(
                        0.0, min(1.0, (float(sims_arr[int(pos)]) + 1.0) * 0.5)
                    )

            kw_scores: Dict[int, float] = {}
            raw_terms = re.findall(
                r"[가-힣A-Za-z0-9]{2,}", f"{keyword or ''} {query_text or ''}".lower()
            )
            terms = list(dict.fromkeys(raw_terms))[:8]
            if terms:
                for idx, doc in enumerate(docs):
                    haystack = " ".join(
                        [
                            str(doc.get("category") or ""),
                            str(doc.get("title") or ""),
                            str(doc.get("facts") or ""),
                            str(doc.get("opinion") or ""),
                            str(doc.get("summary") or ""),
                        ]
                    ).lower()
                    matched = sum(1 for t in terms if t in haystack)
                    if matched > 0:
                        kw_scores[idx] = matched / len(terms)

            candidate_ids = set(vec_scores.keys()) | set(kw_scores.keys())
            ranked = sorted(
                candidate_ids,
                key=lambda i: vec_scores.get(i, 0.0) * 0.72
                + kw_scores.get(i, 0.0) * 0.28,
                reverse=True,
            )[:top_k]

            results: List[Dict[str, Any]] = []
            for idx in ranked:
                doc = dict(docs[idx])
                doc["rag_score"] = round(
                    vec_scores.get(idx, 0.0) * 0.72 + kw_scores.get(idx, 0.0) * 0.28,
                    4,
                )
                results.append(doc)
            return results

    def search(
        self,
        query_text: str,
        keyword: Optional[str] = None,
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        return self.hybrid_search(query_text=query_text, keyword=keyword, top_k=top_k)


# 기존 코드 호환용 별칭
SQLiteHybridRAGStore = FAISSHybridRAGStore


def get_rag_store(
    storage_mode: str = "sqlite",
    *,
    index_dir: str = DEFAULT_COOKIE_RAG_FAISS_DIR,
    pg_dsn: Optional[str] = None,
    pg_table: str = "rag_quiz_documents",
) -> Any:
    """storage_mode('sqlite' | 'postgres')에 맞춰 RAG 스토어 인스턴스를 반환합니다[cite: 17]."""
    mode = normalize_storage_mode(storage_mode)
    if mode == "postgres":
        return PostgresHybridRAGStore(dsn=pg_dsn, table_name=pg_table)
    return FAISSHybridRAGStore(index_dir=index_dir)


def sync_rag_index_standalone(
    storage_mode: str = "sqlite",
    index_dir: str = DEFAULT_COOKIE_RAG_FAISS_DIR,
    candidate_articles: Optional[List[Dict[str, Any]]] = None,
    sqlite_path: Optional[str] = None,
    pg_dsn: Optional[str] = None,
    pg_table: str = "rag_quiz_documents",
    max_fetch: int = 300,
) -> Dict[str, Any]:
    """선택된 DB 백엔드('sqlite' 또는 'postgres')에 미색인 문서를 동기화합니다[cite: 17]."""
    mode = normalize_storage_mode(storage_mode)
    if mode == "postgres":
        store = PostgresHybridRAGStore(dsn=pg_dsn, table_name=pg_table)
        status = store.get_status_and_pending(max_fetch=max_fetch)
        pending = list(status.get("pending_rows") or [])
        if candidate_articles:
            indexed = {
                str(r.get("source_key") or "")
                for r in (pending or [])
            }
            extra = [
                a
                for a in candidate_articles
                if PostgresHybridRAGStore._build_source_key(a) not in indexed
            ]
            pending.extend(extra)
        added = store.upsert_articles(pending)
        return {
            "backend": f"postgres({store.table_name})",
            "synced_count": added,
        }

    target_dir = sqlite_path or index_dir or DEFAULT_COOKIE_RAG_FAISS_DIR
    store = FAISSHybridRAGStore(index_dir=target_dir)
    store.ensure_schema()
    existing = store.get_indexed_keys()
    pending = [
        a for a in (candidate_articles or []) if _article_doc_key(a) not in existing
    ]
    added = store.upsert_articles(pending)
    backend_label = "faiss+keyword" if store._faiss_available else "numpy-cosine+keyword"
    return {
        "backend": f"sqlite({Path(target_dir).name}:{backend_label})",
        "synced_count": added,
    }