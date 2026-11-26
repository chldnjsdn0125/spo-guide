"""벡터 저장소 (코사인 유사도) — Neon PostgreSQL + pgvector / 메모리 구현.

kind    : "kb"(공공데이터 지식베이스, metadata.category 로 faq/program_facility/law_rule 분리)
          "submissions"(민원·제안 — 게시판·중복 제안 탐지·확신도 kNN·관리자 대시보드)
backend : gemini-<model>-<dim> | local-hash  ← 차원이 다른 벡터가 섞이지 않도록 백엔드별로 저장

ingest 시 local-hash 벡터는 항상 함께 만들어 두므로, 실시간 질의 중 Gemini 가
429/타임아웃이 나도 local 벡터로 즉시 폴백해 시연이 끊기지 않는다.

저장소 선택: DATABASE_URL(또는 POSTGRES_URL)이 있으면 PgStore(Neon), 없으면 MemoryStore.

CLI 디버깅:  python -m app.rag "주차 요금이 얼마예요?" [--category faq] [--kind submissions]
"""
from __future__ import annotations

from collections import defaultdict

import asyncio
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Iterable

from .config import settings
from .llm import LOCAL_BACKEND, OFFLINE, gemini, hash_embed

log = logging.getLogger("spo.rag")
KINDS = ("kb", "submissions")


@dataclass
class Doc:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict[str, Any]
    score: float  # 코사인 유사도 (1 - cosine distance)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = round(self.score, 4)
        return d


@dataclass
class QueryVector:
    backend: str
    vector: list[float]


def _clean_meta(meta: dict) -> dict:
    """None·빈 문자열은 저장하지 않음 (조회 시 .get() 기본값과 동일하게 동작)."""
    return {k: v for k, v in meta.items() if v is not None and v != ""}


def where(**conds: Any) -> dict | None:
    """where(category=["faq","law_rule"], board="정책제안") → 필터 {키: 값 | [값...]} (None 은 무시)."""
    out = {k: (list(v) if isinstance(v, (list, tuple, set)) else v) for k, v in conds.items() if v is not None}
    return out or None


def _as_text(v: Any) -> str:
    """jsonb ->> 연산 결과와 비교할 문자열 (bool 은 'true'/'false')."""
    return ("true" if v else "false") if isinstance(v, bool) else str(v)


def _match(meta: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    for k, v in flt.items():
        cur = meta.get(k)
        cur_s = None if cur is None else _as_text(cur)
        if isinstance(v, list):
            if cur_s not in {_as_text(x) for x in v}:
                return False
        elif cur_s != _as_text(v):
            return False
    return True


# ═══════════════════════════════ 공통 ═══════════════════════════════
class BaseStore:
    name = "base"

    def __init__(self) -> None:
        self._count_cache: dict[tuple[str, str], tuple[float, int]] = {}

    def backends(self) -> list[str]:
        """질의 시 시도할 백엔드 우선순위."""
        if settings.embed_backend == "local" or not gemini.enabled or OFFLINE.get():
            return [LOCAL_BACKEND]
        return [gemini.embed_backend, LOCAL_BACKEND]

    async def cached_count(self, kind: str, backend: str, ttl: float = 30) -> int:
        """요청마다 count 쿼리를 날리지 않도록 짧게 캐시 (서버리스 왕복 절약)."""
        key = (kind, backend)
        hit = self._count_cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        n = await self.count(kind, backend)
        self._count_cache[key] = (time.time(), n)
        return n

    def _invalidate_counts(self) -> None:
        self._count_cache.clear()

    async def complete(self, kind: str, backend: str) -> bool:
        """해당 백엔드 벡터가 kind 의 모든 문서를 덮는지. 일부만 적재된 백엔드로 검색하면
        나머지 문서가 검색에서 빠지므로(예: Gemini 하루 한도로 1,537건 중 800건만 적재) 사용하지 않는다."""
        n_docs = await self.cached_doc_count(kind)
        return n_docs > 0 and await self.cached_count(kind, backend) >= n_docs

    async def cached_doc_count(self, kind: str, ttl: float = 30) -> int:
        key = (kind, "__documents__")
        hit = self._count_cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        n = await self.doc_count(kind)
        self._count_cache[key] = (time.time(), n)
        return n

    async def active_backends(self, kind: str) -> list[str]:
        """해당 kind 의 모든 문서가 적재된 백엔드들 (검색·쓰기 대상)."""
        return [b for b in self.backends() if await self.complete(kind, b)] or [LOCAL_BACKEND]

    # ---------- 임베딩 ----------
    async def embed_documents(self, texts: list[str], backend: str) -> list[list[float]]:
        if backend == LOCAL_BACKEND:
            return [hash_embed(t) for t in texts]
        # 무료 티어는 '문장 수' 기준 분당 100건 → 적재 중 429 면 안내된 시간만큼 기다렸다가 이어서 적재
        return await gemini.embed(texts, task_type="RETRIEVAL_DOCUMENT", retries=6, max_wait=70)

    async def embed_query(self, text: str, kind: str = "kb") -> QueryVector:
        """우선순위 백엔드로 질의 벡터 생성. 데이터가 없거나 API 실패 시 다음 백엔드로."""
        last_err = None
        for backend in self.backends():
            if not await self.complete(kind, backend):  # 비었거나 일부만 적재 → 다음 백엔드
                continue
            if backend == LOCAL_BACKEND:
                return QueryVector(backend, hash_embed(text))
            try:
                vec = (await gemini.embed([text], task_type="RETRIEVAL_QUERY", retries=1))[0]
                return QueryVector(backend, vec)
            except Exception as e:
                last_err = e
                log.warning("질의 임베딩 실패(%s) → 폴백: %s", backend, e)
        if last_err:
            log.warning("모든 임베딩 백엔드 실패, local 로 계산")
        return QueryVector(LOCAL_BACKEND, hash_embed(text))

    async def search_for(self, kind: str, qv: QueryVector, text: str, where_: dict | None = None,
                         k: int = 5) -> tuple[list[Hit], str]:
        """→ (결과, 실제로 쓴 백엔드). qv 의 백엔드로 kind 데이터가 적재되어 있지 않으면(예: kb 는 Gemini, 민원은 local 만)
        해당 kind 용 질의 벡터를 local 로 다시 만들어 검색 — 결과 0건으로 기능이 조용히 꺼지는 것을 방지."""
        if qv.backend != LOCAL_BACKEND and not await self.complete(kind, qv.backend):
            qv = QueryVector(LOCAL_BACKEND, hash_embed(text))
        return await self.search(qv, kind, where_, k), qv.backend

    async def add_everywhere(self, kind: str, docs: list[Doc]) -> list[str]:
        """신규 문서를 적재된 모든 백엔드에 기록 (폴백 시에도 검색 일관성 유지)."""
        done = []
        for b in await self.active_backends(kind):
            try:
                await self.upsert(kind, docs, b)
                done.append(b)
            except Exception as e:
                log.warning("%s 기록 실패(%s): %s", kind, b, e)
        return done

    # ---------- 구현체가 제공 ----------
    async def count(self, kind: str, backend: str) -> int: raise NotImplementedError
    async def doc_count(self, kind: str) -> int: raise NotImplementedError
    async def stats(self) -> dict[str, int]: raise NotImplementedError
    async def reset(self, kinds: Iterable[str] = KINDS) -> None: raise NotImplementedError
    async def upsert(self, kind: str, docs: list[Doc], backend: str, batch: int = 100,
                     skip_existing: bool = False) -> int: raise NotImplementedError
    async def search(self, qv: QueryVector, kind: str = "kb", where_: dict | None = None, k: int = 5) -> list[Hit]: raise NotImplementedError
    async def get(self, kind: str, where_: dict | None = None, limit: int = 20000) -> list[Hit]: raise NotImplementedError
    async def get_by_id(self, kind: str, doc_id: str) -> Hit | None: raise NotImplementedError
    async def get_with_vectors(self, kind: str) -> tuple[str, list[Hit], list[list[float]]]: raise NotImplementedError
    async def patch_metadata(self, kind: str, doc_id: str, patch: dict) -> dict | None: raise NotImplementedError
    async def delete_docs(self, kind: str, ids: list[str]) -> None: raise NotImplementedError
    async def increment_likes(self, doc_id: str, board: str, open_status: str, next_status: str,
                              goal: int = 30) -> dict | None: raise NotImplementedError
    async def rate_hit(self, key: str, window_sec: int) -> int: raise NotImplementedError
    async def rate_count(self, key: str, window_sec: int) -> int: raise NotImplementedError
    async def like_once(self, post_id: str, voter: str) -> bool: raise NotImplementedError


# ═══════════════════════════════ Neon PostgreSQL ═══════════════════════════════
def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def _filter_sql(flt: dict | None, alias: str = "d") -> tuple[str, list]:
    if not flt:
        return "", []
    parts, params = [], []
    for k, v in flt.items():
        if isinstance(v, list):
            parts.append(f"{alias}.metadata->>%s = ANY(%s)")
            params += [k, [_as_text(x) for x in v]]
        else:
            parts.append(f"{alias}.metadata->>%s = %s")
            params += [k, _as_text(v)]
    return " AND " + " AND ".join(parts), params


class PgStore(BaseStore):
    name = "postgres"

    def __init__(self, url: str) -> None:
        super().__init__()
        from .db import Database
        self.db = Database(url)

    async def count(self, kind, backend):
        rows = await self.db.fetch("SELECT count(*) FROM embeddings WHERE kind=%s AND backend=%s", (kind, backend))
        return int(rows[0][0])

    async def doc_count(self, kind):
        rows = await self.db.fetch("SELECT count(*) FROM documents WHERE kind=%s", (kind,))
        return int(rows[0][0])

    async def stats(self):
        rows = await self.db.fetch("SELECT kind, backend, count(*) FROM embeddings GROUP BY 1, 2 ORDER BY 1, 2")
        out = {f"{k}__{b}": int(n) for k, b, n in rows}
        for k, n in await self.db.fetch("SELECT kind, count(*) FROM documents GROUP BY 1"):
            out[f"{k}__documents"] = int(n)
        return out

    async def delete_docs(self, kind, ids):
        if ids:
            await self.db.fetch("DELETE FROM documents WHERE kind = %s AND id = ANY(%s)", (kind, list(ids)))
            self._invalidate_counts()

    async def reset(self, kinds=KINDS):
        await self.db.fetch("DELETE FROM documents WHERE kind = ANY(%s)", (list(kinds),))
        self._invalidate_counts()
        log.info("삭제: %s", list(kinds))

    async def upsert(self, kind, docs, backend, batch=None, skip_existing=False):
        batch = batch or settings.db_insert_batch
        docs = list({d.id: d for d in docs}.values())  # 같은 배치에 중복 id 가 있으면 ON CONFLICT 오류 → 마지막 것만
        if skip_existing:  # 중단된 적재 이어 하기: 이미 벡터가 있는 문서는 임베딩(쿼터)을 다시 쓰지 않음
            have = {r[0] for r in await self.db.fetch(
                "SELECT id FROM embeddings WHERE kind = %s AND backend = %s", (kind, backend))}
            docs = [d for d in docs if d.id not in have]
        for s in range(0, len(docs), batch):
            chunk = docs[s:s + batch]
            vecs = await self.embed_documents([d.text for d in chunk], backend)
            await self.db.insert_rows(
                "INSERT INTO documents (kind, id, text, metadata) VALUES", "(%s, %s, %s, %s::jsonb)",
                [(kind, d.id, d.text, json.dumps(_clean_meta(d.metadata), ensure_ascii=False)) for d in chunk],
                "ON CONFLICT (kind, id) DO UPDATE SET text = EXCLUDED.text, metadata = EXCLUDED.metadata, updated_ts = now()")
            await self.db.insert_rows(
                "INSERT INTO embeddings (kind, id, backend, embedding) VALUES", "(%s, %s, %s, %s::vector)",
                [(kind, d.id, backend, _vec(v)) for d, v in zip(chunk, vecs)],
                "ON CONFLICT (kind, id, backend) DO UPDATE SET embedding = EXCLUDED.embedding")
        self._invalidate_counts()
        return len(docs)

    async def search(self, qv, kind="kb", where_=None, k=5):
        fsql, fparams = _filter_sql(where_)
        q = _vec(qv.vector)
        try:
            rows = await self.db.fetch(
                "SELECT d.id, d.text, d.metadata, 1 - (e.embedding <=> %s::vector) AS score "
                "FROM embeddings e JOIN documents d ON d.kind = e.kind AND d.id = e.id "
                f"WHERE e.kind = %s AND e.backend = %s{fsql} "
                "ORDER BY e.embedding <=> %s::vector LIMIT %s",
                (q, kind, qv.backend, *fparams, q, k))
        except Exception as e:
            log.warning("검색 실패(%s, where=%s): %s", kind, where_, e)
            return []
        return [Hit(i, t, m or {}, float(s)) for i, t, m, s in rows]

    async def get(self, kind, where_=None, limit=20000):
        fsql, fparams = _filter_sql(where_)
        rows = await self.db.fetch(f"SELECT d.id, d.text, d.metadata FROM documents d WHERE d.kind = %s{fsql} "
                                   "ORDER BY d.id LIMIT %s", (kind, *fparams, limit))
        return [Hit(i, t, m or {}, 0.0) for i, t, m in rows]

    async def get_by_id(self, kind, doc_id):
        rows = await self.db.fetch("SELECT id, text, metadata FROM documents WHERE kind = %s AND id = %s", (kind, doc_id))
        return Hit(rows[0][0], rows[0][1], rows[0][2] or {}, 0.0) if rows else None

    async def get_with_vectors(self, kind):
        backend = (await self.active_backends(kind))[0]
        rows = await self.db.fetch(
            "SELECT d.id, d.text, d.metadata, e.embedding::text FROM documents d "
            "JOIN embeddings e ON e.kind = d.kind AND e.id = d.id WHERE d.kind = %s AND e.backend = %s ORDER BY d.id",
            (kind, backend))
        hits = [Hit(i, t, m or {}, 0.0) for i, t, m, _ in rows]
        vecs = [[float(x) for x in v.strip("[]").split(",")] for *_, v in rows]
        return backend, hits, vecs

    async def patch_metadata(self, kind, doc_id, patch):
        """patch 의 값이 None 이면 해당 항목 삭제 (예: 답변 지우기)."""
        drop = [k for k, v in patch.items() if v is None]
        rows = await self.db.fetch(
            "UPDATE documents SET metadata = (metadata || %s::jsonb) - %s::text[], updated_ts = now() "
            "WHERE kind = %s AND id = %s RETURNING metadata",
            (json.dumps(_clean_meta(patch), ensure_ascii=False), drop, kind, doc_id))
        return rows[0][0] if rows else None

    async def increment_likes(self, doc_id, board, open_status, next_status, goal=30):
        """추천 +1 과 목표 도달 시 단계 전환을 한 문장으로 처리 (행 잠금 → 동시 추천에도 정확)."""
        rows = await self.db.fetch(
            "UPDATE documents SET metadata = metadata || jsonb_build_object("
            "  'likes', COALESCE((metadata->>'likes')::int, 0) + 1,"
            "  'status', CASE WHEN COALESCE((metadata->>'likes')::int, 0) + 1 >= %s THEN %s ELSE metadata->>'status' END),"
            " updated_ts = now() "
            "WHERE kind = 'submissions' AND id = %s AND metadata->>'board' = %s AND metadata->>'status' = %s "
            "RETURNING metadata",
            (goal, next_status, doc_id, board, open_status))
        return rows[0][0] if rows else None

    async def rate_hit(self, key, window_sec):
        """창(window) 안의 요청 수를 1 늘리고 현재 값을 반환. 창이 지났으면 1부터 다시."""
        import random
        if random.random() < 0.01:  # 가끔 오래된 기록 정리
            await self.db.fetch("DELETE FROM rate_limits WHERE window_start < now() - interval '1 day'")
        rows = await self.db.fetch(
            "INSERT INTO rate_limits (key, window_start, count) VALUES (%s, now(), 1) "
            "ON CONFLICT (key) DO UPDATE SET "
            " count = CASE WHEN rate_limits.window_start < now() - make_interval(secs => %s) THEN 1 ELSE rate_limits.count + 1 END,"
            " window_start = CASE WHEN rate_limits.window_start < now() - make_interval(secs => %s) THEN now() ELSE rate_limits.window_start END "
            "RETURNING count", (key, window_sec, window_sec))
        return int(rows[0][0])

    async def rate_count(self, key, window_sec):
        """창 안의 현재 횟수 (증가 없음)."""
        rows = await self.db.fetch(
            "SELECT count FROM rate_limits WHERE key = %s AND window_start >= now() - make_interval(secs => %s)",
            (key, window_sec))
        return int(rows[0][0]) if rows else 0

    async def like_once(self, post_id, voter):
        rows = await self.db.fetch("INSERT INTO likes (post_id, voter) VALUES (%s, %s) ON CONFLICT DO NOTHING RETURNING post_id",
                                   (post_id, voter))
        return bool(rows)


# ═══════════════════════════════ 메모리 (로컬 개발·테스트) ═══════════════════════════════
def _cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class MemoryStore(BaseStore):
    """DATABASE_URL 이 없을 때 쓰는 저장소. 프로세스가 끝나면 사라진다."""
    name = "memory"

    def __init__(self) -> None:
        super().__init__()
        self.docs: dict[str, dict[str, Doc]] = defaultdict(dict, {k: {} for k in KINDS})
        self.vecs: dict[tuple[str, str], dict[str, list[float]]] = {}
        self._lock = asyncio.Lock()
        self._rates: dict[str, tuple[float, int]] = {}
        self._likes: set[tuple[str, str]] = set()

    async def count(self, kind, backend):
        return len(self.vecs.get((kind, backend), {}))

    async def doc_count(self, kind):
        return len(self.docs[kind])

    async def stats(self):
        out = {f"{k}__{b}": len(v) for (k, b), v in sorted(self.vecs.items())}
        out.update({f"{k}__documents": len(v) for k, v in self.docs.items() if v})
        return out

    async def delete_docs(self, kind, ids):
        for i in ids:
            self.docs[kind].pop(i, None)
            for key in [key for key in self.vecs if key[0] == kind]:
                self.vecs[key].pop(i, None)
        self._invalidate_counts()

    async def reset(self, kinds=KINDS):
        for k in kinds:
            self.docs[k] = {}
            for key in [key for key in self.vecs if key[0] == k]:
                del self.vecs[key]
        self._invalidate_counts()

    async def upsert(self, kind, docs, backend, batch=100, skip_existing=False):
        if skip_existing:
            docs = [d for d in docs if d.id not in self.vecs.get((kind, backend), {})]
        vecs = await self.embed_documents([d.text for d in docs], backend)
        store = self.vecs.setdefault((kind, backend), {})
        for d, v in zip(docs, vecs):
            self.docs[kind][d.id] = Doc(d.id, d.text, dict(_clean_meta(d.metadata)))
            store[d.id] = v
        self._invalidate_counts()
        return len(docs)

    async def search(self, qv, kind="kb", where_=None, k=5):
        vecs = self.vecs.get((kind, qv.backend), {})
        scored = [(_cos(qv.vector, v), self.docs[kind][i]) for i, v in vecs.items()
                  if i in self.docs[kind] and _match(self.docs[kind][i].metadata, where_)]
        scored.sort(key=lambda x: -x[0])
        return [Hit(d.id, d.text, dict(d.metadata), s) for s, d in scored[:k]]

    async def get(self, kind, where_=None, limit=20000):
        docs = sorted((d for d in self.docs[kind].values() if _match(d.metadata, where_)), key=lambda d: d.id)
        return [Hit(d.id, d.text, dict(d.metadata), 0.0) for d in docs[:limit]]

    async def get_by_id(self, kind, doc_id):
        d = self.docs[kind].get(doc_id)
        return Hit(d.id, d.text, dict(d.metadata), 0.0) if d else None

    async def get_with_vectors(self, kind):
        backend = (await self.active_backends(kind))[0]
        vecs = self.vecs.get((kind, backend), {})
        ids = sorted(i for i in vecs if i in self.docs[kind])
        return backend, [Hit(i, self.docs[kind][i].text, dict(self.docs[kind][i].metadata), 0.0) for i in ids], \
            [vecs[i] for i in ids]

    async def patch_metadata(self, kind, doc_id, patch):
        d = self.docs[kind].get(doc_id)
        if not d:
            return None
        d.metadata.update(_clean_meta(patch))
        for k, v in patch.items():
            if v is None:
                d.metadata.pop(k, None)
        return dict(d.metadata)

    async def increment_likes(self, doc_id, board, open_status, next_status, goal=30):
        async with self._lock:
            d = self.docs["submissions"].get(doc_id)
            if not d or d.metadata.get("board") != board or d.metadata.get("status") != open_status:
                return None
            likes = int(d.metadata.get("likes") or 0) + 1
            d.metadata["likes"] = likes
            if likes >= goal:
                d.metadata["status"] = next_status
            return dict(d.metadata)


    async def rate_hit(self, key, window_sec):
        now = time.time()
        start, n = self._rates.get(key, (now, 0))
        if now - start > window_sec:
            start, n = now, 0
        self._rates[key] = (start, n + 1)
        return n + 1

    async def rate_count(self, key, window_sec):
        start, n = self._rates.get(key, (0, 0))
        return n if time.time() - start <= window_sec else 0

    async def like_once(self, post_id, voter):
        if (post_id, voter) in self._likes:
            return False
        self._likes.add((post_id, voter))
        return True




# ─────────────────────────── 즉답 근거 선별 (챗봇·작성 도우미 공통) ───────────────────────────
# 법령 조문은 문어체라 구어체 질문("환불 얼마나 받아요?")과 유사도가 낮게 나온다 → 법령 문서만 기준을 낮춘다.
LAW_RATIO = 0.9
# 구어 → 법령 용어 보강 (검색어에만 덧붙임, 사용자에게 보이지 않음)
QUERY_EXPANSION = {"환불": "이용료 반환 반환기준", "취소": "반환사유 계약 해제", "며칠": "반환 기간 영업일",
                   "처리기간": "민원 처리기간", "언제까지 답": "민원 처리기간",
                   "몇 시": "이용시간 운영시간", "언제 열": "이용시간 개방시간", "얼마": "요금 이용료"}


def expand_query(q: str) -> str:
    extra = [v for k, v in QUERY_EXPANSION.items() if k in q]
    return f"{q} {' '.join(extra)}" if extra else q


def answer_hits(hits: list["Hit"], th: float, limit: int = 4) -> list["Hit"]:
    """임계값을 넘는 근거만 (법령은 th×LAW_RATIO), 내부용 분류기준 문서 제외."""
    out = []
    for h in hits:
        dt = h.metadata.get("doc_type")
        if dt == "board_guide":
            continue
        if h.score >= (th * LAW_RATIO if dt == "law" else th):
            out.append(h)
    return out[:limit]


@lru_cache(maxsize=1)
def get_store() -> BaseStore:
    if settings.database_url:
        return PgStore(settings.database_url)
    log.warning("DATABASE_URL 미설정 → 메모리 저장소 사용 (재시작 시 초기화). 운영은 Neon 연결 필요")
    return MemoryStore()


# ─────────────────────────── CLI ───────────────────────────
async def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(description="RAG 검색 점수 확인(임계치 튜닝용)")
    p.add_argument("query")
    p.add_argument("--kind", default="kb", choices=list(KINDS))
    p.add_argument("--category", choices=["faq", "program_facility", "law_rule"])
    p.add_argument("-k", type=int, default=5)
    a = p.parse_args()

    store = get_store()
    qv = await store.embed_query(a.query, kind=a.kind)
    hits = await store.search(qv, a.kind, where(category=a.category), k=a.k)
    print(f"store={store.name}  backend={qv.backend}  rag_threshold={settings.threshold('rag', qv.backend)}")
    for h in hits:
        print(f"{h.score:.3f} [{h.metadata.get('category') or h.metadata.get('board')}] "
              f"{h.metadata.get('title', '')[:40]} | {h.metadata.get('source', '')}")


if __name__ == "__main__":
    asyncio.run(_cli())
