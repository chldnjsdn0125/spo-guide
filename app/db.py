"""Neon PostgreSQL (+pgvector) 연결 관리와 스키마.

- Vercel 서버리스: 인스턴스가 재사용되는 동안 연결 풀을 유지하되, 이벤트 루프가 바뀌면 새 풀을 만든다
  (풀은 생성된 이벤트 루프에 묶이므로 루프별로 관리).
- Neon 풀러(-pooler 호스트, PgBouncer transaction mode) 호환을 위해 prepared statement 를 끈다.
- 스키마는 멱등(CREATE ... IF NOT EXISTS). `python ingest.py` / `python seed_data.py` 가 생성하며,
  서버도 첫 쿼리 전에 한 번 확인한다.

테이블
  documents  (kind, id) PK · text · metadata jsonb      ← 지식베이스(kb)와 민원·제안(submissions) 공통
  embeddings (kind, id, backend) PK · embedding vector  ← 백엔드(gemini/local-hash)별 벡터, 문서 삭제 시 함께 삭제
  데이터가 수천 건 이하라 정확(전수) 코사인 검색을 쓴다. 수만 건 이상이면 HNSW 인덱스를 추가할 것.
"""
from __future__ import annotations

import asyncio
import logging

from psycopg_pool import AsyncConnectionPool

from .config import settings

log = logging.getLogger("spo.db")

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    kind        text        NOT NULL,
    id          text        NOT NULL,
    text        text        NOT NULL,
    metadata    jsonb       NOT NULL DEFAULT '{}'::jsonb,
    created_ts  timestamptz NOT NULL DEFAULT now(),
    updated_ts  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (kind, id)
);

CREATE TABLE IF NOT EXISTS embeddings (
    kind       text   NOT NULL,
    id         text   NOT NULL,
    backend    text   NOT NULL,
    embedding  vector NOT NULL,
    PRIMARY KEY (kind, id, backend),
    FOREIGN KEY (kind, id) REFERENCES documents (kind, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS documents_board_idx   ON documents (kind, (metadata->>'board'));
CREATE INDEX IF NOT EXISTS documents_doctype_idx ON documents (kind, (metadata->>'doc_type'));
CREATE INDEX IF NOT EXISTS embeddings_backend_idx ON embeddings (kind, backend);

-- 남용 방지: 요청 횟수 제한 (서버리스 인스턴스 간 공유를 위해 DB 에서 셈). key = 구분:IP해시
CREATE TABLE IF NOT EXISTS rate_limits (
    key          text        PRIMARY KEY,
    window_start timestamptz NOT NULL,
    count        int         NOT NULL
);

-- 중복 추천 차단: 같은 사람(IP해시)이 같은 제안에 한 번만
CREATE TABLE IF NOT EXISTS likes (
    post_id    text        NOT NULL,
    voter      text        NOT NULL,
    created_ts timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (post_id, voter)
);
"""


class Database:
    def __init__(self, url: str) -> None:
        self.url = url
        self._pools: dict[asyncio.AbstractEventLoop, AsyncConnectionPool] = {}
        self._schema_ready = False

    async def pool(self) -> AsyncConnectionPool:
        loop = asyncio.get_running_loop()
        for old in [lp for lp in self._pools if lp.is_closed()]:
            self._pools.pop(old, None)  # 닫힌 루프의 풀은 버림 (테스트·CLI 의 asyncio.run 반복 대비)
        pool = self._pools.get(loop)
        if pool is None:
            pool = AsyncConnectionPool(
                self.url, min_size=1, max_size=settings.db_pool_max, open=False, timeout=15,
                kwargs={"autocommit": True, "prepare_threshold": None},
                # Neon 은 쉬는 연결을 끊는다 (적재 중 Gemini 쿼터 대기 ~1분 사이에 끊겨 실패한 사례)
                check=AsyncConnectionPool.check_connection,  # 꺼내기 전에 살아 있는지 확인, 죽었으면 새로 연결
                max_idle=30,
            )
            await pool.open(wait=True, timeout=15)
            self._pools[loop] = pool
        if not self._schema_ready:
            await self.ensure_schema(pool)
        return pool

    async def ensure_schema(self, pool: AsyncConnectionPool | None = None) -> None:
        pool = pool or await self.pool()
        async with pool.connection() as conn:
            await conn.execute(SCHEMA)
        self._schema_ready = True

    async def fetch(self, sql: str, params: dict | tuple | None = None) -> list[tuple]:
        pool = await self.pool()
        async with pool.connection() as conn:
            cur = await conn.execute(sql, params)
            return await cur.fetchall() if cur.description else []

    async def insert_rows(self, head: str, row_tpl: str, rows: list[tuple], tail: str = "") -> None:
        """여러 행을 INSERT 한 문장으로 전송 (왕복 1회).
        head='INSERT INTO t (a, b) VALUES', row_tpl='(%s, %s::jsonb)', tail='ON CONFLICT ...'"""
        if not rows:
            return
        sql = f"{head} {', '.join([row_tpl] * len(rows))} {tail}"
        params = [v for row in rows for v in row]
        pool = await self.pool()
        async with pool.connection() as conn:
            await conn.execute(sql, params)

    async def close(self) -> None:
        for pool in list(self._pools.values()):
            await pool.close()
        self._pools.clear()
