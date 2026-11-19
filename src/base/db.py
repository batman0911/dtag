"""Async Postgres access. Every query runs in a read-only transaction with the RLS context set."""

import re
from contextlib import asynccontextmanager

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from security.principal import Principal


class Database:
    def __init__(self, url: str, statement_timeout_ms: int = 5000, schema: str = "data_agent"):
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,40}", schema):
            raise ValueError(f"invalid schema name {schema!r}")
        # search_path pins every connection to our schema, so unqualified table names resolve there only
        self.pool = AsyncConnectionPool(
            url, min_size=1, max_size=5, open=False,
            kwargs={"autocommit": True, "options": f"-c search_path={schema}"},
        )
        self.statement_timeout_ms = statement_timeout_ms

    async def open(self) -> None:
        await self.pool.open(wait=True, timeout=10)

    async def close(self) -> None:
        await self.pool.close()

    async def bypasses_rls(self) -> bool:
        """True if the connected role is a superuser/BYPASSRLS role, which makes row-level security a no-op."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user")
            row = await cur.fetchone()
        return bool(row and row[0])

    @asynccontextmanager
    async def raw_connection(self):
        """Metadata-only access (no principal). Do not use for user-facing queries."""
        async with self.pool.connection() as conn:
            yield conn

    async def fetch(
        self, sql: str, params: dict | None, principal: Principal, max_rows: int = 500
    ) -> tuple[list[str], list[dict]]:
        """Run a SELECT as `principal`. Postgres RLS enforces row scope even if our SQL were wrong."""
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = {int(self.statement_timeout_ms)}")
                await conn.execute(
                    "SELECT set_config('app.user_id', %s, true), set_config('app.role', %s, true)",
                    (str(principal.user_id), principal.role),
                )
                cur = conn.cursor(row_factory=dict_row)
                await cur.execute(sql, params)
                rows = await cur.fetchmany(max_rows)
                columns = [d.name for d in cur.description or []]
        return columns, rows
