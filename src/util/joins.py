"""Derive join paths from foreign-key edges (the LLM never chooses joins)."""

from collections import deque
from dataclasses import dataclass

from base.metadata import ForeignKey


@dataclass(frozen=True)
class Join:
    table: str  # table being joined in
    on: str  # raw ON text built from identifiers that come from the schema, never from the LLM
    fk: ForeignKey


def build_join_tree(tables: list[str], fks: list[ForeignKey], allowed: set[str]) -> tuple[str, list[Join]] | None:
    """Return (base_table, ordered joins) connecting all `tables` using only `allowed` tables, or None."""
    if not tables:
        return None
    base = tables[0]
    adj: dict[str, list[tuple[str, ForeignKey]]] = {t: [] for t in allowed}
    for fk in fks:
        if fk.table in allowed and fk.ref_table in allowed:
            adj[fk.table].append((fk.ref_table, fk))
            adj[fk.ref_table].append((fk.table, fk))
    if base not in adj:
        return None

    parent: dict[str, tuple[str, ForeignKey] | None] = {base: None}
    queue = deque([base])
    while queue:
        cur = queue.popleft()
        for nxt, fk in adj[cur]:
            if nxt not in parent:
                parent[nxt] = (cur, fk)
                queue.append(nxt)

    joined = {base}
    joins: list[Join] = []
    for target in tables[1:]:
        if target not in parent:
            return None
        path = []
        node = target
        while node not in joined:
            prev, fk = parent[node]  # type: ignore[misc]
            path.append((node, fk))
            node = prev
        for node, fk in reversed(path):
            on = f'"{fk.table}"."{fk.column}" = "{fk.ref_table}"."{fk.ref_column}"'
            joins.append(Join(node, on, fk))
            joined.add(node)
    return base, joins
