"""Database metadata: tables, columns, types, comments and foreign-key edges."""

from dataclasses import dataclass, field

TYPE_KINDS = {
    "integer": "number", "bigint": "number", "smallint": "number", "numeric": "number",
    "double precision": "number", "real": "number",
    "text": "text", "character varying": "text",
    "date": "date", "timestamp without time zone": "date", "timestamp with time zone": "date",
    "boolean": "bool",
}


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # number | text | date | bool
    comment: str = ""


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str
    ref_table: str
    ref_column: str


@dataclass
class SchemaMetadata:
    tables: dict[str, dict[str, Column]] = field(default_factory=dict)
    table_comments: dict[str, str] = field(default_factory=dict)
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def has_column(self, table: str, column: str) -> bool:
        return column in self.tables.get(table, {})

    def kind(self, table: str, column: str) -> str:
        return self.tables[table][column].kind


_COLUMNS_SQL = """
SELECT c.table_name, c.column_name, c.data_type,
       col_description(format('%I.%I', c.table_schema, c.table_name)::regclass, c.ordinal_position) AS comment
FROM information_schema.columns c
JOIN information_schema.tables t USING (table_schema, table_name)
WHERE c.table_schema = current_schema() AND t.table_type = 'BASE TABLE'
ORDER BY c.table_name, c.ordinal_position
"""

_TABLES_SQL = """
SELECT c.relname, obj_description(c.oid) FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = current_schema() AND c.relkind = 'r'
"""

_FK_SQL = """
SELECT cl.relname, a.attname, fcl.relname, fa.attname
FROM pg_constraint con
JOIN pg_class cl  ON cl.oid = con.conrelid
JOIN pg_class fcl ON fcl.oid = con.confrelid
JOIN pg_attribute a  ON a.attrelid = con.conrelid  AND a.attnum = con.conkey[1]
JOIN pg_attribute fa ON fa.attrelid = con.confrelid AND fa.attnum = con.confkey[1]
JOIN pg_namespace n ON n.oid = cl.relnamespace
WHERE con.contype = 'f' AND n.nspname = current_schema()
"""


async def load_metadata(db) -> SchemaMetadata:
    """Introspect the live database (metadata only, no user data)."""
    meta = SchemaMetadata()
    async with db.raw_connection() as conn:
        for table, column, dtype, comment in await (await conn.execute(_COLUMNS_SQL)).fetchall():
            meta.tables.setdefault(table, {})[column] = Column(column, TYPE_KINDS.get(dtype, "text"), comment or "")
        for table, comment in await (await conn.execute(_TABLES_SQL)).fetchall():
            if comment:
                meta.table_comments[table] = comment
        for t, c, rt, rc in await (await conn.execute(_FK_SQL)).fetchall():
            meta.foreign_keys.append(ForeignKey(t, c, rt, rc))
    return meta
