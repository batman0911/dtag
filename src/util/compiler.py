"""Compile a validated QueryPlan into parameterized SQL. Pure and deterministic.

Identifiers are interpolated only after the validator has matched them against schema metadata
(and `Ident` restricts their charset); all user-supplied values go through bound parameters.
"""

from base.metadata import SchemaMetadata
from security.policy import Policy
from util.joins import build_join_tree
from util.query_plan import QueryPlan, column_alias, dim_alias, measure_alias


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _escape_like(v: str) -> str:
    return v.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def compile_plan(plan: QueryPlan, tables: list[str], policy: Policy, meta: SchemaMetadata) -> tuple[str, dict]:
    """`tables` is ValidationResult.tables (base first). Returns (sql, named params)."""
    params: dict[str, object] = {}

    def bind(value) -> str:
        key = f"p{len(params)}"
        params[key] = value
        return f"%({key})s"

    def ref(table: str, column: str) -> str:
        return f"{_q(table)}.{_q(column)}"

    # --- select list ------------------------------------------------------------------------
    select: list[str] = []
    n_group = 0
    if plan.columns:
        for c in plan.columns:
            select.append(f"{ref(c.table, c.column)} AS {_q(column_alias(c))}")
    else:
        for d in plan.dimensions:
            expr = ref(d.table, d.column)
            if d.time_grain:  # Literal-typed, safe to inline
                expr = f"date_trunc('{d.time_grain}', {expr})"
            select.append(f"{expr} AS {_q(dim_alias(d))}")
            n_group += 1
        for m in plan.measures:
            if m.metric:
                # '%' in metric SQL must be escaped because the statement is run with bound params
                expr = f"({policy.metrics[m.metric].sql.replace('%', '%%')})"
            elif m.func == "count_distinct":
                expr = f"COUNT(DISTINCT {ref(m.table, m.column)})"
            else:
                expr = f"{m.func.upper()}({ref(m.table, m.column)})"
            select.append(f"{expr} AS {_q(measure_alias(m))}")

    # --- from / joins -----------------------------------------------------------------------
    tree = build_join_tree(tables, meta.foreign_keys, set(tables))
    if tree is None:
        raise ValueError(f"cannot join tables {tables}")
    base, joins = tree
    from_sql = _q(base) + "".join(f" JOIN {_q(j.table)} ON {j.on}" for j in joins)

    # --- where ------------------------------------------------------------------------------
    conds: list[str] = []
    for f in plan.filters:
        col = ref(f.table, f.column)
        if f.op in ("in", "not_in"):
            conds.append(f"{col} {'= ANY' if f.op == 'in' else '<> ALL'}({bind(f.value)})")
        elif f.op == "between":
            lo, hi = f.value  # validator guarantees a 2-item list
            conds.append(f"{col} BETWEEN {bind(lo)} AND {bind(hi)}")
        elif f.op == "contains":
            conds.append(f"{col} ILIKE {bind('%' + _escape_like(str(f.value)) + '%')}")
        else:  # =, !=, >, >=, <, <=
            op = "<>" if f.op == "!=" else f.op
            conds.append(f"{col} {op} {bind(f.value)}")

    sql = f"SELECT {', '.join(select)} FROM {from_sql}"
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    if n_group:  # also covers dimensions-only (distinct combinations)
        sql += " GROUP BY " + ", ".join(str(i) for i in range(1, n_group + 1))
    if plan.order_by:
        sql += " ORDER BY " + ", ".join(f"{_q(o.key)} {o.direction.upper()}" for o in plan.order_by)
    sql += f" LIMIT {min(plan.limit or policy.max_rows, policy.max_rows)}"
    return sql, params
