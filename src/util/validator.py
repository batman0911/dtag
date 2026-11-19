"""Validate a QueryPlan against the policy for a principal. Pure and deterministic."""

import logging
import re
from dataclasses import dataclass, field

from base.metadata import SchemaMetadata
from util.joins import build_join_tree
from util.query_plan import QueryPlan, output_names
from security.policy import Policy
from security.principal import Principal

log = logging.getLogger(__name__)
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)  # fixable by the LLM
    violations: list[str] = field(default_factory=list)  # authorization problems (logged)
    tables: list[str] = field(default_factory=list)  # ordered tables the plan touches

    @property
    def ok(self) -> bool:
        return not self.errors and not self.violations

    @property
    def messages(self) -> list[str]:
        return self.violations + self.errors


def repair_plan(plan: QueryPlan, policy: Policy) -> tuple[QueryPlan, list[str]]:
    """Fix mistakes that have one safe meaning, before validation, and say what changed.

    A measure naming a known metric AND func/table/column means the metric: the semantic layer defines it,
    and the prompt prefers metrics. Small models fill every schema field and repeat the same plan on retry,
    so sending this back as an error does not converge. Unknown metrics are left for `validate_plan`.
    """
    repairs: list[str] = []
    measures = []
    for m in plan.measures:
        if m.metric in policy.metrics and (m.func or m.table or m.column):
            repairs.append(f"measure '{m.metric}': dropped func/table/column, the metric defines it")
            m = m.model_copy(update={"func": None, "table": None, "column": None})
        measures.append(m)
    return (plan.model_copy(update={"measures": measures}), repairs) if repairs else (plan, [])


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _value_ok(kind: str, v) -> bool:
    if kind == "number":
        return _is_number(v)
    if kind == "date":
        return isinstance(v, str) and bool(ISO_DATE.match(v))
    if kind == "bool":
        return isinstance(v, bool)
    return isinstance(v, str)


def validate_plan(plan: QueryPlan, principal: Principal, policy: Policy, meta: SchemaMetadata) -> ValidationResult:
    res = ValidationResult()
    role = policy.role(principal.role)
    if role is None:
        res.violations.append(f"role '{principal.role}' has no access policy")
        return res

    tables: list[str] = []

    def touch(table: str) -> None:
        if table not in tables:
            tables.append(table)

    def check_col(table: str, column: str, where: str) -> str | None:
        """Return the column kind if the principal may reference it, else record a problem."""
        if table not in role.tables or table not in meta.tables:
            res.violations.append(f"{where}: table '{table}' is not available to your role")
            return None
        if not meta.has_column(table, column):
            res.errors.append(f"{where}: unknown column '{table}.{column}'")
            return None
        if column not in policy.allowed_columns(principal.role, table, meta):
            res.violations.append(f"{where}: column '{table}.{column}' is not available to your role")
            return None
        touch(table)
        return meta.kind(table, column)

    # --- shape ------------------------------------------------------------------------------
    if plan.measures and plan.columns:
        res.errors.append("use either 'columns' or 'dimensions'+'measures', not both")
    if not (plan.dimensions or plan.measures or plan.columns):
        res.errors.append("plan selects nothing")

    # --- dimensions / columns ---------------------------------------------------------------
    for d in plan.dimensions:
        kind = check_col(d.table, d.column, "dimension")
        if d.time_grain and kind and kind != "date":
            res.errors.append(f"dimension: time_grain only applies to date columns, '{d.table}.{d.column}' is {kind}")
    for c in plan.columns:
        check_col(c.table, c.column, "column")

    # --- measures ---------------------------------------------------------------------------
    allowed_metrics = {m.name: m for m in policy.allowed_metrics(principal.role)}
    for m in plan.measures:
        if m.metric and (m.func or m.column):
            res.errors.append(f"measure '{m.metric}': give either 'metric' or func/table/column, not both")
        elif m.metric:
            metric = allowed_metrics.get(m.metric)
            if metric is None:
                if m.metric in policy.metrics:
                    res.violations.append(f"metric '{m.metric}' is not available to your role")
                else:
                    res.errors.append(f"unknown metric '{m.metric}'; use one of {sorted(allowed_metrics)}")
            elif m.table and m.table not in metric.tables:
                # A redundant `table` naming the metric's own table is harmless (the compiler ignores it);
                # a different table means the model meant something else.
                res.errors.append(f"measure '{m.metric}' is computed from {', '.join(metric.tables)}; "
                                  f"remove 'table' ('{m.table}')")
            else:
                for t in metric.tables:
                    touch(t)
        elif m.func and m.table and m.column:
            kind = check_col(m.table, m.column, "measure")
            if kind and m.func in ("sum", "avg") and kind != "number":
                res.errors.append(f"measure: {m.func} needs a numeric column, '{m.table}.{m.column}' is {kind}")
        else:
            missing = [k for k in ("func", "table", "column") if not getattr(m, k)]
            res.errors.append(f"measure is missing {', '.join(missing)}: give either 'metric' alone "
                              f"(one of {sorted(allowed_metrics)}) or all of func, table, column "
                              f"(to count rows, use count_distinct on the table's id column)")

    # --- filters ----------------------------------------------------------------------------
    for f in plan.filters:
        kind = check_col(f.table, f.column, "filter")
        if kind is None:
            continue
        where = f"filter on {f.table}.{f.column}"
        vals = f.value if isinstance(f.value, list) else [f.value]
        if f.op in ("in", "not_in"):
            if not isinstance(f.value, list) or not f.value:
                res.errors.append(f"{where}: '{f.op}' needs a non-empty list")
            elif len(f.value) > policy.max_in_values:
                res.errors.append(f"{where}: at most {policy.max_in_values} values allowed")
        elif f.op == "between":
            if not isinstance(f.value, list) or len(f.value) != 2:
                res.errors.append(f"{where}: 'between' needs a list of exactly 2 values")
        elif isinstance(f.value, list):
            res.errors.append(f"{where}: '{f.op}' needs a single value")
        if f.op == "contains" and kind != "text":
            res.errors.append(f"{where}: 'contains' only applies to text columns")
        if f.op in (">", ">=", "<", "<=", "between") and kind in ("text", "bool"):
            res.errors.append(f"{where}: '{f.op}' does not apply to {kind} columns")
        if not all(_value_ok(kind, v) for v in vals):
            hint = " (dates must be 'YYYY-MM-DD')" if kind == "date" else ""
            res.errors.append(f"{where}: values must be {kind}{hint}")

    # --- outputs / ordering -----------------------------------------------------------------
    names = output_names(plan)
    if len(set(names)) != len(names):
        res.errors.append(f"duplicate output names {names}; set distinct aliases")
    for o in plan.order_by:
        if o.key not in names:
            res.errors.append(f"order_by key '{o.key}' must be one of the output names {names}")

    # --- joins ------------------------------------------------------------------------------
    if tables and not res.violations:
        tree = build_join_tree(tables, meta.foreign_keys, set(role.tables))
        if tree is None:
            res.errors.append(f"tables {tables} cannot be joined with the relationships available")
        else:
            base, joins = tree
            if len(joins) > policy.max_joins:
                res.errors.append(f"too many joins ({len(joins)} > {policy.max_joins}); simplify the question")
            res.tables = [base] + [j.table for j in joins]

    if res.violations:
        log.warning("authz violation | user_id=%s | role=%s | %s", principal.user_id, principal.role, res.violations)
    return res
