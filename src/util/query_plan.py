"""The structured query plan the query agent's LLM must produce (instead of SQL)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Ident = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")]
Scalar = str | int | float | bool
TimeGrain = Literal["day", "week", "month", "quarter", "year"]


class Dimension(BaseModel):
    """A grouping column (optionally truncated to a time grain)."""

    table: Ident
    column: Ident
    time_grain: TimeGrain | None = None
    alias: Ident | None = None


class Measure(BaseModel):
    """Either a named metric from the semantic layer, or a simple aggregate over one column."""

    metric: Ident | None = Field(None, description="Named metric, e.g. 'revenue'. Preferred.")
    func: Literal["sum", "avg", "min", "max", "count", "count_distinct"] | None = None
    table: Ident | None = None
    column: Ident | None = None
    alias: Ident | None = None


class Column(BaseModel):
    """A plain (non-aggregated) column to return."""

    table: Ident
    column: Ident
    alias: Ident | None = None


class Filter(BaseModel):
    table: Ident
    column: Ident
    op: Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in", "between", "contains"]
    value: Scalar | list[Scalar]


class OrderBy(BaseModel):
    key: Ident = Field(description="Output alias (or column name) to sort by.")
    direction: Literal["asc", "desc"] = "asc"


class QueryPlan(BaseModel):
    """Use `dimensions`+`measures` for aggregations, or `columns` for row-level lists (not both)."""

    dimensions: list[Dimension] = []
    measures: list[Measure] = []
    columns: list[Column] = []
    filters: list[Filter] = []
    order_by: list[OrderBy] = []
    limit: int | None = Field(None, ge=1)


# --- output naming (shared by validator and compiler) ---------------------------------------
def dim_alias(d: Dimension) -> str:
    return d.alias or (f"{d.column}_{d.time_grain}" if d.time_grain else d.column)


def measure_alias(m: Measure) -> str:
    return m.alias or m.metric or f"{m.func}_{m.column}"


def column_alias(c: Column) -> str:
    return c.alias or c.column


def output_names(plan: QueryPlan) -> list[str]:
    if plan.columns:
        return [column_alias(c) for c in plan.columns]
    return [dim_alias(d) for d in plan.dimensions] + [measure_alias(m) for m in plan.measures]


def with_default_order(plan: QueryPlan) -> QueryPlan:
    """Give an aggregation without `order_by` a sensible, deterministic order (SQL guarantees none otherwise).

    - grouped by time (and no `limit`): chronological, then the other dimensions, so series read in time order;
    - otherwise: the first measure, largest first, so rankings and top-N read top down.
    An explicit `order_by` and row listings (`columns`) are left as they are.
    """
    if plan.order_by or not plan.dimensions:
        return plan
    time_dims = [d for d in plan.dimensions if d.time_grain]
    if time_dims and plan.limit is None:
        others = [d for d in plan.dimensions if not d.time_grain]
        order = [OrderBy(key=dim_alias(d)) for d in [*time_dims, *others]]
    elif plan.measures:
        order = [OrderBy(key=measure_alias(plan.measures[0]), direction="desc")]
    else:
        order = [OrderBy(key=dim_alias(d)) for d in plan.dimensions]
    return plan.model_copy(update={"order_by": order})
