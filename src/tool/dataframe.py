"""Drill-down tools over one in-memory DataFrame, for the analyse agent.

The LLM sees a statistical profile, not the rows. When it needs a different cut (a breakdown by
another column, a filtered subset, a monthly roll-up) it calls these tools, and pandas computes the
answer. Results are capped at `max_rows`, so the raw table never leaks into the context wholesale.
Errors (unknown column, bad filter) come back in `error` instead of raising, so the agent can react.
"""

from typing import Any, Literal

import pandas as pd
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from tool.base import ToolResult
from util.profile import ColumnProfile, ProfileLimits, column_kind, profile_column, records

AggFunc = Literal["sum", "mean", "median", "min", "max", "count", "nunique", "std"]
TimeGrain = Literal["day", "week", "month", "quarter", "year"]
FilterOp = Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in", "between", "contains"]

PERIOD_FREQ: dict[TimeGrain, str] = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}


class DataFrameToolError(ValueError):
    pass


class Filter(BaseModel):
    column: str
    op: FilterOp
    value: Any = Field(description="Scalar; a list for in/not_in; [low, high] (inclusive) for between. "
                                   "Dates as 'YYYY-MM-DD'.")


class AggregateArgs(BaseModel):
    measure: str | None = Field(None, description="Column to aggregate. Omit to count rows.")
    func: AggFunc = "sum"
    group_by: list[str] = Field(default_factory=list, description="Columns to group by (may be empty).")
    time_grain: TimeGrain | None = Field(None, description="Bucket date columns in group_by to this grain.")
    filters: list[Filter] = Field(default_factory=list)
    sort: Literal["desc", "asc", "group"] = Field(
        "desc", description="Order by the value (desc/asc) or by the group columns (group, e.g. for time).")
    top_n: int = Field(10, ge=1, description="Max groups returned (capped by the tool).")


class AggregateResult(ToolResult):
    columns: list[str] = []
    rows: list[dict[str, Any]] = []
    total_groups: int = 0
    truncated: bool = False
    error: str | None = None


class DescribeArgs(BaseModel):
    column: str
    filters: list[Filter] = Field(default_factory=list)


class DescribeResult(ToolResult):
    matched_rows: int = 0
    profile: ColumnProfile | None = None
    error: str | None = None


def _check_columns(df: pd.DataFrame, names: list[str]) -> None:
    unknown = [n for n in names if n not in df.columns]
    if unknown:
        raise DataFrameToolError(f"unknown column(s) {unknown}; available: {list(df.columns)}")


def _cast(s: pd.Series, value: Any) -> Any:
    """Match filter values to the column's dtype (dates arrive from the model as strings)."""
    if isinstance(value, list):
        return [_cast(s, v) for v in value]
    if column_kind(s) == "datetime":
        stamp = pd.Timestamp(value)
        # DB timestamps are often tz-aware; a naive filter date is taken in the column's time zone.
        tz = getattr(s.dt, "tz", None)
        return stamp.tz_localize(tz) if tz is not None and stamp.tzinfo is None else stamp
    return value


def apply_filters(df: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    _check_columns(df, [f.column for f in filters])
    for f in filters:
        s = df[f.column]
        v = _cast(s, f.value)
        if f.op in ("in", "not_in", "between") and not isinstance(v, list):
            raise DataFrameToolError(f"filter '{f.op}' on {f.column} needs a list value")
        if f.op == "between" and len(v) != 2:
            raise DataFrameToolError(f"filter 'between' on {f.column} needs [low, high]")
        mask = {
            "=": lambda: s == v, "!=": lambda: s != v, ">": lambda: s > v, ">=": lambda: s >= v,
            "<": lambda: s < v, "<=": lambda: s <= v,
            "in": lambda: s.isin(v), "not_in": lambda: ~s.isin(v),
            "between": lambda: s.between(v[0], v[1], inclusive="both"),
            "contains": lambda: s.astype(str).str.contains(str(v), case=False, regex=False),
        }[f.op]()
        df = df[mask]
    return df


def aggregate(df: pd.DataFrame, args: AggregateArgs, max_rows: int) -> AggregateResult:
    _check_columns(df, args.group_by + ([args.measure] if args.measure else []))
    data = apply_filters(df, args.filters)
    keys: list[pd.Series] = []
    for g in args.group_by:
        s = data[g]
        if args.time_grain and column_kind(s) == "datetime":
            s = s.dt.to_period(PERIOD_FREQ[args.time_grain]).dt.start_time
        keys.append(s.rename(g))

    value_name = f"{args.func}_{args.measure}" if args.measure else "row_count"
    target = data[args.measure] if args.measure else data.index.to_series()
    func = args.func if args.measure else "count"
    if func in ("sum", "mean", "median", "std") and column_kind(target) != "numeric":
        raise DataFrameToolError(f"'{func}' needs a numeric column; {args.measure} is {column_kind(target)}")

    if keys:
        table = target.groupby(keys, dropna=True).agg(func).rename(value_name).reset_index()
    else:
        table = pd.DataFrame({value_name: [target.agg(func)]})

    if args.sort == "group" and args.group_by:
        table = table.sort_values(args.group_by)
    elif args.sort != "group":
        table = table.sort_values(value_name, ascending=args.sort == "asc")
    limit = min(args.top_n, max_rows)
    return AggregateResult(columns=list(table.columns), rows=records(table.head(limit)),
                           total_groups=len(table), truncated=len(table) > limit)


def describe(df: pd.DataFrame, args: DescribeArgs, limits: ProfileLimits) -> DescribeResult:
    _check_columns(df, [args.column])
    data = apply_filters(df, args.filters)
    return DescribeResult(matched_rows=len(data), profile=profile_column(data[args.column], limits))


def build_dataframe_tools(df: pd.DataFrame, max_rows: int, limits: ProfileLimits) -> list[BaseTool]:
    """Tools bound to `df` (one set per analysis run; `df` is never mutated)."""

    @tool("aggregate_data", args_schema=AggregateArgs)
    def aggregate_tool(**kwargs: Any) -> AggregateResult:
        """Group, filter and aggregate the dataset with pandas; returns a small result table.

        Use it for breakdowns the profile does not already contain: totals/averages by another column,
        a filtered subset, a roll-up by week/month/quarter/year, top-N or bottom-N groups.
        """
        try:
            return aggregate(df, AggregateArgs(**kwargs), max_rows)
        except (DataFrameToolError, TypeError, ValueError) as e:
            return AggregateResult(error=str(e))

    @tool("describe_data", args_schema=DescribeArgs)
    def describe_tool(**kwargs: Any) -> DescribeResult:
        """Descriptive statistics of one column, optionally on a filtered subset of rows.

        Numeric: count, sum, mean, median, std, min/max, quartiles. Text: distinct values and top values.
        Dates: min, max and span.
        """
        try:
            return describe(df, DescribeArgs(**kwargs), limits)
        except (DataFrameToolError, TypeError, ValueError) as e:
            return DescribeResult(error=str(e))

    return [aggregate_tool, describe_tool]
