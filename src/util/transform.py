"""Structured data transforms the chart agent may request before drawing. Deterministic pandas; no LLM here.

The LLM never writes code: it lists `Transform`s (derive a date part, a running total, a share, filter rows,
...) and this module applies them in order, checking each one and failing with an actionable message. The
result is a new DataFrame whose derived columns the chart spec can use like any other column, e.g.
year-over-year lines: `year` + `month` from a date column, then x=month, color=year.
"""

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from tool.dataframe import DataFrameToolError, Filter, FilterOp, apply_filters
from util.profile import column_kind

DATE_PARTS = ("year", "quarter", "month", "weekday")
WINDOW_OPS = ("cumsum", "pct_change", "diff", "rolling_mean")
GROUPED_OPS = (*WINDOW_OPS, "share", "rank")
TransformOp = Literal["year", "quarter", "month", "weekday",
                      "cumsum", "pct_change", "diff", "rolling_mean", "share", "rank", "filter"]


class TransformError(ValueError):
    pass


class Transform(BaseModel):
    """One step; flat on purpose (one schema for every op) so small models can fill it reliably."""

    op: TransformOp = Field(description=(
        "year ('2025'), quarter ('Q1'), month (1-12), weekday (1=Mon..7): part of a date `column`. "
        "cumsum (running total), pct_change (% vs previous row), diff (change vs previous row), "
        "rolling_mean (needs `window`): of a numeric `column`, in date order, per `by` group. "
        "share (% of the total, per `by` group), rank (1 = largest, per `by` group): of a numeric `column`. "
        "filter: keep rows where `column` `cmp` `value`."))
    column: str = Field(description="Existing column (or one derived by an earlier transform).")
    name: str | None = Field(None, description="Name of the new column. Default: '<column>_<op>'. Unused by filter.")
    by: list[str] = Field(default_factory=list, description=(
        "Window/share/rank ops: compute separately within each group of these columns (e.g. per year)."))
    order_by: str | None = Field(None, description=(
        "Window ops: column giving the row order. Default: the dataset's date column, if there is exactly one."))
    window: int | None = Field(None, ge=2, le=365, description="rolling_mean only: number of rows averaged.")
    cmp: FilterOp | None = Field(None, description="filter only: comparison operator.")
    value: Any = Field(None, description="filter only: value; a list for in/not_in, [low, high] for between.")


def apply_transforms(df: pd.DataFrame, transforms: list[Transform],
                     max_transforms: int) -> tuple[pd.DataFrame, list[Transform]]:
    """Apply `transforms` in order to a copy of `df`; also return them as applied (irrelevant fields cleared).
    Raises TransformError naming the step that failed."""
    if len(transforms) > max_transforms:
        raise TransformError(f"at most {max_transforms} transforms allowed, got {len(transforms)}")
    out, applied = df.copy(), []
    for i, t in enumerate(transforms, 1):
        try:
            t = relevant(t, out)
            out = _apply(out, t)
        except (TransformError, DataFrameToolError) as e:
            raise TransformError(f"transform {i} ({t.op} on '{t.column}'): {e}") from None
        applied.append(t)
    return out, applied


def relevant(t: Transform, df: pd.DataFrame) -> Transform:
    """Keep only the fields `t.op` uses. Constrained decoding makes small models fill every field, and a
    stray value changes the result silently: a cumsum `by` the date column restarts on every row."""
    grouped, window = t.op in GROUPED_OPS, t.op in WINDOW_OPS
    # Grouping by a column that is unique per row (or by the measure / the ordering) is never meaningful.
    useless = {t.column, t.order_by} | {c for c in t.by if c in df.columns and df[c].is_unique}
    return t.model_copy(update={
        "by": [c for c in t.by if c not in useless] if grouped else [],
        "order_by": t.order_by if window else None,
        "window": t.window if t.op == "rolling_mean" else None,
        "cmp": t.cmp if t.op == "filter" else None,
        "value": t.value if t.op == "filter" else None,
    })


def _apply(df: pd.DataFrame, t: Transform) -> pd.DataFrame:
    _require(df, [t.column, *t.by, *([t.order_by] if t.order_by else [])])
    if t.op == "filter":
        if t.cmp is None:
            raise TransformError("filter needs `cmp` and `value`")
        return apply_filters(df, [Filter(column=t.column, op=t.cmp, value=t.value)])

    name = t.name or f"{t.column}_{t.op}"
    if name in df.columns:
        raise TransformError(f"column '{name}' already exists; choose another `name`")
    kind = column_kind(df[t.column])
    if t.op in DATE_PARTS:
        if kind != "datetime":
            raise TransformError(f"'{t.op}' needs a date column; '{t.column}' is {kind}")
        return df.assign(**{name: _date_part(df[t.column], t.op)})
    if kind != "numeric":
        raise TransformError(f"'{t.op}' needs a numeric column; '{t.column}' is {kind}")
    if t.op in WINDOW_OPS:
        return _window(df, t, name)
    groups = df.groupby(t.by)[t.column] if t.by else df[t.column]
    if t.op == "share":
        total = groups.transform("sum") if t.by else df[t.column].sum()
        return df.assign(**{name: df[t.column] / total * 100})
    # Only rank is left: 1 = largest value.
    return df.assign(**{name: groups.rank(ascending=False, method="min")})


def _date_part(s: pd.Series, part: str) -> pd.Series:
    # year / quarter as text so they become discrete series (colours), not a continuous scale.
    if part == "year":
        return s.dt.year.astype(str)
    if part == "quarter":
        return "Q" + s.dt.quarter.astype(str)
    if part == "month":
        return s.dt.month
    return s.dt.day_of_week + 1  # weekday, Monday = 1


def _window(df: pd.DataFrame, t: Transform, name: str) -> pd.DataFrame:
    if t.op == "rolling_mean" and not t.window:
        raise TransformError("rolling_mean needs `window`")
    order = t.order_by or _single_date_column(df)
    data = df.sort_values(order) if order else df
    func = {
        "cumsum": lambda s: s.cumsum(),
        "pct_change": lambda s: s.pct_change() * 100,
        "diff": lambda s: s.diff(),
        "rolling_mean": lambda s: s.rolling(t.window, min_periods=1).mean(),
    }[t.op]
    series = data.groupby(t.by)[t.column] if t.by else data[t.column]
    return data.assign(**{name: series.transform(func)})


def _single_date_column(df: pd.DataFrame) -> str | None:
    dates = [c for c in df.columns if column_kind(df[c]) == "datetime"]
    return dates[0] if len(dates) == 1 else None


def _require(df: pd.DataFrame, columns: list[str]) -> None:
    unknown = [c for c in columns if c not in df.columns]
    if unknown:
        raise TransformError(f"unknown column(s) {unknown}; available: {list(df.columns)}")
