"""KPI cards for a dashboard: the LLM picks *what* to measure (`KpiSpec`), pandas computes the value. No LLM here.

A KPI aggregates one column of the dataset. With `compare_by` (a date column) the value is that of the latest
period and is compared with the previous period, as a dashboard card usually shows ("this month, +5%").
"""

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from util.profile import column_kind, label, num

KpiAggregate = Literal["sum", "mean", "min", "max", "count", "nunique"]
NUMERIC_AGGREGATES = ("sum", "mean", "min", "max")


class KpiSpec(BaseModel):
    """One headline number. Column names must match the dataset."""

    label: str = Field(description="Short card label in the user's language, e.g. 'Doanh thu'.")
    aggregate: KpiAggregate = Field(description=(
        "sum/mean/min/max of a numeric `column`; count: number of rows (no column needed); "
        "nunique: number of distinct values of `column`."))
    column: str | None = Field(None, description="Column to aggregate; empty only for aggregate='count'.")
    compare_by: str | None = Field(None, description=(
        "Optional date column. When set, the value is the one of the latest period, compared with the previous "
        "period (e.g. last month vs the month before). Leave empty for a total over the whole table."))
    unit: str | None = Field(None, description="Optional unit shown after the value, e.g. '₫', '%', 'đơn'.")

    # Under constrained decoding small models write "" for "not set"; treat it as not set.
    @field_validator("column", "compare_by", "unit", mode="before")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        return value if not isinstance(value, str) or value.strip() else None


class Kpi(BaseModel):
    """A computed KPI card."""
    label: str
    value: float | None
    unit: str | None = None
    period: str | None = Field(None, description="The latest period the value covers, when compared.")
    previous: float | None = Field(None, description="Value of the previous period, when compared.")
    delta_pct: float | None = Field(None, description="Change vs the previous period, in percent.")


def validate_kpi(spec: KpiSpec, df: pd.DataFrame) -> list[str]:
    """Problems the LLM can fix, as actionable messages. Empty list = computable."""
    used = [c for c in (spec.column, spec.compare_by) if c]
    unknown = [c for c in used if c not in df.columns]
    if unknown:
        return [f"unknown column(s) {unknown}; available: {list(df.columns)}"]
    errors = []
    if spec.aggregate != "count" and not spec.column:
        errors.append(f"aggregate '{spec.aggregate}' needs a `column`")
    if spec.aggregate in NUMERIC_AGGREGATES and spec.column and column_kind(df[spec.column]) != "numeric":
        errors.append(f"'{spec.aggregate}' needs a numeric column; {spec.column} is {column_kind(df[spec.column])}")
    if spec.compare_by and column_kind(df[spec.compare_by]) != "datetime":
        errors.append(f"`compare_by` must be a date column; {spec.compare_by} is {column_kind(df[spec.compare_by])}")
    return errors


def _aggregate(spec: KpiSpec, df: pd.DataFrame) -> float | None:
    if spec.aggregate == "count":
        return float(len(df))
    if spec.aggregate == "nunique":
        return float(df[spec.column].nunique())
    return num(df[spec.column].agg(spec.aggregate)) if df[spec.column].notna().any() else None


def compute_kpi(spec: KpiSpec, df: pd.DataFrame) -> Kpi:
    """The KPI for a spec that `validate_kpi` accepted on this frame."""
    periods = sorted(df[spec.compare_by].dropna().unique()) if spec.compare_by else []
    if len(periods) < 2:  # nothing to compare with: the total over the table
        return Kpi(label=spec.label, value=_aggregate(spec, df), unit=spec.unit)
    latest, before = periods[-1], periods[-2]
    value = _aggregate(spec, df[df[spec.compare_by] == latest])
    previous = _aggregate(spec, df[df[spec.compare_by] == before])
    delta = num((value - previous) / abs(previous) * 100) if value is not None and previous else None
    return Kpi(label=spec.label, value=value, unit=spec.unit, period=label(pd.Timestamp(latest)),
               previous=previous, delta_pct=delta)
