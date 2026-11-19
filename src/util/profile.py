"""Deterministic dataset profiling with pandas.

The analyse agent must not reason over raw rows: LLMs are slow and unreliable at arithmetic over tables,
and large tables waste context. This module turns a table into a compact, typed statistical profile
(per-column stats, trends, correlations, outliers, concentration) that the LLM interprets instead.
Everything here is pure: same rows in, same profile out.
"""

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

ColumnKind = Literal["numeric", "datetime", "boolean", "categorical"]

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?([+-]\d{2}:?\d{2}|Z)?)?$")
FLOAT_DIGITS = 4


@dataclass(frozen=True)
class ProfileLimits:
    """Bounds that keep the profile small regardless of the table size."""
    top_k: int = 5                       # top categories / contributors listed per column
    max_categories: int = 50             # categorical columns with more distinct values are treated as IDs
    max_trend_pairs: int = 6             # (time column, measure) pairs analysed as trends
    max_contribution_pairs: int = 6      # (dimension, measure) pairs analysed for concentration
    max_outlier_examples: int = 3
    min_abs_correlation: float = 0.5     # weaker correlations are omitted
    flat_trend_pct: float = 5.0          # total fitted change below this % of the mean counts as "flat"


class NumericStats(BaseModel):
    count: int
    missing: int
    sum: float
    mean: float | None
    median: float | None
    std: float | None
    min: float | None
    p25: float | None
    p75: float | None
    max: float | None


class CategoryCount(BaseModel):
    value: str
    count: int
    share_pct: float


class CategoricalStats(BaseModel):
    count: int
    missing: int
    unique: int
    top: list[CategoryCount]


class DatetimeStats(BaseModel):
    count: int
    missing: int
    min: str | None
    max: str | None
    span_days: int | None
    unique: int


class ColumnProfile(BaseModel):
    name: str
    kind: ColumnKind
    numeric: NumericStats | None = None
    categorical: CategoricalStats | None = None
    datetime: DatetimeStats | None = None


class Trend(BaseModel):
    """`measure` summed per distinct value of `time_column`, in time order."""
    time_column: str
    measure: str
    periods: int
    first_period: str
    first_value: float
    last_period: str
    last_value: float
    change_pct: float | None          # last vs first; None when the first value is 0
    slope_per_period: float           # least-squares slope over period index
    direction: Literal["up", "down", "flat"]
    peak_period: str
    peak_value: float
    trough_period: str
    trough_value: float


class Correlation(BaseModel):
    a: str
    b: str
    pearson: float


class Outliers(BaseModel):
    column: str
    count: int
    lower_bound: float
    upper_bound: float
    examples: list[float]


class Contributor(BaseModel):
    value: str
    total: float
    share_pct: float


class Contribution(BaseModel):
    """How `measure` is distributed over the values of `dimension`."""
    dimension: str
    measure: str
    total: float
    groups: int
    top: list[Contributor]
    top_share_pct: float              # combined share of the listed top contributors


class DatasetProfile(BaseModel):
    row_count: int
    columns: list[ColumnProfile]
    trends: list[Trend] = []
    correlations: list[Correlation] = []
    outliers: list[Outliers] = []
    contributions: list[Contribution] = []


# ---------------------------------------------------------------------------
# Building a typed DataFrame from query rows
# ---------------------------------------------------------------------------

def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, Decimal, np.number)) and not isinstance(v, (bool, np.bool_))


def _coerce(s: pd.Series) -> pd.Series:
    """Give a column a real dtype: DB rows arrive as Decimal / date / ISO strings in object columns."""
    values = s.dropna()
    if values.empty or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    if values.map(_is_number).all():
        return pd.to_numeric(s, errors="coerce").astype("float64")
    if values.map(lambda v: isinstance(v, (date, datetime))).all() or values.map(
            lambda v: isinstance(v, str) and bool(ISO_DATE.match(v))).all():
        parsed = pd.to_datetime(s, errors="coerce", utc=False, format="mixed")
        if parsed.notna().sum() == len(values):
            return parsed
    return s


def frame_from_rows(columns: list[str], rows: list[dict[str, Any]]) -> pd.DataFrame:
    """DataFrame with the given column order and coerced dtypes. Missing keys become NaN."""
    df = pd.DataFrame.from_records(rows, columns=columns)
    return df.apply(_coerce)


def column_kind(s: pd.Series) -> ColumnKind:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "categorical"


# ---------------------------------------------------------------------------
# JSON-friendly scalars
# ---------------------------------------------------------------------------

def num(x: Any) -> float | None:
    """Rounded Python float, or None for NaN/inf/missing."""
    if x is None:
        return None
    f = float(x)
    return round(f, FLOAT_DIGITS) if math.isfinite(f) else None


def label(v: Any) -> str:
    if isinstance(v, pd.Timestamp):
        return v.date().isoformat() if v == v.normalize() else v.isoformat()
    return str(v)


def jsonable(v: Any) -> Any:
    """Convert a pandas/numpy cell to a plain JSON value."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, (pd.Timestamp, date, datetime)):
        return label(pd.Timestamp(v))
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if _is_number(v):
        return num(v)
    return str(v)


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: jsonable(v) for k, v in r.items()} for r in df.to_dict("records")]


# ---------------------------------------------------------------------------
# Per-column statistics
# ---------------------------------------------------------------------------

def numeric_stats(s: pd.Series) -> NumericStats:
    v = s.dropna()
    return NumericStats(
        count=len(v), missing=int(s.isna().sum()), sum=num(v.sum()) or 0.0,
        mean=num(v.mean()), median=num(v.median()), std=num(v.std()) if len(v) > 1 else None,
        min=num(v.min()), p25=num(v.quantile(0.25)), p75=num(v.quantile(0.75)), max=num(v.max()),
    )


def categorical_stats(s: pd.Series, top_k: int) -> CategoricalStats:
    v = s.dropna().astype(str)
    counts = v.value_counts()
    return CategoricalStats(
        count=len(v), missing=int(s.isna().sum()), unique=int(counts.size),
        top=[CategoryCount(value=k, count=int(c), share_pct=num(c / len(v) * 100) or 0.0)
             for k, c in counts.head(top_k).items()],
    )


def datetime_stats(s: pd.Series) -> DatetimeStats:
    v = s.dropna()
    lo, hi = (v.min(), v.max()) if len(v) else (None, None)
    return DatetimeStats(
        count=len(v), missing=int(s.isna().sum()), unique=int(v.nunique()),
        min=label(lo) if lo is not None else None, max=label(hi) if hi is not None else None,
        span_days=(hi - lo).days if lo is not None else None,
    )


def profile_column(s: pd.Series, limits: ProfileLimits) -> ColumnProfile:
    kind = column_kind(s)
    name = str(s.name)
    if kind == "numeric":
        return ColumnProfile(name=name, kind=kind, numeric=numeric_stats(s))
    if kind == "datetime":
        return ColumnProfile(name=name, kind=kind, datetime=datetime_stats(s))
    return ColumnProfile(name=name, kind=kind, categorical=categorical_stats(s, limits.top_k))


# ---------------------------------------------------------------------------
# Cross-column analyses
# ---------------------------------------------------------------------------

def trend(df: pd.DataFrame, time_col: str, measure: str, flat_trend_pct: float) -> Trend | None:
    series = df[[time_col, measure]].dropna().groupby(time_col)[measure].sum().sort_index()
    if len(series) < 2:
        return None
    values = series.to_numpy(dtype="float64")
    slope = float(np.polyfit(np.arange(len(values)), values, 1)[0])
    mean = float(np.mean(values))
    fitted_change_pct = abs(slope * (len(values) - 1)) / abs(mean) * 100 if mean else math.inf
    direction = "flat" if fitted_change_pct < flat_trend_pct else ("up" if slope > 0 else "down")
    first, last = values[0], values[-1]
    return Trend(
        time_column=time_col, measure=measure, periods=len(values),
        first_period=label(series.index[0]), first_value=num(first) or 0.0,
        last_period=label(series.index[-1]), last_value=num(last) or 0.0,
        change_pct=num((last - first) / abs(first) * 100) if first else None,
        slope_per_period=num(slope) or 0.0, direction=direction,
        peak_period=label(series.idxmax()), peak_value=num(series.max()) or 0.0,
        trough_period=label(series.idxmin()), trough_value=num(series.min()) or 0.0,
    )


def correlations(df: pd.DataFrame, numeric_cols: list[str], min_abs: float) -> list[Correlation]:
    if len(numeric_cols) < 2 or len(df) < 3:
        return []
    matrix = df[numeric_cols].corr(method="pearson")
    out = [
        Correlation(a=a, b=b, pearson=num(r) or 0.0)
        for i, a in enumerate(numeric_cols) for b in numeric_cols[i + 1:]
        if (r := matrix.loc[a, b]) == r and abs(r) >= min_abs  # r == r filters NaN
    ]
    return sorted(out, key=lambda c: -abs(c.pearson))


def outliers(s: pd.Series, max_examples: int) -> Outliers | None:
    """Tukey fences: values beyond 1.5 * IQR from the quartiles."""
    v = s.dropna()
    if len(v) < 4:
        return None
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    out = v[(v < lo) | (v > hi)]
    if out.empty:
        return None
    extreme = out.reindex((out - v.median()).abs().sort_values(ascending=False).index)
    return Outliers(column=str(s.name), count=len(out), lower_bound=num(lo) or 0.0, upper_bound=num(hi) or 0.0,
                    examples=[num(x) or 0.0 for x in extreme.head(max_examples)])


def contribution(df: pd.DataFrame, dimension: str, measure: str, top_k: int) -> Contribution | None:
    grouped = df.groupby(df[dimension].astype(str), dropna=True)[measure].sum().sort_values(ascending=False)
    total = float(grouped.sum())
    if len(grouped) < 2 or total == 0:
        return None
    top = [Contributor(value=k, total=num(v) or 0.0, share_pct=num(v / total * 100) or 0.0)
           for k, v in grouped.head(top_k).items()]
    return Contribution(dimension=dimension, measure=measure, total=num(total) or 0.0, groups=len(grouped),
                        top=top, top_share_pct=num(sum(c.share_pct for c in top)) or 0.0)


def profile_frame(df: pd.DataFrame, limits: ProfileLimits = ProfileLimits()) -> DatasetProfile:
    columns = [profile_column(df[c], limits) for c in df.columns]
    numeric = [c.name for c in columns if c.kind == "numeric"]
    times = [c.name for c in columns if c.kind == "datetime"]
    dimensions = [c.name for c in columns
                  if c.kind in ("categorical", "boolean")
                  and c.categorical is not None and 1 < c.categorical.unique <= limits.max_categories]

    trend_pairs = [(t, m) for t in times for m in numeric][:limits.max_trend_pairs]
    contribution_pairs = [(d, m) for d in dimensions for m in numeric][:limits.max_contribution_pairs]
    return DatasetProfile(
        row_count=len(df),
        columns=columns,
        trends=[t for p in trend_pairs if (t := trend(df, *p, limits.flat_trend_pct))],
        correlations=correlations(df, numeric, limits.min_abs_correlation),
        outliers=[o for m in numeric if (o := outliers(df[m], limits.max_outlier_examples))],
        contributions=[c for p in contribution_pairs if (c := contribution(df, *p, limits.top_k))],
    )
