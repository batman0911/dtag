"""Structured chart spec -> validated -> Plotly figure. Deterministic; no LLM here.

The chart agent's LLM only chooses *what* to draw (a `ChartSpec`); the agent checks the spec against the actual
data and returns the spec alone. `render_figure` turns that spec plus the same rows into a Plotly figure styled with
the injected `ChartTheme`, wherever a figure is shown: the figure (with its copy of the data) never enters agent
state, and colours never come from the model.
"""

import json
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field, field_validator

from base.theme import ChartTheme
from util.profile import column_kind, frame_from_rows
from util.transform import Transform, TransformError, apply_transforms

ChartType = Literal["bar", "line", "area", "scatter", "pie", "histogram", "box", "heatmap"]
Aggregate = Literal["none", "sum", "mean", "count"]


@dataclass(frozen=True)
class ChartLimits:
    max_points: int = 5000      # rows plotted after preparation
    max_pie_slices: int = 8
    max_series: int = 12        # distinct values of `color`
    max_transforms: int = 6     # data transforms applied before drawing


class ChartSpec(BaseModel):
    """What to draw. Column names must match the dataset, or a column derived by `transforms`."""

    transforms: list[Transform] = Field(default_factory=list, description=(
        "Data preparation applied in order BEFORE drawing; each derived column can be used in x/y/color. "
        "Use it when the chart needs a column the dataset does not have but can be derived (year/month of a "
        "date, running total, % change, share, rank, a row filter). Empty when the data fits as is."))
    chart_type: ChartType = Field(description=(
        "bar: compare categories; line: trend over time/ordered x; area: cumulative/stacked trend; "
        "scatter: relation between two numeric columns; pie: share of a whole (few categories); "
        "histogram: distribution of one numeric column; box: distribution per category; "
        "heatmap: a numeric value over two dimensions."))
    title: str = Field(description="Short chart title, in the user's language.")
    x: str | None = Field(None, description=(
        "Column for the x axis (bar/line/area/scatter/box/heatmap), pie slice labels, or the histogram value."))
    y: list[str] = Field(default_factory=list, description=(
        "Numeric column(s) for the y axis / pie values / box values. Several columns = several series. "
        "For heatmap: exactly one column, the second dimension. Empty for histogram."))
    color: str | None = Field(None, description=(
        "Column whose values split the data into series (one colour each). Not combinable with several `y`."))
    z: str | None = Field(None, description="Heatmap only: the numeric value column.")
    aggregate: Aggregate = Field("none", description=(
        "Combine rows with the same x (and color) before drawing. 'none' when the data is already one row "
        "per point, as usual for aggregated query results."))
    orientation: Literal["v", "h"] = Field("v", description="Bar only: 'h' for long category labels.")
    barmode: Literal["group", "stack"] = Field("group", description="Bar/area with several series.")
    sort: Literal["none", "asc", "desc"] = Field("none", description=(
        "Sort by the first y value (bar/pie). Line/area are always sorted by x."))
    top_n: int | None = Field(None, ge=1, description="Keep only the first N rows after sorting.")
    x_title: str | None = Field(None, description="Axis title; defaults to the column name.")
    y_title: str | None = None

    # Under constrained decoding small models write "" for "not set"; treat it as not set.
    @field_validator("x", "color", "z", "x_title", "y_title", mode="before")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        return value if not isinstance(value, str) or value.strip() else None

    @field_validator("y", mode="before")
    @classmethod
    def _drop_blank_y(cls, value: list[str]) -> list[str]:
        return [v for v in value if not isinstance(v, str) or v.strip()] if isinstance(value, list) else value


def _kind(df: pd.DataFrame, col: str) -> str:
    return column_kind(df[col])


def _check_shape(spec: ChartSpec, df: pd.DataFrame) -> list[str]:
    """Which columns each chart type needs, and their kinds."""
    t = spec.chart_type
    if t != "box" and not spec.x:
        return [f"{t} needs `x`"]
    if t == "histogram":
        errors = ["histogram takes no `y`; put the value column in `x`"] if spec.y else []
        if _kind(df, spec.x) != "numeric":
            errors.append(f"histogram `x` must be numeric; {spec.x} is {_kind(df, spec.x)}")
        return errors
    if t == "heatmap":
        if len(spec.y) != 1 or not spec.z:
            return ["heatmap needs `x`, exactly one `y` (second dimension) and `z` (value)"]
        return [] if _kind(df, spec.z) == "numeric" else [f"heatmap `z` must be numeric; {spec.z} is {_kind(df, spec.z)}"]
    if spec.aggregate == "count":
        return []
    if not spec.y:
        return [f"{t} needs at least one `y` column (or aggregate='count')"]
    errors = [f"`y` column {c} must be numeric; it is {_kind(df, c)}" for c in spec.y if _kind(df, c) != "numeric"]
    if t == "pie" and len(spec.y) > 1:
        errors.append("pie takes exactly one `y` (the values)")
    if t == "scatter" and _kind(df, spec.x) not in ("numeric", "datetime"):
        errors.append(f"scatter `x` must be numeric or a date; {spec.x} is {_kind(df, spec.x)}")
    return errors


def _check_options(spec: ChartSpec, df: pd.DataFrame, limits: ChartLimits) -> list[str]:
    """Options that only make sense in some combinations."""
    rules = [
        (bool(spec.color) and len(spec.y) > 1, "use either several `y` columns or `color`, not both"),
        (bool(spec.color) and df[spec.color].nunique() > limits.max_series,
         f"`color` {spec.color} has more than {limits.max_series} values; pick another column"),
        (spec.aggregate != "none" and spec.chart_type in ("histogram", "box", "scatter"),
         f"{spec.chart_type} plots raw values; set aggregate='none'"),
        (spec.top_n is not None and spec.sort == "none", "`top_n` needs `sort` asc or desc"),
        (bool(spec.z) and spec.chart_type != "heatmap", "`z` is only for heatmap"),
    ]
    return [msg for broken, msg in rules if broken]


def repair_spec(spec: ChartSpec, df: pd.DataFrame) -> tuple[ChartSpec, list[str]]:
    """Fix mistakes that have one safe meaning, and say what changed (as caveats for the user).

    Only optional parts are repaired: an unknown `color` column is dropped, which still draws the requested
    measure, just as one series. Unknown `x` / `y` / `z` are left for `validate_spec` to send back.
    """
    if spec.color and spec.color not in df.columns:
        note = f"The series could not be split by '{spec.color}' (no such column); one series is shown."
        return spec.model_copy(update={"color": None}), [note]
    return spec, []


def validate_spec(spec: ChartSpec, df: pd.DataFrame, limits: ChartLimits) -> list[str]:
    """Problems the LLM can fix, as actionable messages. Empty list = drawable."""
    used = [c for c in (spec.x, spec.color, spec.z, *spec.y) if c]
    unknown = [c for c in used if c not in df.columns]
    if unknown:
        return [f"unknown column(s) {unknown}; available: {list(df.columns)}"]
    return _check_shape(spec, df) + _check_options(spec, df, limits)


def prepare_frame(spec: ChartSpec, df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate, sort and cut the data exactly as the spec says."""
    data = df
    keys = [c for c in (spec.x, spec.color) if c]
    if spec.aggregate == "count":
        data = data.groupby(keys, dropna=True).size().rename("count").reset_index()
    elif spec.aggregate != "none":
        data = data.groupby(keys, dropna=True)[spec.y].agg(spec.aggregate).reset_index()

    value = value_columns(spec)[0] if value_columns(spec) else None
    if spec.chart_type in ("line", "area") and spec.x:
        data = data.sort_values(spec.x)
    elif spec.sort != "none" and value:
        data = data.sort_values(value, ascending=spec.sort == "asc")
    return data.head(spec.top_n) if spec.top_n else data


def value_columns(spec: ChartSpec) -> list[str]:
    return ["count"] if spec.aggregate == "count" else spec.y


def check_size(spec: ChartSpec, data: pd.DataFrame, limits: ChartLimits) -> list[str]:
    if len(data) > limits.max_points:
        return [f"{len(data)} points to plot (max {limits.max_points}); aggregate the data or set sort + top_n"]
    if spec.chart_type == "pie" and spec.x and data[spec.x].nunique() > limits.max_pie_slices:
        return [f"pie would have {data[spec.x].nunique()} slices (max {limits.max_pie_slices}); "
                "set sort='desc' + top_n, or use a bar chart"]
    return []


@dataclass(frozen=True)
class CheckedChart:
    """A spec after transforms and repairs, with the problems left for the LLM to fix (empty = drawable)."""
    spec: ChartSpec
    errors: list[str]
    repairs: list[str]  # caveats for the user about what was repaired


def check_chart(spec: ChartSpec, df: pd.DataFrame, limits: ChartLimits) -> CheckedChart:
    """The whole check of an LLM-written spec against the data: transforms, repairs, validation, size."""
    try:
        shaped, applied = apply_transforms(df, spec.transforms, limits.max_transforms)
    except TransformError as e:
        return CheckedChart(spec, [str(e)], [])
    spec, repairs = repair_spec(spec.model_copy(update={"transforms": applied}), shaped)
    errors = validate_spec(spec, shaped, limits)
    if not errors:
        errors = check_size(spec, prepare_frame(spec, shaped), limits)
    return CheckedChart(spec, errors, repairs)


def _draw(spec: ChartSpec, data: pd.DataFrame, theme: ChartTheme) -> go.Figure:
    t, ys = spec.chart_type, value_columns(spec)
    y: str | list[str] | None = ys[0] if len(ys) == 1 else (ys or None)
    common: dict[str, Any] = {"title": spec.title, "color_discrete_sequence": theme.colorway}
    if t == "bar":
        x_arg, y_arg = (y, spec.x) if spec.orientation == "h" else (spec.x, y)
        return px.bar(data, x=x_arg, y=y_arg, color=spec.color, orientation=spec.orientation,
                      barmode=spec.barmode, **common)
    if t == "line":
        return px.line(data, x=spec.x, y=y, color=spec.color, markers=True, **common)
    if t == "area":
        return px.area(data, x=spec.x, y=y, color=spec.color, **common)
    if t == "scatter":
        return px.scatter(data, x=spec.x, y=y, color=spec.color, **common)
    if t == "pie":
        return px.pie(data, names=spec.x, values=ys[0], **common)
    if t == "histogram":
        return px.histogram(data, x=spec.x, color=spec.color, **common)
    if t == "box":
        return px.box(data, x=spec.x, y=y, color=spec.color, **common)
    return px.density_heatmap(data, x=spec.x, y=spec.y[0], z=spec.z, histfunc="sum", title=spec.title,
                              color_continuous_scale=theme.sequential)


def apply_theme(fig: go.Figure, theme: ChartTheme) -> go.Figure:
    fig.update_layout(
        template=theme.template, colorway=theme.colorway, height=theme.height,
        font={"family": theme.font.family, "size": theme.font.size, "color": theme.font.color},
        title={"font": {"size": theme.title_font_size}},
        paper_bgcolor=theme.paper_bgcolor, plot_bgcolor=theme.plot_bgcolor,
        margin=theme.margin.model_dump(),
    )
    axis = {"gridcolor": theme.grid_color, "linecolor": theme.axis_line_color, "showline": True}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def build_figure(spec: ChartSpec, data: pd.DataFrame, theme: ChartTheme) -> dict[str, Any]:
    """Plotly figure as plain JSON (`data` + `layout`), ready for Plotly.js or `plotly.io.from_json`."""
    fig = apply_theme(_draw(spec, data, theme), theme)
    # x_title names the category axis, which is the vertical one on a horizontal bar chart.
    swap = spec.chart_type == "bar" and spec.orientation == "h"
    if spec.x_title:
        (fig.update_yaxes if swap else fig.update_xaxes)(title_text=spec.x_title)
    if spec.y_title:
        (fig.update_xaxes if swap else fig.update_yaxes)(title_text=spec.y_title)
    return json.loads(fig.to_json())


def render_figure(spec: ChartSpec, columns: list[str], rows: list[dict[str, Any]], theme: ChartTheme,
                  max_transforms: int) -> dict[str, Any]:
    """The Plotly figure for a spec the chart agent validated against these rows: same transforms, same
    preparation, so the same chart. Raises TransformError / KeyError if the rows are not the ones it was made for."""
    shaped, _ = apply_transforms(frame_from_rows(columns, rows), spec.transforms, max_transforms)
    return build_figure(spec, prepare_frame(spec, shaped), theme)
