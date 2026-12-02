"""Chart agent: theme loading, spec validation, Plotly rendering, and run() with a scripted fake model."""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from agent.chart import ChartAgent, ChartAgentIn
from base.prompt import PromptRegistry
from base.theme import ChartTheme, ThemeError, load_chart_theme
from config import Settings
from fakes import scripted, tool_call
from util.chart import (ChartLimits, ChartSpec, build_figure, check_size, prepare_frame, render_figure, repair_spec,
                        validate_spec)
from util.profile import frame_from_rows

COLUMNS = ["month", "region", "revenue", "orders"]
THEME = ChartTheme(colorway=["#111111", "#222222", "#333333"], sequential=["#000000", "#FFFFFF"], height=321)


def sales_rows() -> list[dict[str, Any]]:
    rows = []
    for m in range(1, 7):
        rows.append({"month": date(2026, m, 1), "region": "North", "revenue": Decimal(100), "orders": 10})
        rows.append({"month": date(2026, m, 1), "region": "South", "revenue": Decimal(25 * m), "orders": m})
    return rows


def df():
    return frame_from_rows(COLUMNS, sales_rows())


def make_agent(script, **overrides: Any):
    chat = scripted(script)
    settings = Settings(_env_file=None, **overrides)
    return ChartAgent(chat=chat, prompt=PromptRegistry(), settings=settings), chat


def drawn(out, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The figure for the agent's spec, drawn as the API does: from the spec and the same rows."""
    return render_figure(out.charts[0], COLUMNS, rows, THEME, max_transforms=6)


# ---------------------------------------------------------------------------
# base.theme
# ---------------------------------------------------------------------------

def test_default_theme_file_loads():
    theme = load_chart_theme(Settings(_env_file=None).chart_theme_path)
    assert theme.colorway and theme.sequential


def test_theme_errors_name_the_file(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("colorway: ['not-a-colour']\nsequential: ['#000', '#fff']\n")
    with pytest.raises(ThemeError, match="bad.yaml"):
        load_chart_theme(bad)
    with pytest.raises(ThemeError, match="not found"):
        load_chart_theme(tmp_path / "missing.yaml")


# ---------------------------------------------------------------------------
# util.chart
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec, problem", [
    (ChartSpec(chart_type="line", title="t", x="month", y=["profit"]), "unknown column"),
    (ChartSpec(chart_type="bar", title="t", x="month", y=["region"]), "must be numeric"),
    (ChartSpec(chart_type="bar", title="t", x="month"), "needs at least one `y`"),
    (ChartSpec(chart_type="line", title="t", x="month", y=["revenue", "orders"], color="region"), "not both"),
    (ChartSpec(chart_type="histogram", title="t", x="region"), "must be numeric"),
    (ChartSpec(chart_type="heatmap", title="t", x="month", y=["region"]), "heatmap needs"),
    (ChartSpec(chart_type="bar", title="t", x="region", y=["revenue"], top_n=1), "`top_n` needs `sort`"),
])
def test_validate_rejects(spec, problem):
    assert any(problem in e for e in validate_spec(spec, df(), ChartLimits()))


def test_prepare_aggregates_sorts_and_cuts():
    spec = ChartSpec(chart_type="bar", title="t", x="region", y=["revenue"], aggregate="sum", sort="desc", top_n=1)
    data = prepare_frame(spec, df())
    assert data.to_dict("records") == [{"region": "North", "revenue": 600.0}]


def test_pie_slice_limit():
    spec = ChartSpec(chart_type="pie", title="t", x="month", y=["revenue"])
    assert "slices" in check_size(spec, prepare_frame(spec, df()), ChartLimits(max_pie_slices=4))[0]


@pytest.mark.parametrize("spec", [
    ChartSpec(chart_type="line", title="t", x="month", y=["revenue"], color="region"),
    ChartSpec(chart_type="bar", title="t", x="region", y=["revenue", "orders"], aggregate="sum", orientation="h",
              x_title="Region"),
    ChartSpec(chart_type="area", title="t", x="month", y=["revenue"], color="region"),
    ChartSpec(chart_type="scatter", title="t", x="orders", y=["revenue"]),
    ChartSpec(chart_type="pie", title="t", x="region", y=["revenue"]),
    ChartSpec(chart_type="histogram", title="t", x="revenue"),
    ChartSpec(chart_type="box", title="t", x="region", y=["revenue"]),
    ChartSpec(chart_type="heatmap", title="t", x="month", y=["region"], z="revenue"),
])
def test_every_chart_type_renders_with_theme(spec):
    assert validate_spec(spec, df(), ChartLimits()) == []
    fig = build_figure(spec, prepare_frame(spec, df()), THEME)
    layout = fig["layout"]
    assert fig["data"]
    assert layout["colorway"] == THEME.colorway and layout["height"] == 321
    assert layout["title"]["text"] == "t"


def test_horizontal_bar_puts_category_title_on_y_axis():
    spec = ChartSpec(chart_type="bar", title="t", x="region", y=["revenue"], orientation="h", x_title="Region")
    fig = build_figure(spec, prepare_frame(spec, df()), THEME)
    assert fig["layout"]["yaxis"]["title"]["text"] == "Region"


# ---------------------------------------------------------------------------
# ChartAgent.run
# ---------------------------------------------------------------------------

async def test_run_returns_only_the_validated_spec():
    plan = {"chart_type": "line", "title": "Doanh thu theo tháng", "x": "month", "y": ["revenue"], "color": "region"}
    agent, chat = make_agent([tool_call("ChartPlan", plan)], chart_sample_rows=2)

    out = await agent.run(ChartAgentIn(question="Vẽ doanh thu theo tháng", columns=COLUMNS, rows=sales_rows(),
                                       truncated=True))

    assert out.status == "ok"
    assert len(out.charts) == 1 and out.charts[0].chart_type == "line" and out.charts[0].color == "region"
    assert "figure" not in out.model_dump()  # no rendered figure, no copy of the data
    figure = drawn(out, sales_rows())
    assert {t["name"] for t in figure["data"]} == {"North", "South"}
    assert figure["layout"]["colorway"] == THEME.colorway
    assert out.caveats  # truncated data is reported
    # The model sees the column profile and 2 example rows, not all 12 rows.
    task_text = next(m.content for m in chat.seen[0] if isinstance(m, HumanMessage))
    assert task_text.count('"region": "') == 2


def test_blank_strings_mean_not_set():
    spec = ChartSpec(chart_type="line", title="t", x="month", y=["revenue", ""], color="", z=" ", x_title="")
    assert spec.color is None and spec.z is None and spec.x_title is None and spec.y == ["revenue"]


def test_repair_drops_an_unknown_color_but_not_an_unknown_axis():
    spec = ChartSpec(chart_type="line", title="t", x="month", y=["revenue"], color="year")
    repaired, notes = repair_spec(spec, df())
    assert repaired.color is None and "'year'" in notes[0]
    axis = ChartSpec(chart_type="line", title="t", x="year", y=["revenue"])
    assert repair_spec(axis, df()) == (axis, [])


async def test_run_draws_one_series_when_color_column_is_missing():
    plan = {"chart_type": "line", "title": "Orders", "x": "month", "y": ["orders"], "color": "year", "aggregate": "sum"}
    agent, _ = make_agent([tool_call("ChartPlan", plan)])
    out = await agent.run(ChartAgentIn(question="Chart orders by month", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "ok" and out.charts[0].color is None and len(drawn(out, sales_rows())["data"]) == 1
    assert "could not be split by 'year'" in out.caveats[0]


async def test_run_derives_columns_for_a_year_over_year_chart():
    plan = {"chart_type": "line", "title": "Orders by month", "x": "m", "y": ["orders"], "color": "year",
            "aggregate": "sum",
            "transforms": [{"op": "year", "column": "month", "name": "year"},
                           {"op": "month", "column": "month", "name": "m"}]}
    agent, _ = make_agent([tool_call("ChartPlan", plan)])
    rows = [{**r, "month": date(2025 + i % 2, r["month"].month, 1)} for i, r in enumerate(sales_rows())]
    out = await agent.run(ChartAgentIn(question="Compare orders per month, 2025 vs 2026", columns=COLUMNS, rows=rows))
    assert out.status == "ok" and out.caveats == []
    assert {t["name"] for t in drawn(out, rows)["data"]} == {"2025", "2026"}


async def test_run_feeds_transform_errors_back():
    bad = {"chart_type": "line", "title": "t", "x": "y", "y": ["revenue"],
           "transforms": [{"op": "year", "column": "region", "name": "y"}]}
    good = {"chart_type": "line", "title": "t", "x": "month", "y": ["revenue"]}
    agent, chat = make_agent([tool_call("ChartPlan", bad, "c1"), tool_call("ChartPlan", good, "c2")])
    out = await agent.run(ChartAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "ok"
    assert "'year' needs a date column; 'region' is" in chat.seen[1][-1].content


async def test_run_feeds_validation_errors_back():
    bad = {"chart_type": "bar", "title": "t", "x": "month", "y": ["region"]}
    good = {"chart_type": "bar", "title": "t", "x": "region", "y": ["revenue"], "aggregate": "sum"}
    agent, chat = make_agent([tool_call("ChartPlan", bad), tool_call("ChartPlan", good)])

    out = await agent.run(ChartAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))

    assert out.status == "ok" and out.charts[0].x == "region"
    retry = chat.seen[1][-1].content
    assert "must be numeric" in retry and "Return a corrected spec" in retry


async def test_run_gives_up_after_max_attempts():
    bad = {"chart_type": "bar", "title": "t", "x": "nope", "y": ["revenue"]}
    agent, _ = make_agent([tool_call("ChartPlan", bad)] * 2, chart_max_attempts=2)
    out = await agent.run(ChartAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "error" and "unknown column" in out.message


async def test_run_refuses_unchartable():
    plan = {"chart_type": "bar", "title": "t", "unchartable": "Only one value."}
    agent, _ = make_agent([tool_call("ChartPlan", plan)])
    out = await agent.run(ChartAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "refused" and out.message == "Only one value."


async def test_run_without_rows_skips_llm():
    agent, chat = make_agent([])
    out = await agent.run(ChartAgentIn(question="q", columns=COLUMNS, rows=[]))
    assert out.status == "error" and chat.seen == []


def test_spec_from_settings():
    agent, _ = make_agent([], model_chart="openai:gpt-test")
    assert agent.spec.name == "chart" and agent.spec.model.primary == "openai:gpt-test"
