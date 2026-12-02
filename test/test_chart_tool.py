"""The shared chart tool: deterministic checks, numbering and caps (no LLM)."""

from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from base.tool_loop import build_tool_loop, run_tool_loop
from fakes import scripted, tool_call
from tool.chart import ChartBoard
from util.chart import ChartLimits, ChartSpec
from util.profile import frame_from_rows

COLUMNS = ["month", "region", "revenue"]
ROWS = [{"month": date(2026, m, 1), "region": r, "revenue": m * 10} for m in range(1, 4) for r in ("N", "S")]
LINE = {"chart_type": "line", "title": "t", "x": "month", "y": ["revenue"], "color": "region"}


def board(**overrides) -> ChartBoard:
    args = {"max_charts": 2, "max_calls": 4, **overrides}
    return ChartBoard(frame_from_rows(COLUMNS, ROWS), ChartLimits(), **args)


def test_the_tool_accepts_a_valid_chart_and_numbers_it():
    b = board(first_number=3)
    result = b.tool().invoke(LINE)
    assert result.status == "ok" and result.chart == 3 and b.charts == [ChartSpec(**LINE)]


def test_the_tool_returns_errors_to_fix():
    b = board()
    assert "unknown column" in b.tool().invoke({**LINE, "x": "nope"}).errors[0]
    assert b.charts == []


async def test_arguments_off_the_schema_go_back_to_the_model():
    b = board()
    loop = build_tool_loop(scripted([tool_call("draw_chart", {"chart_type": "sparkline", "title": "t"}),
                                     AIMessage("done")]), [b.tool()], "auto", False)
    result = await run_tool_loop(loop, [HumanMessage("chart it")], recursion_limit=10)
    reply = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert reply.status == "error" and "chart_type" in reply.content and b.calls == 0


def test_repairs_are_kept_as_caveats():
    b = board()
    result = b.submit(ChartSpec(**{**LINE, "color": "year"}))
    assert result.status == "ok" and result.notes and b.caveats == result.notes


def test_caps_on_charts_and_on_attempts():
    full = board(max_charts=1)
    full.submit(ChartSpec(**LINE))
    assert "chart limit reached" in full.submit(ChartSpec(**LINE)).errors[0]
    tired = board(max_calls=1)
    tired.submit(ChartSpec(**{**LINE, "x": "nope"}))
    assert "no chart attempts left" in tired.submit(ChartSpec(**LINE)).errors[0] and tired.charts == []
