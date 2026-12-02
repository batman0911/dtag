"""Analyse agent: pandas profile, drill-down tools, and run() with a scripted fake chat model (no network)."""

from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.analyse import AnalyseAgent, AnalyseAgentIn
from base.prompt import PromptRegistry
from base.tool_loop import resolve_tool_choice
from config import Settings
from fakes import ScriptedChatModel, scripted, tool_call
from tool.calculator import calculator_tool
from tool.dataframe import AggregateArgs, DescribeArgs, Filter, aggregate, build_dataframe_tools, describe
from util.profile import ProfileLimits, frame_from_rows, profile_frame

TODAY = date(2026, 11, 16)
COLUMNS = ["month", "region", "revenue", "orders"]


def sales_rows() -> list[dict[str, Any]]:
    """Monthly revenue per region, as psycopg returns it (date + Decimal). South grows, North is flat."""
    rows = []
    for i, m in enumerate(range(1, 7)):
        rows.append({"month": date(2026, m, 1), "region": "North", "revenue": Decimal("100.00"), "orders": 10})
        rows.append({"month": date(2026, m, 1), "region": "South", "revenue": Decimal(50 + 25 * i), "orders": 5 + i})
    return rows


def make_agent(script: list[AIMessage], **overrides: Any) -> tuple[AnalyseAgent, ScriptedChatModel]:
    chat = scripted(script)
    settings = Settings(_env_file=None, **overrides)
    return AnalyseAgent(chat=chat, prompt=PromptRegistry(), settings=settings, clock=lambda: TODAY), chat


# ---------------------------------------------------------------------------
# util.profile
# ---------------------------------------------------------------------------

def test_frame_coerces_db_types():
    df = frame_from_rows(COLUMNS, sales_rows())
    assert str(df["revenue"].dtype) == "float64"
    assert df["month"].dtype.kind == "M"


def test_frame_parses_iso_date_strings():
    df = frame_from_rows(["d", "v"], [{"d": "2026-01-01", "v": 1}, {"d": "2026-02-01", "v": 2}])
    assert df["d"].dtype.kind == "M"


def test_profile_stats_trend_and_contribution():
    p = profile_frame(frame_from_rows(COLUMNS, sales_rows()))
    by_name = {c.name: c for c in p.columns}

    assert p.row_count == 12
    assert by_name["revenue"].numeric.sum == 600 + 675
    assert by_name["region"].categorical.unique == 2

    revenue = next(t for t in p.trends if t.measure == "revenue")
    assert (revenue.first_value, revenue.last_value, revenue.direction) == (150, 275, "up")
    assert revenue.change_pct == pytest.approx(83.3333)
    assert revenue.peak_period == "2026-06-01"

    share = next(c for c in p.contributions if c.dimension == "region" and c.measure == "revenue")
    assert share.top[0].value == "South"
    assert share.top[0].share_pct == pytest.approx(675 / 1275 * 100, abs=1e-3)


def test_profile_outliers_and_correlation():
    rows = [{"x": float(i), "y": 2.0 * i} for i in range(1, 11)] + [{"x": 11.0, "y": 1000.0}]
    p = profile_frame(frame_from_rows(["x", "y"], rows))
    assert [o.column for o in p.outliers] == ["y"]
    assert p.outliers[0].examples == [1000.0]
    assert p.correlations and p.correlations[0].a == "x"


def test_profile_flat_trend():
    rows = [{"d": date(2026, m, 1), "v": 100 + (m % 2)} for m in range(1, 7)]
    assert profile_frame(frame_from_rows(["d", "v"], rows)).trends[0].direction == "flat"


# ---------------------------------------------------------------------------
# tool.dataframe
# ---------------------------------------------------------------------------

def test_aggregate_group_and_filter():
    df = frame_from_rows(COLUMNS, sales_rows())
    res = aggregate(df, AggregateArgs(measure="revenue", group_by=["region"],
                                      filters=[Filter(column="month", op=">=", value="2026-04-01")]), max_rows=50)
    assert res.rows[0] == {"region": "South", "sum_revenue": 125 + 150 + 175}
    assert res.total_groups == 2 and not res.truncated


def test_aggregate_time_grain_and_cap():
    df = frame_from_rows(COLUMNS, sales_rows())
    res = aggregate(df, AggregateArgs(measure="revenue", group_by=["month"], time_grain="quarter", sort="group"),
                    max_rows=1)
    assert res.rows == [{"month": "2026-01-01", "sum_revenue": 300 + 225}]
    assert res.truncated and res.total_groups == 2


def test_describe_subset():
    df = frame_from_rows(COLUMNS, sales_rows())
    res = describe(df, DescribeArgs(column="revenue", filters=[Filter(column="region", op="=", value="North")]),
                   ProfileLimits())
    assert res.matched_rows == 6 and res.profile.numeric.std == 0


def test_tools_report_errors_instead_of_raising():
    aggregate_tool, describe_tool = build_dataframe_tools(frame_from_rows(COLUMNS, sales_rows()), 50, ProfileLimits())
    assert "unknown column" in aggregate_tool.invoke({"measure": "profit"}).error
    assert "numeric" in aggregate_tool.invoke({"measure": "region", "func": "mean"}).error
    assert "unknown column" in describe_tool.invoke({"column": "nope"}).error


def test_calculator_tool():
    assert calculator_tool.invoke({"expression": "pct_change(150, 275)"}).value == pytest.approx(83.3333, abs=1e-3)


def test_calculator_tool_rejects_row_objects_with_short_hint():
    rows = [{"month": "2025-01-01", "orders": 17}, {"month": "2025-02-01", "orders": 18}]
    message = calculator_tool.invoke({"type": "tool_call", "id": "c1", "name": "calculator", "args": {
        "expression": "sum(row['orders'] for row in results)", "variables": {"results": rows}}})
    assert isinstance(message, ToolMessage)
    assert "flat lists of numbers" in message.content
    assert "list[float]" not in message.content  # not the raw Pydantic dump


# ---------------------------------------------------------------------------
# AnalyseAgent.run
# ---------------------------------------------------------------------------

async def test_run_uses_tools_and_returns_report():
    report = {"summary": "South drives growth.",
              "findings": [{"statement": "South revenue grew 150%.", "evidence": "50 -> 175 (calculator)"}],
              "caveats": ["Only 6 months of data."]}
    agent, chat = make_agent([
        tool_call("aggregate_data", {"measure": "revenue", "group_by": ["region"]}, "c1"),
        tool_call("calculator", {"expression": "pct_change(50, 175)"}, "c2"),
        AIMessage("South revenue grew 150%."),     # tool phase ends in plain text
        tool_call("AnalysisReport", report, "r1"),  # report phase
    ], analyse_sample_rows=2)

    out = await agent.run(AnalyseAgentIn(question="Why did revenue grow?", columns=COLUMNS, rows=sales_rows()))

    assert out.status == "ok"
    assert out.summary == "South drives growth."
    assert out.findings[0].evidence == "50 -> 175 (calculator)"
    assert out.profile.row_count == 12

    final_view = chat.seen[-1]
    tool_outputs = [m.content for m in final_view if isinstance(m, ToolMessage)]
    assert '"sum_revenue":675.0' in tool_outputs[0]
    assert '"value":250.0' in tool_outputs[1]

    # Only the profile + 2 example rows reach the model, not all 12 rows.
    task_text = next(m.content for m in chat.seen[0] if isinstance(m, HumanMessage))
    assert task_text.count('"region": ') == 2
    assert "2026-11-16" in chat.seen[0][0].content  # today comes from the injected clock


async def test_run_refuses_unanswerable():
    agent, _ = make_agent([AIMessage("No cost column."),
                           tool_call("AnalysisReport", {"unanswerable": "No cost data."}, "r1")])
    out = await agent.run(AnalyseAgentIn(question="What is the margin?", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "refused" and out.message == "No cost data."
    assert out.profile is not None


async def test_run_without_rows_skips_llm():
    agent, chat = make_agent([])
    out = await agent.run(AnalyseAgentIn(question="anything", columns=COLUMNS, rows=[]))
    assert out.status == "error" and chat.seen == []


async def test_step_limit_without_any_report_is_an_error():
    # recursion_limit=4 leaves room for one model turn + its tool call; the finalizer then gets plain text.
    agent, _ = make_agent([tool_call("calculator", {"expression": "1+1"}, "c1"), AIMessage("no report")],
                          analyse_recursion_limit=4)
    out = await agent.run(AnalyseAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "error" and "step limit" in out.message


async def test_step_limit_keeps_the_work_done_so_far():
    agent, chat = make_agent([tool_call("calculator", {"expression": "1+1"}, "c1"),
                              tool_call("AnalysisReport", {"summary": "Partial but useful."}, "f1")],
                             analyse_recursion_limit=4)
    out = await agent.run(AnalyseAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "ok" and out.summary == "Partial but useful."
    assert any(isinstance(m, ToolMessage) and '"value":2' in m.content for m in chat.seen[-1])  # sees its work


async def test_malformed_report_is_an_error_not_an_exception():
    agent, _ = make_agent([AIMessage("text"), tool_call("calculator", {"expression": "1"}, "f1")])
    out = await agent.run(AnalyseAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "error"


async def test_tool_phase_text_is_turned_into_a_report():
    report = {"summary": "Orders grew steadily.", "findings": [], "caveats": []}
    agent, chat = make_agent([
        AIMessage("**Summary:** orders grew steadily."),          # tool phase answers without tools
        tool_call("AnalysisReport", report, "r1"),                # the report phase's structured call
    ])
    out = await agent.run(AnalyseAgentIn(question="Trend?", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "ok" and out.summary == "Orders grew steadily."
    finalizer_view = chat.seen[-1]
    assert finalizer_view[-2].content == "**Summary:** orders grew steadily."  # sees its own analysis
    assert "Stop calling tools" in finalizer_view[-1].content


async def test_missing_report_is_an_error_not_an_exception():
    agent, _ = make_agent([AIMessage("some text"), AIMessage("still no report")])
    out = await agent.run(AnalyseAgentIn(question="Trend?", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "error" and "did not return an analysis report" in out.message
    assert out.profile is not None


async def test_repeated_drill_down_calls_are_capped():
    same = {"measure": "revenue", "group_by": ["region"]}
    script = [tool_call("aggregate_data", same, f"c{i}") for i in range(3)]
    script += [AIMessage("Done."), tool_call("AnalysisReport", {"summary": "Done."}, "r1")]
    agent, chat = make_agent(script, analyse_max_data_tool_calls=1)
    out = await agent.run(AnalyseAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "ok"
    tool_outputs = [m.content for m in chat.seen[-1] if isinstance(m, ToolMessage)]
    assert '"sum_revenue"' in tool_outputs[0] and all("limit" in t.lower() for t in tool_outputs[1:3])


def test_spec_from_settings():
    agent, _ = make_agent([], model_analyse="openai:gpt-test")
    assert agent.spec.name == "analyse" and agent.spec.model.primary == "openai:gpt-test"


async def test_tool_choice_none_skips_the_tool_phase():
    agent, chat = make_agent([tool_call("AnalysisReport", {"summary": "From the profile."}, "r1")],
                             analyse_tool_choice="none")
    out = await agent.run(AnalyseAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "ok"
    assert out.summary == "From the profile."
    assert len(chat.seen) == 1  # only the report call


def test_resolve_tool_choice():
    calc = AIMessage("", tool_calls=[{"name": "calculator", "args": {}, "id": "c1", "type": "tool_call"}])
    done = [HumanMessage("q"), calc, ToolMessage("2", tool_call_id="c1")]
    assert resolve_tool_choice("auto", [HumanMessage("q")]) == "auto"
    assert resolve_tool_choice("any", [HumanMessage("q")]) == "any"
    assert resolve_tool_choice("any", done) == "auto"  # forced once, then the model may stop


# ---------------------------------------------------------------------------
# Charts drawn with the shared chart tool
# ---------------------------------------------------------------------------

async def test_analysis_draws_charts_with_the_tool_and_findings_cite_them():
    trend = {"chart_type": "line", "title": "Revenue by month", "x": "month", "y": ["revenue"], "color": "region"}
    report = {"summary": "South grows.", "caveats": [],
              "findings": [{"statement": "South grows", "evidence": "50 -> 175", "chart": 1},
                           {"statement": "North is flat", "evidence": "100", "chart": 7}]}  # 7 was never drawn
    agent, chat = make_agent([tool_call("draw_chart", {**trend, "y": ["region"]}, "c1"),  # rejected, then fixed
                              tool_call("draw_chart", trend, "c2"),
                              AIMessage("South grows; see chart 1."),
                              tool_call("AnalysisReport", report, "r1")])

    out = await agent.run(AnalyseAgentIn(question="Trend by region?", columns=COLUMNS, rows=sales_rows()))

    assert out.status == "ok" and [c.title for c in out.charts] == ["Revenue by month"]
    assert [f.chart for f in out.findings] == [1, None]
    replies = [m.content for m in chat.seen[2] if isinstance(m, ToolMessage)]
    assert "must be numeric" in replies[0] and '"chart":1' in replies[1]


async def test_no_chart_tool_when_charts_are_disabled():
    agent, chat = make_agent([AIMessage("done"), tool_call("AnalysisReport", {"summary": "s"}, "r1")],
                             analyse_max_charts=0)
    out = await agent.run(AnalyseAgentIn(question="q", columns=COLUMNS, rows=sales_rows()))
    assert out.status == "ok" and out.charts == []
    assert "draw_chart" not in chat.seen[0][0].content
