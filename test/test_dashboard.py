"""Dashboard: KPI computation, the composing agent (scripted fake model), the coordinator handing it the analysis of
an earlier stage, the planner rules for result inputs, and the API drawing the page."""

from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from agent.dashboard import (CONTEXT_INPUTS, ChartPlacement, DashboardAgent, DashboardAgentIn, DashboardAgentOut,
                             place_charts)
from api.app import create_app
from api.runtime import Runtime
from base.agent_registry import AgentRegistry
from base.contracts import AnalysisItem, Finding
from base.prompt import PromptRegistry
from base.theme import load_chart_theme
from config import Settings
from fakes import scripted, tool_call
from security.principal import Principal
from test_graph import ROWS, TABLE_INPUT, FakeAgent, FetchOut, Status, TableIn, agents, ask, build, plan, spec
from util.chart import ChartSpec
from util.kpi import KpiSpec, compute_kpi, validate_kpi
from util.profile import frame_from_rows

COLUMNS = ["month", "region", "revenue", "orders"]
TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

TREND = ChartSpec(chart_type="line", title="Doanh thu theo tháng", x="month", y=["revenue"], color="region")
BY_REGION = ChartSpec(chart_type="bar", title="Doanh thu theo khu vực", x="region", y=["revenue"], aggregate="sum")
ANALYSIS = AnalysisItem(summary="South tăng đều.",
                        findings=[Finding(statement="South tăng", evidence="25 -> 150", chart=1)],
                        caveats=["Chỉ có 6 tháng."], charts=[TREND, BY_REGION])
REVENUE_KPI = {"label": "Doanh thu", "aggregate": "sum", "column": "revenue", "compare_by": "month", "unit": "₫"}


def sales_rows() -> list[dict[str, Any]]:
    rows = []
    for m in range(1, 7):
        rows.append({"month": date(2026, m, 1), "region": "North", "revenue": Decimal(100), "orders": 10})
        rows.append({"month": date(2026, m, 1), "region": "South", "revenue": Decimal(25 * m), "orders": m})
    return rows


def df():
    return frame_from_rows(COLUMNS, sales_rows())


def layout(**overrides: Any) -> dict[str, Any]:
    return {"title": "Tổng quan doanh thu", "summary": "Doanh thu tăng nhờ South.",
            "kpis": [REVENUE_KPI, {"label": "Số khu vực", "aggregate": "nunique", "column": "region"}],
            "layout": [{"chart": 2, "width": "half"}, {"chart": 1, "width": "full"}], **overrides}


def make_agent(script, **overrides: Any):
    """Phase 1 (extra charts) is off unless a test turns it on, so the script is the layout phase only."""
    chat = scripted(script)
    settings = Settings(_env_file=None, **{"dashboard_max_extra_charts": 0, **overrides})
    return DashboardAgent(chat=chat, prompt=PromptRegistry(), settings=settings), chat


def task(analysis: AnalysisItem = ANALYSIS, truncated: bool = False) -> DashboardAgentIn:
    return DashboardAgentIn(question="Tạo dashboard doanh thu", columns=COLUMNS, rows=sales_rows(),
                            truncated=truncated, analysis=analysis)


# ---------------------------------------------------------------------------
# util.kpi
# ---------------------------------------------------------------------------

def test_kpi_total_over_the_table():
    kpi = compute_kpi(KpiSpec(label="Orders", aggregate="sum", column="orders"), df())
    assert kpi.value == 81 and kpi.delta_pct is None and kpi.period is None


def test_kpi_compares_the_latest_period_with_the_previous_one():
    kpi = compute_kpi(KpiSpec(**REVENUE_KPI), df())
    assert (kpi.value, kpi.previous, kpi.period) == (250, 225, "2026-06-01")
    assert kpi.delta_pct == pytest.approx(11.1111)


def test_kpi_count_needs_no_column():
    assert compute_kpi(KpiSpec(label="Rows", aggregate="count", column=""), df()).value == 12


@pytest.mark.parametrize("kpi, problem", [
    (KpiSpec(label="k", aggregate="sum", column="profit"), "unknown column"),
    (KpiSpec(label="k", aggregate="sum", column="region"), "needs a numeric column"),
    (KpiSpec(label="k", aggregate="mean"), "needs a `column`"),
    (KpiSpec(label="k", aggregate="sum", column="revenue", compare_by="region"), "must be a date column"),
])
def test_kpi_validation(kpi, problem):
    assert any(problem in e for e in validate_kpi(kpi, df()))


# ---------------------------------------------------------------------------
# DashboardAgent.run: composes the analysis, computes KPIs, may add overview charts with the chart tool
# ---------------------------------------------------------------------------

async def test_run_composes_the_analysis_and_its_charts():
    agent, chat = make_agent([tool_call("DashboardLayout", layout())])

    out = await agent.run(task(truncated=True))

    assert out.status == "ok" and out.title == "Tổng quan doanh thu"
    assert [k.value for k in out.kpis] == [250, 2]  # computed by pandas, not by the model
    # The analysis' chart specs, unchanged, in the chosen order and widths.
    assert [(c.title, c.width) for c in out.charts] == [(BY_REGION.title, "half"), (TREND.title, "full")]
    assert ChartSpec(**out.charts[1].model_dump(exclude={"width"})) == TREND
    assert out.insights == ANALYSIS.findings
    assert "Chỉ có 6 tháng." in out.caveats and "truncated" in out.caveats[-1]
    # The model sees the column profile, the numbered charts and the analysis; never the rows.
    task_text = next(m.content for m in chat.seen[0] if isinstance(m, HumanMessage))
    assert '"chart": 2' in task_text and "South tăng" in task_text and '"region": "North"' not in task_text


async def test_phase_one_adds_an_overview_chart_with_the_tool():
    analysis = ANALYSIS.model_copy(update={"charts": [BY_REGION]})
    agent, chat = make_agent([tool_call("draw_chart", TREND.model_dump(), "c1"), AIMessage("done"),
                              tool_call("DashboardLayout", layout(layout=[]), "l1")],
                             dashboard_max_extra_charts=1)

    out = await agent.run(task(analysis))

    assert [c.title for c in out.charts] == [BY_REGION.title, TREND.title]  # analysis' first, then the added one
    added = next(m for m in chat.seen[1] if isinstance(m, ToolMessage))
    assert '"chart":2' in added.content  # numbered after the analysis' charts
    assert '"chart": 2' in next(m.content for m in chat.seen[2] if isinstance(m, HumanMessage))  # layout sees it


async def test_run_feeds_kpi_problems_back_and_accepts_the_fix():
    bad = layout(kpis=[{**REVENUE_KPI, "column": "profit"}])
    agent, chat = make_agent([tool_call("DashboardLayout", bad, "c1"), tool_call("DashboardLayout", layout(), "c2")])

    out = await agent.run(task())

    assert len(out.kpis) == 2 and not any("KPI" in c for c in out.caveats)
    retry = chat.seen[1][-1].content
    assert "KPI 'Doanh thu'" in retry and "unknown column" in retry and "Return the whole corrected layout" in retry


async def test_run_drops_kpis_still_invalid_after_the_last_attempt():
    bad = layout(kpis=[{**REVENUE_KPI, "column": "profit"}, {"label": "Đơn", "aggregate": "sum", "column": "orders"}])
    agent, _ = make_agent([tool_call("DashboardLayout", bad)] * 2, dashboard_max_attempts=2)

    out = await agent.run(task())

    assert [k.label for k in out.kpis] == ["Đơn"] and len(out.charts) == 2
    assert any("KPI cards were left out" in c for c in out.caveats)


async def test_run_still_composes_the_page_without_a_usable_layout():
    agent, _ = make_agent([tool_call("DashboardLayout", {"title": 5, "kpis": "x"})] * 2, dashboard_max_attempts=2)

    out = await agent.run(task())

    assert out.status == "ok" and out.kpis == [] and out.summary == ANALYSIS.summary
    assert [(c.title, c.width) for c in out.charts] == [(TREND.title, "full"), (BY_REGION.title, "half")]


async def test_run_errors_when_there_is_no_chart_to_place():
    agent, _ = make_agent([])
    out = await agent.run(task(ANALYSIS.model_copy(update={"charts": []})))
    assert out.status == "error" and "no chart to place" in out.message


def test_place_charts_ignores_bad_numbers_and_appends_the_rest():
    placed = place_charts([TREND, BY_REGION, TREND], [ChartPlacement(chart=3, width="half"),
                                                     ChartPlacement(chart=9, width="full"),
                                                     ChartPlacement(chart=3, width="full")])
    assert [c.width for c in placed] == ["half", "full", "half"]  # 3 (as placed), then 1 and 2 by type


# ---------------------------------------------------------------------------
# Coordinator + planner: the dashboard gets the analysis of an earlier stage, never calls the analyse agent
# ---------------------------------------------------------------------------

class Analysis(BaseModel):
    status: Status
    message: str | None = None
    summary: str = ""
    findings: list[Finding] = []
    charts: list[ChartSpec] = []


ROW_CHART = ChartSpec(chart_type="line", title="Revenue", x="month", y=["revenue"])


def dashboard_fakes(analysis: Analysis | None = None) -> dict[str, FakeAgent]:
    composed = DashboardAgentOut(status="ok", title="Revenue", kpis=[],
                                 charts=[{**ROW_CHART.model_dump(), "width": "full"}])
    return {**agents(),
            "analyse": FakeAgent(spec("analyse", TableIn, Analysis, TABLE_INPUT),
                                 analysis or Analysis(status="ok", summary="Up.", charts=[ROW_CHART],
                                                      findings=[Finding(statement="s", evidence="e", chart=1)])),
            "dashboard": FakeAgent(spec("dashboard", DashboardAgentIn, DashboardAgentOut, CONTEXT_INPUTS), composed)}


async def test_coordinator_hands_the_dashboard_the_analysis_with_its_charts():
    fakes = dashboard_fakes()
    graph, _, _ = build(fakes, [plan(["query"], ["analyse"], ["dashboard"])])

    state = await ask(graph, "dashboard doanh thu")

    assert [(r.agent, r.status) for r in state["results"]] == [("query", "ok"), ("analyse", "ok"), ("dashboard", "ok")]
    given: DashboardAgentIn = fakes["dashboard"].calls[0]
    assert given.rows == ROWS and given.analysis.summary == "Up." and given.analysis.charts == [ROW_CHART]


async def test_a_failed_analysis_stops_before_the_dashboard():
    fakes = dashboard_fakes(Analysis(status="error", message="boom"))
    graph, _, answer_chat = build(fakes, [plan(["query"], ["analyse"], ["dashboard"])])
    state = await ask(graph, "dashboard")
    assert [r.agent for r in state["results"]] == ["query", "analyse"] and fakes["dashboard"].calls == []
    # The answer LLM is told the dashboard never ran, so it cannot point the user to a canvas that does not exist.
    system = answer_chat.seen[0][0].content
    assert "did NOT run" in system and '"agent": "dashboard"' in system


async def test_a_failed_fetch_stops_the_run():
    fakes = {**dashboard_fakes(), "query": agents(query_reply=FetchOut(status="refused", message="no"))["query"]}
    graph, _, _ = build(fakes, [plan(["query"], ["analyse"], ["dashboard"])])
    state = await ask(graph, "dashboard")
    assert [(r.agent, r.status) for r in state["results"]] == [("query", "refused")]


async def test_planner_requires_an_analysis_before_the_dashboard():
    fakes = dashboard_fakes()
    graph, planner_chat, _ = build(fakes, [plan(["query"], ["dashboard"]), plan(["query"], ["analyse"], ["dashboard"])])

    state = await ask(graph, "dashboard")

    assert [r.agent for r in state["results"]] == ["query", "analyse", "dashboard"]
    assert "needs the analysis result of an earlier stage" in planner_chat.seen[1][-1].content


async def test_planner_drops_a_ref_to_a_result_instead_of_rejecting_the_plan():
    # What a small model wrote in a real run: a ref to "stage 1" for the analysis input. It cannot mean anything
    # else than the earlier analysis, so the plan is accepted as is (it used to be rejected until the turn failed).
    fakes = dashboard_fakes()
    graph, planner_chat, _ = build(fakes, [plan(["query"], ["analyse"], ["dashboard"],
                                                refs={"dashboard": {"analysis": "stage 1"}})])

    state = await ask(graph, "dashboard")

    assert [r.agent for r in state["results"]] == ["query", "analyse", "dashboard"] and len(planner_chat.seen) == 1
    assert state["stages"][2][0].refs == {"dataset": "ds1"} and fakes["dashboard"].calls[0].analysis.summary == "Up."


# ---------------------------------------------------------------------------
# API: charts are drawn from their specs and the dataset the run was given
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    fakes = dashboard_fakes()
    graph, _, _ = build(fakes, [plan(["query"], ["analyse"], ["dashboard"])])
    settings = Settings(_env_file=None, api_tokens={TOKEN: Principal(user_id=7, role="rep")})
    registry = AgentRegistry()
    for a in fakes.values():
        registry.register(a)
    runtime = Runtime(settings=settings, registry=registry.freeze(), graph=graph,
                      chart_theme=load_chart_theme(settings.chart_theme_path))

    async def build_runtime() -> Runtime:
        return runtime

    with TestClient(create_app(build_runtime)) as c:
        c.graph = graph
        yield c


def test_chat_draws_the_analysis_charts_and_the_dashboard(client):
    body = client.post("/chat", json={"question": "dashboard doanh thu"}, headers=AUTH).json()
    query, analysis, dashboard = body["runs"]
    assert query["figures"] == [] and query["dashboard"] is None
    # The analysis' charts become figures; a finding's chart N is figures[N-1].
    assert analysis["output"]["findings"][0]["chart"] == 1
    assert analysis["figures"][0]["layout"]["title"]["text"] == "Revenue"
    # The dashboard's charts are drawn inside its view only.
    assert dashboard["inputs"] == {"dataset": "ds1"} and dashboard["figures"] == []
    page = dashboard["dashboard"]
    assert page["title"] == "Revenue" and [c["width"] for c in page["charts"]] == ["full"]
    assert page["charts"][0]["figure"]["layout"]["title"]["text"] == "Revenue"
    # Figures are drawn for the response only; the state keeps the specs.
    stored = client.graph.get_state({"configurable": {"thread_id": f"7:{body['thread_id']}"}}).values["results"]
    assert "figure" not in stored[-1].output["charts"][0]
