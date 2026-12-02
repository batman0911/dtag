"""Dashboard subagent: composes one page from an analysis the coordinator already ran on the same table.

It does not analyse. The coordinator runs the analyse agent first and copies its typed result (summary, findings,
the charts it drew) into this agent's `analysis` input. A run has two phases:

1. Complete (optional): a tool loop with the shared chart tool (`tool.chart`) only, to add at most a few overview
   charts the page lacks (e.g. the trend over time when the analysis only charted a breakdown). Skipped when
   `dashboard_max_extra_charts` is 0 or tools are disabled.
2. Lay out: one structured call picks the title, the summary, the headline KPIs and the order and width of every
   chart. Pandas computes the KPI values (`util.kpi`); invalid KPIs go back to the LLM, and are dropped after the
   last attempt. If no usable layout comes back, the page is still composed (default layout, no KPIs).

The insights are the analysis findings as they are. The output holds chart specs only: whoever shows the dashboard
draws each with `util.chart.render_figure` from its spec and the same dataset.
"""

import json
import logging
from typing import Any, Literal

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError

from base.agent_prop import AgentSpec, ModelRef, SubAgent
from base.contracts import AnalysisItem, ContextInput, Finding
from base.prompt import PromptRegistry
from base.tool_loop import build_tool_loop, run_tool_loop
from base.trace import Clipped
from config import Settings
from tool.chart import ChartBoard
from util.chart import ChartLimits, ChartSpec
from util.kpi import Kpi, KpiSpec, compute_kpi, validate_kpi
from util.profile import ProfileLimits, frame_from_rows, profile_column

log = logging.getLogger(__name__)

DESCRIPTION = (
    "Composes a DASHBOARD page (headline KPI cards, charts and insights) that the user opens in a canvas. It "
    "builds on the analysis agent: it needs one analysis step in an earlier stage of the same plan, on the same "
    "fetched table, and places that analysis' findings and charts (adding an overview chart or two if needed). "
    "Use it when the user asks for a dashboard, an overview / report page, or 'a summary with several charts'. "
    "Do NOT use it for a single chart or a written analysis only."
)

CONTEXT_INPUTS = (
    ContextInput(name="dataset", kind="dataset", description="The table the KPIs and charts are computed from."),
    ContextInput(name="analysis", kind="analysis",
                 description="The analysis of that table; its findings and charts go on the page."),
)

FULL_WIDTH_TYPES = ("line", "area", "heatmap")  # time series and grids read better across the page


class DashboardAgentIn(BaseModel):
    """Everything the dashboard agent gets: the request, the table, and the analysis to compose."""

    question: str = Field(description="What the dashboard is about, self-contained and in the user's language.")
    columns: list[str] = Field(description="Column names of the fetched table, in order.")
    rows: list[dict[str, Any]] = Field(description="Rows of the fetched table (for KPIs and extra charts).")
    truncated: bool = Field(False, description="True when the fetch hit its row limit; reported as a caveat.")
    analysis: AnalysisItem = Field(description="The analysis of the table, with the charts it drew.")


class DashboardChart(ChartSpec):
    """A chart of the dashboard: a validated chart spec plus its place in the layout."""

    width: Literal["half", "full"] = Field("half", description="'full' spans the page; 'half' sits beside another.")


class ChartPlacement(BaseModel):
    chart: int = Field(description="Number of the chart in the list you were given (1 = first).")
    width: Literal["half", "full"] = Field(description=(
        "'full' for time series and wide charts; 'half' for the others (two half charts sit side by side)."))


class DashboardLayout(BaseModel):
    """Structured response of the LLM: how to compose the page. It never invents numbers or charts."""

    title: str = Field(description="Dashboard title, in the user's language.")
    summary: str = Field("", description="2-3 sentences: the main takeaway, based on the analysis summary.")
    kpis: list[KpiSpec] = Field(default_factory=list, description="Headline numbers, most important first.")
    layout: list[ChartPlacement] = Field(default_factory=list, description=(
        "The charts in reading order (most important first), each once. Charts left out are added at the end."))


class DashboardAgentOut(BaseModel):
    """Result of one dashboard run. Self-contained: the coordinator acts on `status` without parsing text."""

    status: Literal["ok", "refused", "error"] = Field(description=(
        "'ok': the page is composed. 'error': no rows, or no chart at all to place."))
    message: str | None = Field(None, description="Reason when status is 'refused' or 'error'.")
    title: str = ""
    summary: str = ""
    kpis: list[Kpi] = Field(default_factory=list, description="KPI cards with values computed by pandas.")
    charts: list[DashboardChart] = Field(default_factory=list, description=(
        "Chart specs in layout order, validated on the input rows. Render each with `util.chart.render_figure`."))
    insights: list[Finding] = Field(default_factory=list, description="The analysis findings.")
    caveats: list[str] = Field(default_factory=list, description="Limitations the user should know about.")


class DashboardAgent(SubAgent[DashboardAgentIn, DashboardAgentOut]):
    def __init__(self, chat: BaseChatModel, prompt: PromptRegistry, settings: Settings):
        self.spec = AgentSpec(
            name="dashboard",
            description=DESCRIPTION,
            context_inputs=CONTEXT_INPUTS,
            input_model=DashboardAgentIn,
            output_model=DashboardAgentOut,
            model=ModelRef(primary=settings.model_dashboard, temperature=settings.llm_temperature,
                           max_retries=settings.llm_max_retries),
        )
        self.chat = chat
        self.composer: Runnable = chat.with_structured_output(DashboardLayout, method=settings.llm_structured_method,
                                                              strict=settings.llm_structured_strict)
        self.prompt = prompt
        self.max_kpis = settings.dashboard_max_kpis
        self.max_attempts = settings.dashboard_max_attempts
        self.max_extra_charts = settings.dashboard_max_extra_charts
        self.max_chart_calls = settings.dashboard_max_extra_charts * settings.chart_max_attempts
        self.tool_choice = settings.dashboard_tool_choice
        self.tool_strict = settings.dashboard_tool_strict
        self.recursion_limit = settings.dashboard_recursion_limit
        self.chart_limits = ChartLimits(max_points=settings.chart_max_points,
                                        max_pie_slices=settings.chart_max_pie_slices,
                                        max_transforms=settings.chart_max_transforms)
        self.log_max_chars = settings.log_max_chars
        self.system_prompt = prompt.render(agent="dashboard", name="system", max_kpis=self.max_kpis)

    async def run(self, task: DashboardAgentIn) -> DashboardAgentOut:
        if not task.rows:
            return DashboardAgentOut(status="error", message="no rows to compute the dashboard from")

        df = frame_from_rows(task.columns, task.rows)
        extra = await self._complete(task, df)
        charts = [*task.analysis.charts, *extra.charts]
        if not charts:
            return DashboardAgentOut(status="error", message="no chart to place: the analysis drew none and "
                                                             "no overview chart could be added")
        layout, kpis, kpi_errors = await self._lay_out(task, df, charts)
        return self._compose(task, charts, extra.caveats, layout, kpis, kpi_errors)

    async def _complete(self, task: DashboardAgentIn, df: pd.DataFrame) -> ChartBoard:
        """Phase 1: let the model add overview charts the analysis lacks. Returns the board of added charts."""
        board = ChartBoard(df, self.chart_limits, self.max_extra_charts, max_calls=self.max_chart_calls,
                           first_number=len(task.analysis.charts) + 1)
        tools = [board.tool()] if self.max_extra_charts else []
        loop = build_tool_loop(self.chat, tools, self.tool_choice, self.tool_strict)
        if loop is None:
            return board
        system = self.prompt.render(agent="dashboard", name="complete", max_extra_charts=self.max_extra_charts)
        await run_tool_loop(loop, [SystemMessage(system), HumanMessage(self._task_message(task, df, task.analysis.charts))],
                            self.recursion_limit)
        log.debug("complete | added %d chart(s) | %s", len(board.charts),
                  Clipped([c.title for c in board.charts], self.log_max_chars))
        return board

    async def _lay_out(self, task: DashboardAgentIn, df: pd.DataFrame,
                       charts: list[ChartSpec]) -> tuple[DashboardLayout | None, list[Kpi], list[str]]:
        """Phase 2: the structured layout, retried while its KPIs do not fit the data."""
        messages: list[AnyMessage] = [SystemMessage(self.system_prompt),
                                      HumanMessage(self._task_message(task, df, charts))]
        layout: DashboardLayout | None = None
        kpis: list[Kpi] = []
        errors: list[str] = []
        for attempt in range(1, self.max_attempts + 1):
            if errors:
                log.debug("attempt %d | retrying after | %s", attempt, errors)
            try:
                proposed: DashboardLayout | None = await self.composer.ainvoke(messages)
            except (OutputParserException, ValidationError) as e:  # malformed structured output: let the model fix it
                errors = [str(e)]
                messages.append(HumanMessage(self._retry_message(None, errors)))
                continue
            if proposed is None:
                errors = ["no layout returned"]
                messages.append(HumanMessage(self._retry_message(None, errors)))
                continue
            log.debug("attempt %d | layout %s", attempt, Clipped(proposed.model_dump(mode="json"), self.log_max_chars))
            layout = proposed
            kpis, errors = self._kpis(proposed.kpis, df)
            if not errors:
                break
            messages.append(HumanMessage(self._retry_message(proposed, errors)))
        return layout, kpis, errors if layout else []

    def _kpis(self, specs: list[KpiSpec], df: pd.DataFrame) -> tuple[list[Kpi], list[str]]:
        """The computable KPIs, and the problems of the others (for the LLM, or as a caveat at the end)."""
        kpis, errors = [], []
        for spec in specs[:self.max_kpis]:
            problems = validate_kpi(spec, df)
            if problems:
                errors += [f"KPI '{spec.label}': {p}" for p in problems]
            else:
                kpis.append(compute_kpi(spec, df))
        return kpis, errors

    def _compose(self, task: DashboardAgentIn, charts: list[ChartSpec], chart_caveats: list[str],
                 layout: DashboardLayout | None, kpis: list[Kpi], kpi_errors: list[str]) -> DashboardAgentOut:
        """The page from the inputs and whatever valid layout the LLM gave; the inputs alone if it gave none."""
        analysis = task.analysis
        caveats = [*analysis.caveats, *chart_caveats]
        if layout is None:
            log.warning("no usable layout after %d attempts; composing the default page", self.max_attempts)
            caveats.append("The KPI cards could not be chosen; the charts are shown in their original order.")
        elif kpi_errors:
            log.warning("dropping KPIs still invalid after %d attempts | %s", self.max_attempts, kpi_errors)
            caveats.append("Some KPI cards were left out because they did not fit the data.")
        if task.truncated:
            caveats.append("The data was truncated by the row limit; totals and charts may be incomplete.")
        return DashboardAgentOut(
            status="ok",
            title=layout.title if layout else task.question,
            summary=(layout.summary if layout else "") or analysis.summary,
            kpis=kpis,
            charts=place_charts(charts, layout.layout if layout else []),
            insights=analysis.findings,
            caveats=list(dict.fromkeys(caveats)),  # analysis and charts often share a caveat
        )

    def _task_message(self, task: DashboardAgentIn, df: pd.DataFrame, charts: list[ChartSpec]) -> str:
        columns = [profile_column(df[c], ProfileLimits()).model_dump(exclude_none=True) for c in df.columns]
        listed = [{"chart": i, **c.model_dump(include={"chart_type", "title", "x", "y", "color"}, exclude_none=True)}
                  for i, c in enumerate(charts, start=1)]
        return self.prompt.render(
            agent="dashboard", name="task",
            question=task.question, row_count=len(df), truncated=task.truncated,
            columns_json=json.dumps(columns, ensure_ascii=False),
            charts_json=json.dumps(listed, ensure_ascii=False),
            analysis_json=json.dumps(task.analysis.model_dump(include={"summary", "findings"}), ensure_ascii=False),
        )

    def _retry_message(self, layout: DashboardLayout | None, errors: list[str]) -> str:
        previous = layout.model_dump_json(exclude_none=True) if layout else ""
        return self.prompt.render(agent="dashboard", name="retry", previous=previous, errors=errors)


def place_charts(specs: list[ChartSpec], placements: list[ChartPlacement]) -> list[DashboardChart]:
    """Charts in the order of `placements` (unknown or repeated numbers ignored), then the ones left out, each with
    its width (the placement's, else full for time series and grids, half for the others)."""
    widths: dict[int, str] = {}
    for p in placements:
        if 1 <= p.chart <= len(specs) and p.chart - 1 not in widths:
            widths[p.chart - 1] = p.width
    order = [*widths, *(i for i in range(len(specs)) if i not in widths)]
    return [DashboardChart(**specs[i].model_dump(),
                           width=widths.get(i, "full" if specs[i].chart_type in FULL_WIDTH_TYPES else "half"))
            for i in order]
