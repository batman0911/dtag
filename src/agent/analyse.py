"""Analyse subagent: answers a question about rows already fetched by the coordinator.

Statistics are computed deterministically with pandas (`util.profile`); the LLM only interprets the
compact profile, plus a handful of example rows. When it needs another cut of the data it calls the
drill-down tools (`tool.dataframe`), so pandas, not the LLM, does the arithmetic over rows. When a picture makes a
finding clearer it draws a chart with the shared chart tool (`tool.chart`), which checks the spec against the data;
a finding cites its chart by number, and the output carries the validated specs (`charts`), never figures.

A run has two separate phases, so helper tools and structured output never constrain each other:
1. Investigate: a tool loop over the helper tools with no response format. How the tools are bound
   (`tool_choice` auto / any / none, strict schemas) is configured in `Settings` (see `base.tool_loop`).
   Small models sometimes repeat the same drill-down call, so each drill-down tool is capped per run.
2. Report: one structured-output call over the transcript of phase 1 (also after hitting the step limit),
   which forces the model to answer with exactly the `AnalysisReport` schema.
"""

import json
import logging
from collections.abc import Callable
from datetime import date
from typing import Any, Literal

from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError

from base.agent_prop import AgentSpec, ModelRef, SubAgent
from base.contracts import ContextInput, Finding
from base.prompt import PromptRegistry
from base.tool_loop import build_tool_loop, run_tool_loop
from base.trace import Clipped
from config import Settings
from tool.calculator import calculator_tool
from tool.chart import ChartBoard
from tool.dataframe import build_dataframe_tools
from tool.time import build_time_tool
from util.chart import ChartLimits, ChartSpec
from util.profile import DatasetProfile, ProfileLimits, frame_from_rows, profile_frame, records

log = logging.getLogger(__name__)

DESCRIPTION = (
    "Analyses a table of data that has ALREADY been fetched and explains it: summaries, trends over time, "
    "growth and percent changes, comparisons between groups, top/bottom contributors and concentration, "
    "outliers, correlations. Statistics are computed with pandas; returns a short summary, findings with "
    "supporting figures, up to a few charts that illustrate them, caveats and the statistical profile. "
    "Use it after the data-fetching agent when the user asks why/how/what stands out, wants insights, or "
    "wants a comparison or trend explained. "
    "Do NOT use it to fetch data from the database, when the user only wants a chart drawn (no explanation), "
    "or when the user only wants the raw table or a single number that the fetched data already shows."
)

CONTEXT_INPUTS = (
    ContextInput(name="dataset", kind="dataset", description="The table to analyse."),
)


class AnalyseAgentIn(BaseModel):
    question: str = Field(description="The user's question the analysis must answer.")
    columns: list[str] = Field(description="Column names of the fetched table, in order.")
    rows: list[dict[str, Any]] = Field(description="Rows of the fetched table.")
    truncated: bool = Field(False, description="True when the fetch hit its row limit.")


class AnalysisReport(BaseModel):
    """Final answer of the analysis."""
    summary: str = Field("", description="2-4 sentences that directly answer the question.")
    findings: list[Finding] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    unanswerable: str | None = Field(None, description="Set only if the dataset cannot answer the question.")


class AnalyseAgentOut(BaseModel):
    status: Literal["ok", "refused", "error"]
    message: str | None = None  # refusal reason / error description
    summary: str = ""
    findings: list[Finding] = []
    caveats: list[str] = []
    charts: list[ChartSpec] = []  # validated on the input rows; a finding's `chart` is a number in this list
    profile: DatasetProfile | None = None  # deterministic statistics, reusable by the coordinator


class AnalyseAgent(SubAgent[AnalyseAgentIn, AnalyseAgentOut]):
    def __init__(self, chat: BaseChatModel, prompt: PromptRegistry, settings: Settings,
                 tools: list[BaseTool] | None = None, clock: Callable[[], date] = date.today):
        self.spec = AgentSpec(
            name="analyse",
            description=DESCRIPTION,
            context_inputs=CONTEXT_INPUTS,
            input_model=AnalyseAgentIn,
            output_model=AnalyseAgentOut,
            model=ModelRef(primary=settings.model_analyse, temperature=settings.llm_temperature,
                           max_retries=settings.llm_max_retries),
        )
        self.chat = chat
        self.reporter: Runnable = chat.with_structured_output(AnalysisReport, method=settings.llm_structured_method,
                                                              strict=settings.llm_structured_strict)
        self.prompt = prompt
        self.clock = clock
        # Static helper tools; the dataframe tools are added per run because they are bound to the data.
        self.tools = tools if tools is not None else [build_time_tool(clock), calculator_tool]
        self.limits = ProfileLimits(top_k=settings.analyse_top_k)
        self.sample_rows = settings.analyse_sample_rows
        self.tool_max_rows = settings.analyse_tool_max_rows
        self.recursion_limit = settings.analyse_recursion_limit
        self.log_max_chars = settings.log_max_chars
        self.max_data_tool_calls = settings.analyse_max_data_tool_calls
        self.tool_choice = settings.analyse_tool_choice
        self.tool_strict = settings.analyse_tool_strict
        self.max_charts = settings.analyse_max_charts
        self.chart_limits = ChartLimits(max_points=settings.chart_max_points,
                                        max_pie_slices=settings.chart_max_pie_slices,
                                        max_transforms=settings.chart_max_transforms)
        self.max_chart_calls = settings.analyse_max_charts * settings.chart_max_attempts  # rejected calls retry

    async def run(self, task: AnalyseAgentIn) -> AnalyseAgentOut:
        if not task.rows:
            return AnalyseAgentOut(status="error", message="no rows to analyse")

        df = frame_from_rows(task.columns, task.rows)
        profile = profile_frame(df, self.limits)
        log.debug("input | %d rows x %d columns | profile %s", len(df), len(df.columns),
                  Clipped(profile.model_dump(mode="json"), self.log_max_chars))
        messages: list[AnyMessage] = [
            SystemMessage(self.prompt.render(agent="analyse", name="system", today=self.clock().isoformat(),
                                             max_tool_rows=self.tool_max_rows, max_charts=self.max_charts)),
            HumanMessage(self._task_message(task, profile, records(df.head(self.sample_rows)))),
        ]
        # The dataframe and chart tools are bound to this run's data, so the phase-1 agent is built per run.
        data_tools = build_dataframe_tools(df, self.tool_max_rows, self.limits)
        board = ChartBoard(df, self.chart_limits, self.max_charts, max_calls=self.max_chart_calls)
        chart_tools = [board.tool()] if self.max_charts else []  # capped by the board itself
        # Only the drill-down tools are capped here; repeated identical calls are the failure mode of small models.
        loop = build_tool_loop(self.chat, [*self.tools, *data_tools, *chart_tools], self.tool_choice,
                               self.tool_strict,
                               middleware=[ToolCallLimitMiddleware(tool_name=t.name, run_limit=self.max_data_tool_calls)
                                           for t in data_tools])
        investigated = await run_tool_loop(loop, messages, self.recursion_limit)

        report = await self._report(investigated.messages)
        log.debug("finished | %d messages in the run | report %s", len(investigated.messages),
                  Clipped(report.model_dump(mode="json") if report else None, self.log_max_chars))
        if report is None:
            message = ("analysis did not finish within the step limit" if investigated.hit_step_limit
                       else "the model did not return an analysis report")
            return AnalyseAgentOut(status="error", message=message, profile=profile)
        if report.unanswerable:
            return AnalyseAgentOut(status="refused", message=report.unanswerable, profile=profile)
        # A finding may only cite a chart that was accepted.
        findings = [f if f.chart is None or 1 <= f.chart <= len(board.charts) else f.model_copy(update={"chart": None})
                    for f in report.findings]
        return AnalyseAgentOut(status="ok", summary=report.summary, findings=findings,
                               caveats=[*report.caveats, *board.caveats], charts=board.charts, profile=profile)

    async def _report(self, transcript: list[AnyMessage]) -> AnalysisReport | None:
        """Phase 2: the structured report, forced to the `AnalysisReport` schema, from the run's transcript."""
        ask = HumanMessage(self.prompt.render(agent="analyse", name="finalize"))
        try:
            return await self.reporter.ainvoke([*transcript, ask])
        except (OutputParserException, ValidationError) as e:  # malformed model output: report, don't crash
            log.warning("could not parse the report | %s", e)
            return None

    def _task_message(self, task: AnalyseAgentIn, profile: DatasetProfile, sample: list[dict[str, Any]]) -> str:
        return self.prompt.render(
            agent="analyse", name="task",
            question=task.question,
            row_count=profile.row_count,
            columns=task.columns,
            truncated=task.truncated,
            profile_json=profile.model_dump_json(exclude_none=True),
            sample=sample,
            sample_json=json.dumps(sample, ensure_ascii=False),
        )
