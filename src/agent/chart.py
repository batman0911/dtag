"""Chart subagent: decides how to chart rows already fetched by the coordinator.

The LLM only returns a structured `ChartSpec` (chart type, columns, transforms, aggregation, titles), from a
column profile plus a few example rows, never the whole table. Code validates the spec against the data, including
preparing it to check size limits, and feeds problems back to the LLM. The output is the validated spec only: no
figure and no copy of the data. Whoever shows the chart renders it with `util.chart.render_figure` from the spec
and the same dataset.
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
from base.contracts import ContextInput
from base.prompt import PromptRegistry
from base.trace import Clipped
from config import Settings
from util.chart import ChartLimits, ChartSpec, check_size, prepare_frame, repair_spec, validate_spec
from util.profile import ProfileLimits, frame_from_rows, profile_column, records
from util.transform import TransformError, apply_transforms

log = logging.getLogger(__name__)

DESCRIPTION = (
    "Draws ONE chart (bar, line, area, scatter, pie, histogram, box or heatmap) from a table of data that has "
    "ALREADY been fetched, and returns a validated chart spec (chart type, columns, transforms, titles) that is "
    "rendered as a themed Plotly chart. "
    "Use it when the user asks to plot, chart, graph or visualise data, or when a trend/comparison is "
    "clearer as a picture; run it after the data-fetching agent. "
    "Do NOT use it to fetch data, to explain or analyse numbers in words, or when there is no tabular data."
)

CONTEXT_INPUTS = (
    ContextInput(name="dataset", kind="dataset", description="The table to draw."),
)


class ChartAgentIn(BaseModel):
    """Everything the chart agent gets: the request and the table to draw. No conversation history."""

    question: str = Field(description=(
        "What to visualise, self-contained and in the user's language (e.g. 'monthly revenue by region "
        "as a line chart'). Chart titles follow its language."))
    columns: list[str] = Field(description="Column names of the fetched table, in order (keys of every row).")
    rows: list[dict[str, Any]] = Field(description="Rows of the fetched table, one dict per row keyed by `columns`.")
    truncated: bool = Field(False, description="True when the fetch hit its row limit; reported as a caveat.")


class ChartPlan(ChartSpec):
    """Structured response of the LLM: a chart spec, or why no chart makes sense."""

    unchartable: str | None = Field(None, description=(
        "Set only when no meaningful chart can be drawn from this data: a short reason for the user."))


class ChartAgentOut(BaseModel):
    """Result of one chart run. Self-contained: the coordinator acts on `status` without parsing text."""

    status: Literal["ok", "refused", "error"] = Field(description=(
        "'ok': `spec` is set. 'refused': the data cannot be charted meaningfully; explain "
        "`message` to the user. 'error': no valid spec after the allowed attempts, or no rows."))
    message: str | None = Field(None, description="Reason when status is 'refused' or 'error'.")
    spec: ChartSpec | None = Field(None, description=(
        "The chart, validated against the input rows: chart type, columns, transforms, aggregation, sort, titles. "
        "Render it with `util.chart.render_figure(spec, columns, rows, theme, ...)` on those same rows."))
    caveats: list[str] = Field(default_factory=list, description="Limitations the user should know about.")


class ChartAgent(SubAgent[ChartAgentIn, ChartAgentOut]):
    def __init__(self, chat: BaseChatModel, prompt: PromptRegistry, settings: Settings):
        self.spec = AgentSpec(
            name="chart",
            description=DESCRIPTION,
            context_inputs=CONTEXT_INPUTS,
            input_model=ChartAgentIn,
            output_model=ChartAgentOut,
            model=ModelRef(primary=settings.model_chart, temperature=settings.llm_temperature,
                           max_retries=settings.llm_max_retries),
        )
        self.planner: Runnable = chat.with_structured_output(ChartPlan, method=settings.llm_structured_method,
                                                             strict=settings.llm_structured_strict)
        self.prompt = prompt
        self.limits = ChartLimits(max_points=settings.chart_max_points,
                                  max_pie_slices=settings.chart_max_pie_slices,
                                  max_transforms=settings.chart_max_transforms)
        self.sample_rows = settings.chart_sample_rows
        self.max_attempts = settings.chart_max_attempts
        self.log_max_chars = settings.log_max_chars
        self.system_prompt = prompt.render(agent="chart", name="system", max_points=self.limits.max_points,
                                           max_pie_slices=self.limits.max_pie_slices,
                                           max_transforms=self.limits.max_transforms)

    async def run(self, task: ChartAgentIn) -> ChartAgentOut:
        if not task.rows:
            return ChartAgentOut(status="error", message="no rows to chart")

        df = frame_from_rows(task.columns, task.rows)
        messages: list[AnyMessage] = [SystemMessage(self.system_prompt),
                                      HumanMessage(self._task_message(task, df))]
        errors: list[str] = []
        for attempt in range(1, self.max_attempts + 1):
            if errors:
                log.debug("attempt %d | retrying after | %s", attempt, errors)
            try:
                plan: ChartPlan | None = await self.planner.ainvoke(messages)
            except (OutputParserException, ValidationError) as e:  # malformed structured output: let the model correct it
                errors = [str(e)]
                messages.append(HumanMessage(self._retry_message(None, errors)))
                continue
            if plan is None:
                errors = ["no chart spec returned"]
                messages.append(HumanMessage(self._retry_message(None, errors)))
                continue
            log.debug("attempt %d | spec %s", attempt, Clipped(plan.model_dump(mode="json"), self.log_max_chars))
            if plan.unchartable:
                return ChartAgentOut(status="refused", message=plan.unchartable)

            spec = ChartSpec(**plan.model_dump(exclude={"unchartable"}))
            try:
                shaped, applied = apply_transforms(df, spec.transforms, self.limits.max_transforms)
            except TransformError as e:
                errors = [str(e)]
                messages.append(HumanMessage(self._retry_message(spec, errors)))
                continue
            spec, repairs = repair_spec(spec.model_copy(update={"transforms": applied}), shaped)
            if repairs:
                log.debug("attempt %d | repaired spec | %s", attempt, repairs)
            errors = validate_spec(spec, shaped, self.limits)
            if not errors:
                data = prepare_frame(spec, shaped)
                errors = check_size(spec, data, self.limits)
            if errors:
                messages.append(HumanMessage(self._retry_message(spec, errors)))
                continue

            caveats = [*repairs, *(["The data was truncated by the row limit; the chart may be incomplete."]
                                   if task.truncated else [])]
            return ChartAgentOut(status="ok", spec=spec, caveats=caveats)

        log.warning("spec still invalid after %d attempts | %s", self.max_attempts, errors)
        return ChartAgentOut(status="error", message="could not build a valid chart: " + "; ".join(errors))

    def _task_message(self, task: ChartAgentIn, df: pd.DataFrame) -> str:
        columns = [profile_column(df[c], ProfileLimits()).model_dump(exclude_none=True) for c in df.columns]
        sample = records(df.head(self.sample_rows))
        return self.prompt.render(
            agent="chart", name="task",
            question=task.question, row_count=len(df), truncated=task.truncated,
            columns_json=json.dumps(columns, ensure_ascii=False),
            sample=sample, sample_json=json.dumps(sample, ensure_ascii=False),
        )

    def _retry_message(self, spec: ChartSpec | None, errors: list[str]) -> str:
        previous = spec.model_dump_json(exclude_none=True) if spec else ""
        return self.prompt.render(agent="chart", name="retry", previous=previous, errors=errors)
