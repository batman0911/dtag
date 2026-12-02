"""The shared chart tool: an agent's LLM proposes a chart spec, code checks it against the run's data.

There is no LLM in here. The calling model fills a `ChartSpec` (chart type, columns, transforms, aggregation,
titles; colours always come from the app theme) and `ChartBoard.submit` runs the whole deterministic check
(`util.chart.check_chart`). An accepted chart gets a number the agent can cite (e.g. a finding's `chart`); a
rejected one comes back with actionable errors so the model can fix it on its next call.

A board is bound to one run's DataFrame and keeps the charts that run accepted, so an agent builds one per run
(like the dataframe tools). Agents use it two ways, with the same checks and messages:
- `board.tool()`: a LangChain tool the model calls inside its tool loop (analyse, dashboard);
- `board.submit(spec)`: called from code with a spec the model returned as structured output (chart agent).
"""

from typing import Any, Literal

import pandas as pd
from langchain_core.tools import BaseTool, tool
from tool.base import ToolResult
from util.chart import ChartLimits, ChartSpec, check_chart

CHART_TOOL_NAME = "draw_chart"


class ChartToolResult(ToolResult):
    status: Literal["ok", "error"]
    chart: int | None = None  # number of the accepted chart, to cite it
    errors: list[str] = []    # what to fix before calling again
    notes: list[str] = []     # repairs applied to an accepted chart


class ChartBoard:
    """The charts accepted in one run, numbered from `first_number`: at most `max_charts` of them, out of at most
    `max_calls` submissions (rejected ones included), so a model stuck on a broken chart cannot loop for long.
    The caps live here rather than in tool-call middleware, which would cost the agent's tool loop extra steps."""

    def __init__(self, df: pd.DataFrame, limits: ChartLimits, max_charts: int, max_calls: int,
                 first_number: int = 1):
        self.df = df
        self.limits = limits
        self.max_charts = max_charts
        self.max_calls = max_calls
        self.first_number = first_number
        self.calls = 0
        self.charts: list[ChartSpec] = []
        self.caveats: list[str] = []  # repairs, for the user

    @property
    def full(self) -> bool:
        return len(self.charts) >= self.max_charts

    def submit(self, spec: ChartSpec) -> ChartToolResult:
        if self.full:
            return ChartToolResult(status="error", errors=[
                f"chart limit reached ({self.max_charts}); do not add more charts"])
        if self.calls >= self.max_calls:
            return ChartToolResult(status="error", errors=[
                f"no chart attempts left ({self.max_calls}); stop drawing and continue without this chart"])
        self.calls += 1
        checked = check_chart(spec, self.df, self.limits)
        if checked.errors:
            return ChartToolResult(status="error", errors=checked.errors)
        self.charts.append(checked.spec)
        self.caveats += checked.repairs
        return ChartToolResult(status="ok", chart=self.first_number + len(self.charts) - 1, notes=checked.repairs)

    def tool(self) -> BaseTool:
        board = self

        @tool(CHART_TOOL_NAME, args_schema=ChartSpec)
        def draw_chart(**kwargs: Any) -> ChartToolResult:
            """Add one chart of the dataset. Returns its number, or errors to fix before calling again.

            Pick the chart type, the exact columns (or columns derived with `transforms`), the aggregation and
            the titles in the user's language. Colours come from the app theme. One call per chart; a chart
            that was accepted is kept, so never submit it again.
            """
            # Arguments that do not fit the schema never get here: the agent's tool loop sends the error back.
            return board.submit(ChartSpec(**kwargs))

        return draw_chart
