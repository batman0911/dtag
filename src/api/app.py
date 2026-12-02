"""HTTP API over the coordinator graph.

The principal always comes from the bearer token (server side), never from the request body, and
conversation threads are namespaced by user so one user cannot resume another user's thread.
"""

import logging
import secrets
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from agent.planner import PlanError
from api.runtime import Runtime
from base.contracts import ConversationContext, Dataset, chart_specs_from, dashboard_from
from base.state import AgentResult, Step
from util.chart import ChartSpec, render_figure
from security.principal import Principal

log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 4000
THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS, description="The user's message.")
    thread_id: str | None = Field(None, pattern=THREAD_ID_PATTERN, description=(
        "Conversation id from a previous response, to continue it. Omit to start a new conversation."))


class DashboardChartView(BaseModel):
    width: str = Field(description="half | full: its place in the dashboard grid.")
    figure: dict[str, Any] = Field(description="Plotly figure (`data`, `layout`) drawn with the app theme.")


class DashboardView(BaseModel):
    title: str
    summary: str
    kpis: list[dict[str, Any]] = Field(description=(
        "KPI cards: `label`, `value`, `unit`, and when compared `period`, `previous`, `delta_pct`."))
    charts: list[DashboardChartView]
    insights: list[dict[str, Any]] = Field(description="`statement` + `evidence`.")
    caveats: list[str]


class AgentRun(BaseModel):
    stage: int
    agent: str
    request: str = Field(description="Instruction the coordinator gave this agent.")
    status: str = Field(description="ok | refused | error")
    message: str | None = None
    duration_ms: int
    output: dict[str, Any] | None = Field(None, description=(
        "The agent's output model as JSON: a table (`columns`, `rows`, `sql`), an analysis "
        "(`summary`, `findings`, `caveats`, `charts`), charts (`charts`) or a dashboard (`kpis`, `charts`, ...)."))
    inputs: dict[str, str] = Field(default_factory=dict, description=(
        "Conversation items the agent was given, by input name, e.g. {\"dataset\": \"ds2\"}."))
    figures: list[dict[str, Any]] = Field(default_factory=list, description=(
        "For a run with charts (chart, analysis): Plotly figures (`data`, `layout`) drawn from its `charts` specs "
        "and input dataset with the app theme, in order (a finding's `chart` number N is figures[N-1]). "
        "Render with Plotly.js `Plotly.newPlot(el, figure.data, figure.layout)`. Empty for a dashboard."))
    dashboard: DashboardView | None = Field(None, description=(
        "For a dashboard: KPI cards, insights and every chart drawn as a Plotly figure, ready to show in a canvas."))


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    stages: list[list[Step]] = Field(description="The plan: stages in order, agents in a stage ran in parallel.")
    runs: list[AgentRun]


class AgentInfo(BaseModel):
    name: str
    description: str


bearer = HTTPBearer(auto_error=False)


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def get_principal(runtime: Annotated[Runtime, Depends(get_runtime)],
                  credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Principal:
    if credentials is not None:
        for token, principal in runtime.settings.api_tokens.items():
            if secrets.compare_digest(token.encode(), credentials.credentials.encode()):
                return principal
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing bearer token",
                        headers={"WWW-Authenticate": "Bearer"})


def input_dataset(result: AgentResult, context: ConversationContext) -> Dataset | None:
    """The dataset a run was given (charts are drawn from the same rows they were validated on)."""
    return next((d for item_id in result.inputs.values() if (d := context.dataset(item_id))), None)


def draw(spec: dict[str, Any], dataset: Dataset, runtime: Runtime, agent: str) -> dict[str, Any] | None:
    try:
        return render_figure(ChartSpec.model_validate(spec), dataset.columns, dataset.rows, runtime.chart_theme,
                             runtime.settings.chart_max_transforms)
    except Exception:  # the spec was validated on these rows; a failure here is a bug, not a user error
        log.exception("chat | could not draw a chart of %s", agent)
        return None


def chart_figures(result: AgentResult, context: ConversationContext, runtime: Runtime) -> list[dict[str, Any]]:
    """The figures of a run's charts (not a dashboard's: those are in its view), from the dataset it was given.
    A chart that cannot be drawn is an empty figure, so the numbers findings cite still line up."""
    output = result.output or {}
    specs = chart_specs_from(output)
    dataset = input_dataset(result, context)
    if not specs or dataset is None or dashboard_from(output) is not None:
        return []
    return [draw(spec, dataset, runtime, result.agent) or {} for spec in specs]


def dashboard_view(result: AgentResult, context: ConversationContext, runtime: Runtime) -> dict[str, Any] | None:
    """A dashboard run ready to show: its text and KPI cards, and each chart drawn from its spec and the dataset."""
    output = dashboard_from(result.output or {})
    dataset = input_dataset(result, context)
    if output is None or dataset is None:
        return None
    charts = [{"width": c.get("width", "half"), "figure": figure} for c in output["charts"]
              if (figure := draw(c, dataset, runtime, result.agent))]
    return DashboardView(title=output.get("title", ""), summary=output.get("summary", ""), kpis=output["kpis"],
                         charts=charts, insights=output.get("insights") or [],
                         caveats=output.get("caveats") or []).model_dump()


def create_app(build_runtime: Callable[[], Awaitable[Runtime]]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = await build_runtime()
        try:
            yield
        finally:
            await app.state.runtime.close()

    app = FastAPI(title="dtag", description="Multi-agent data assistant", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/agents")
    async def agents(runtime: Annotated[Runtime, Depends(get_runtime)],
                     _: Annotated[Principal, Depends(get_principal)]) -> list[AgentInfo]:
        return [AgentInfo(name=s.name, description=s.description) for s in runtime.registry.specs()]

    @app.post("/chat")
    async def chat(body: ChatRequest, runtime: Annotated[Runtime, Depends(get_runtime)],
                   principal: Annotated[Principal, Depends(get_principal)]) -> ChatResponse:
        thread_id = body.thread_id or uuid.uuid4().hex
        config = {"configurable": {"thread_id": f"{principal.user_id}:{thread_id}"},
                  "recursion_limit": runtime.settings.coordinator_recursion_limit,
                  "callbacks": runtime.callbacks}
        turn = {"messages": [HumanMessage(body.question)], "question": body.question, "principal": principal}
        try:
            state = await runtime.graph.ainvoke(turn, config)
        except PlanError as e:
            log.warning("chat | planning failed | %s", e)
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "could not plan an answer; please rephrase") from e
        except Exception as e:  # LLM provider / graph failures: details stay in the logs
            log.exception("chat | turn failed")
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "the assistant failed to answer; try again") from e

        # DB numerics arrive as Decimal; send them as JSON numbers, not strings.
        # (dump in python mode first: pydantic's JSON mode would already have turned them into strings)
        context = state.get("context") or ConversationContext()
        runs = jsonable_encoder([{**r.model_dump(), "figures": chart_figures(r, context, runtime),
                                  "dashboard": dashboard_view(r, context, runtime)}
                                 for r in state.get("results") or []], custom_encoder={Decimal: float})
        return ChatResponse(
            thread_id=thread_id,
            answer=state.get("answer", ""),
            stages=state.get("stages", []),
            runs=[AgentRun.model_validate(r) for r in runs]
            )

    return app
