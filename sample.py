"""
Hub-and-spoke multi-agent reference — LangChain v1 + LangGraph version.

Layers
- LangChain : provider-agnostic models (init_chat_model), structured output, fallbacks.
- Registry  : AgentSpec contracts, validated + frozen at startup, injected.
- LangGraph : Coordinator as a StateGraph
                coordinator --(tool_calls)--> Send fan-out --> run_agent (xN, parallel)
                     ^                                          |
                     +------------------------------------------+
              HITL via interrupt() + checkpointer.

Principles kept from the previous version
- Coordinator only knows AgentSpec (Mediator; subagents never talk to each other).
- Subagents get only validated, self-contained input (no inherited context).
- Approval / side-effect rules are enforced in code, not in prompts.
- Errors come back as structured ToolMessages so the coordinator can recover.
- Graph state is JSON-friendly (LangChain messages + dicts), no SDK objects.

pip install -U langchain langgraph langchain-anthropic langchain-openai
"""

from __future__ import annotations

import asyncio
import json
import logging
import operator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Annotated, Any, Generic, TypedDict, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger("multi_agent")

InT = TypeVar("InT", bound=BaseModel)
OutT = TypeVar("OutT", bound=BaseModel)


# ---------------------------------------------------------------------------
# 1. Model layer (provider-agnostic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelRef:
    """'provider:model' strings, e.g. 'anthropic:claude-sonnet-5-5', 'openai:gpt-5.5'."""
    primary: str
    fallbacks: tuple[str, ...] = ()
    temperature: float = 0.0
    max_retries: int = 2
    timeout_s: float = 60.0


class ModelFactory:
    """Single place that knows about providers. Swap via config, not code."""

    def __init__(self, overrides: dict[str, BaseChatModel] | None = None):
        # overrides: inject fakes in tests, or pre-configured clients (proxy, Azure, ...)
        self._overrides = overrides or {}

    @lru_cache(maxsize=64)
    def chat(self, model: str, temperature: float, max_retries: int, timeout_s: float) -> BaseChatModel:
        if model in self._overrides:
            return self._overrides[model]
        return init_chat_model(model, temperature=temperature,
                               max_retries=max_retries, timeout=timeout_s)

    def _all(self, ref: ModelRef) -> list[BaseChatModel]:
        return [self.chat(m, ref.temperature, ref.max_retries, ref.timeout_s)
                for m in (ref.primary, *ref.fallbacks)]

    def structured(self, ref: ModelRef, schema: type[BaseModel]) -> Runnable:
        """Structured output with cross-provider fallback.
        with_structured_output is applied per model BEFORE with_fallbacks,
        because each provider implements it differently."""
        chains = [m.with_structured_output(schema) for m in self._all(ref)]
        return chains[0].with_fallbacks(chains[1:]) if len(chains) > 1 else chains[0]

    def with_tools(self, ref: ModelRef, tools: list[dict]) -> Runnable:
        bound = [m.bind_tools(tools) for m in self._all(ref)]
        return bound[0].with_fallbacks(bound[1:]) if len(bound) > 1 else bound[0]


# ---------------------------------------------------------------------------
# 2. Contract
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentSpec:
    name: str                          # ^[a-zA-Z0-9_-]{1,64}$
    description: str                   # routing doc: what / when / when NOT
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    model: ModelRef
    version: str = "1.0.0"
    side_effects: bool = False
    requires_approval: bool = False
    timeout_s: float = 120.0
    tags: tuple[str, ...] = ()

    def as_tool(self) -> dict:
        """OpenAI-style tool dict; LangChain converts it for every provider."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }


class SubAgent(Generic[InT, OutT]):
    spec: AgentSpec

    async def run(self, task: InT) -> OutT:
        raise NotImplementedError


class LLMSubAgent(SubAgent[InT, OutT]):
    """Template Method: fixed skeleton, subclasses set system_prompt / render_task."""

    system_prompt: str = ""

    def __init__(self, models: ModelFactory):
        self._chain = models.structured(self.spec.model, self.spec.output_model)

    def render_task(self, task: InT) -> str:
        return task.model_dump_json(indent=2)

    async def run(self, task: InT) -> OutT:
        return await self._chain.ainvoke([
            SystemMessage(self.system_prompt),
            HumanMessage(self.render_task(task)),
        ])


# ---------------------------------------------------------------------------
# 3. Registry
# ---------------------------------------------------------------------------

class RegistryError(Exception):
    pass


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, SubAgent] = {}
        self._frozen = False

    def register(self, agent: SubAgent) -> SubAgent:
        if self._frozen:
            raise RegistryError("Registry is frozen; register agents at startup only.")
        s = agent.spec
        if s.name in self._agents:
            raise RegistryError(f"Duplicate agent name: {s.name}")
        if len(s.description.strip()) < 40:
            raise RegistryError(f"{s.name}: description too short to route on.")
        s.input_model.model_json_schema()
        s.output_model.model_json_schema()
        self._agents[s.name] = agent
        log.info("registered %s v%s (%s)", s.name, s.version, s.model.primary)
        return agent

    def freeze(self) -> "AgentRegistry":
        if not self._agents:
            raise RegistryError("No agents registered.")
        self._frozen = True
        return self

    def get(self, name: str) -> SubAgent:
        try:
            return self._agents[name]
        except KeyError:
            raise RegistryError(f"Unknown agent: {name}") from None

    def specs(self, tags: set[str] | None = None) -> list[AgentSpec]:
        out = [a.spec for a in self._agents.values()]
        return [s for s in out if not tags or tags & set(s.tags)]

    def routing_tools(self, tags: set[str] | None = None) -> list[dict]:
        return [s.as_tool() for s in self.specs(tags)]


# ---------------------------------------------------------------------------
# 4. Coordinator as a LangGraph StateGraph
# ---------------------------------------------------------------------------

class CoordinatorState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    trace: Annotated[list[dict], operator.add]     # reducer: parallel branches append
    turns: int


class AgentCall(TypedDict):
    """Payload for one Send() branch. Only the tool call, not the conversation."""
    call: dict


COORDINATOR_SYSTEM = (
    "You are a coordinator. Decompose the user's goal and delegate to the available "
    "agents (exposed as tools). Pass each agent ALL context it needs: agents do not see "
    "this conversation. Call independent agents in parallel. If an agent returns an "
    "error, decide whether to retry with corrected input, use another agent, or report "
    "the limitation. Finish with a synthesized answer."
)


@dataclass
class CoordinatorConfig:
    model: ModelRef
    max_turns: int = 12
    tags: set[str] | None = None
    system_prompt: str = COORDINATOR_SYSTEM


def build_coordinator(registry: AgentRegistry, models: ModelFactory,
                      cfg: CoordinatorConfig, checkpointer=None):
    llm = models.with_tools(cfg.model, registry.routing_tools(cfg.tags))

    # -- node: coordinator LLM -------------------------------------------------
    async def coordinator(state: CoordinatorState) -> dict:
        if state.get("turns", 0) >= cfg.max_turns:
            return {"messages": [AIMessage("[stopped: max_turns reached]")]}
        msgs = [SystemMessage(cfg.system_prompt), *state["messages"]]
        ai = await llm.ainvoke(msgs)
        return {"messages": [ai], "turns": state.get("turns", 0) + 1}

    # -- edge: Scatter (fan-out) or finish -------------------------------------
    def route(state: CoordinatorState):
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if not calls:
            return END
        return [Send("run_agent", AgentCall(call=c)) for c in calls]

    # -- node: run one subagent (validate -> gate -> run -> result/error) ------
    async def run_agent(payload: AgentCall) -> dict:
        call = payload["call"]
        name, call_id = call["name"], call["id"]

        def error(kind: str, detail: str, retryable: bool) -> dict:
            body = json.dumps({"error": kind, "detail": detail, "retryable": retryable})
            return {
                "messages": [ToolMessage(body, tool_call_id=call_id, name=name, status="error")],
                "trace": [{"agent": name, "status": "error", "kind": kind}],
            }

        try:
            agent = registry.get(name)
        except RegistryError as e:
            return error("unknown_agent", str(e), False)
        spec = agent.spec

        try:
            task = spec.input_model.model_validate(call["args"])
        except ValidationError as e:
            return error("invalid_input", e.json(), True)

        if spec.requires_approval or spec.side_effects:
            # Pauses the graph; resume with Command(resume={"approved": bool, ...}).
            decision = interrupt({
                "type": "approval",
                "agent": spec.name,
                "version": spec.version,
                "input": task.model_dump(),
            })
            if not (isinstance(decision, dict) and decision.get("approved")):
                return error("approval_denied", f"{spec.name} was not approved.", False)

        try:
            out = await asyncio.wait_for(agent.run(task), timeout=spec.timeout_s)
        except asyncio.TimeoutError:
            return error("timeout", f"{spec.name} exceeded {spec.timeout_s}s", True)
        except Exception as e:                                   # noqa: BLE001
            log.exception("agent %s failed", spec.name)
            return error("agent_failure", repr(e), True)

        return {
            "messages": [ToolMessage(out.model_dump_json(), tool_call_id=call_id, name=name)],
            "trace": [{"agent": name, "version": spec.version, "status": "ok"}],
        }

    g = StateGraph(CoordinatorState)
    g.add_node("coordinator", coordinator)
    g.add_node("run_agent", run_agent)
    g.add_edge(START, "coordinator")
    g.add_conditional_edges("coordinator", route, ["run_agent", END])
    g.add_edge("run_agent", "coordinator")      # Gather: all branches join here
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# ---------------------------------------------------------------------------
# 5. Example subagents
# ---------------------------------------------------------------------------

FAST = ModelRef("anthropic:claude-haiku-5-5", fallbacks=("openai:gpt-5.4-mini",))
SMART = ModelRef("anthropic:claude-sonnet-5-5", fallbacks=("openai:gpt-5.5",))


class ResearchIn(BaseModel):
    question: str = Field(description="Self-contained research question.")
    constraints: list[str] = Field(default_factory=list,
                                   description="Scope limits, e.g. date range, region.")


class Finding(BaseModel):
    claim: str
    source: str


class ResearchOut(BaseModel):
    findings: list[Finding]
    open_questions: list[str] = []


class ResearchAgent(LLMSubAgent[ResearchIn, ResearchOut]):
    spec = AgentSpec(
        name="research",
        description=(
            "Gathers factual findings with sources for ONE focused question. "
            "Use for fact-finding. Do NOT use for writing final prose or for "
            "actions that change external systems. Input must be self-contained."
        ),
        input_model=ResearchIn, output_model=ResearchOut, model=FAST, tags=("read",),
    )
    system_prompt = "You are a careful researcher. Every claim must cite a source."


class ReportIn(BaseModel):
    audience: str
    findings: list[Finding]
    length_words: int = 300


class ReportOut(BaseModel):
    title: str
    body: str


class ReportWriterAgent(LLMSubAgent[ReportIn, ReportOut]):
    spec = AgentSpec(
        name="report_writer",
        description=(
            "Turns a list of sourced findings into a concise report for a given "
            "audience. Use only AFTER findings exist. Does not do research and "
            "must not add claims that are not in the findings."
        ),
        input_model=ReportIn, output_model=ReportOut, model=SMART, tags=("write",),
    )
    system_prompt = "You write clear, faithful reports. Never invent facts."


class PublishIn(BaseModel):
    title: str
    body: str
    channel: str = Field(description="Destination, e.g. 'wiki' or 'slack:#eng'.")


class PublishOut(BaseModel):
    url: str


class PublishAgent(SubAgent[PublishIn, PublishOut]):
    """Non-LLM subagent with side effects -> goes through the approval interrupt."""
    spec = AgentSpec(
        name="publish",
        description=(
            "Publishes a finished report to an internal channel. Has side effects. "
            "Use only when the user explicitly asked to publish, after the report exists."
        ),
        input_model=PublishIn, output_model=PublishOut, model=FAST,
        side_effects=True, requires_approval=True, tags=("write",),
    )

    async def run(self, task: PublishIn) -> PublishOut:
        return PublishOut(url=f"https://wiki.local/{task.title.lower().replace(' ', '-')}")


# ---------------------------------------------------------------------------
# 6. Wiring + run with HITL resume
# ---------------------------------------------------------------------------

def build(models: ModelFactory | None = None, checkpointer=None):
    models = models or ModelFactory()
    registry = AgentRegistry()
    registry.register(ResearchAgent(models))
    registry.register(ReportWriterAgent(models))
    registry.register(PublishAgent())
    registry.freeze()
    return build_coordinator(registry, models, CoordinatorConfig(model=SMART), checkpointer)


async def run_with_hitl(graph, goal: str, thread_id: str, approve) -> CoordinatorState:
    """approve(interrupt_payload) -> dict like {'approved': True}. Replace with a review queue."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    result = await graph.ainvoke({"messages": [HumanMessage(goal)], "trace": [], "turns": 0}, config)
    while "__interrupt__" in result:
        resumes = {i.id: approve(i.value) for i in result["__interrupt__"]}
        result = await graph.ainvoke(Command(resume=resumes), config)
    return result


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    graph = build()
    state = await run_with_hitl(
        graph,
        "Tóm tắt xu hướng agentic AI năm 2026 cho đội kỹ thuật rồi publish lên wiki.",
        thread_id="demo-1",
        approve=lambda p: {"approved": input(f"Approve {p['agent']}? [y/N] ") == "y"},
    )
    print(state["messages"][-1].text)
    print(json.dumps(state["trace"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())