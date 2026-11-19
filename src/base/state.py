"""Coordinator graph state. Only the coordinator reads it; subagents get a typed input built from it."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from base.contracts import ConversationContext, TaskContext
from security.principal import Principal

AgentStatus = Literal["ok", "refused", "error"]


class Step(BaseModel):
    agent: str
    request: str = Field(description="Self-contained instruction for this agent, written by the planner.")
    refs: dict[str, str] = Field(default_factory=dict, description=(
        "Context input name -> id of an existing conversation-context item (see AgentSpec.context_inputs). "
        "An input without a ref and not awaiting gets the latest item of its kind."))
    awaiting: list[str] = Field(default_factory=list, description=(
        "Context inputs waiting for an item an earlier stage of this plan produces. The coordinator moves "
        "each into `refs` once that stage is done; one still waiting at run time gets no item."))


class AgentResult(BaseModel):
    """Outcome of one subagent run, as the coordinator records it."""
    stage: int
    agent: str
    request: str
    status: AgentStatus
    message: str | None = None
    output: dict[str, Any] | None = None  # the subagent's output model, dumped
    inputs: dict[str, str] = {}  # context input name -> id of the item it was given, e.g. {"dataset": "ds2"}
    duration_ms: int = 0


def append_or_reset(left: list[AgentResult] | None, right: list[AgentResult] | None) -> list[AgentResult]:
    """Parallel branches append their results; a new turn resets the list by writing None."""
    return [] if right is None else [*(left or []), *right]


class CoordinatorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation history (coordinator only)
    question: str                                          # the current user turn
    principal: Principal
    stages: list[list[Step]]                               # stages run in order; steps in a stage in parallel
    stage: int                                             # index of the next stage to run
    results: Annotated[list[AgentResult], append_or_reset]
    context: ConversationContext                           # persists across turns; see base.contracts
    answer: str


class AgentCall(TypedDict):
    """Payload of one `Send` branch: the step and the only context its input may be built from."""
    stage: int
    step: Step
    context: TaskContext
    inputs: dict[str, str]  # which context items `context` holds, by input name (recorded on the result)
