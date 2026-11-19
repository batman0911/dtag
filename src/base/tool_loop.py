"""Helper-tool loop for agents, kept separate from structured output.

`create_agent` has no `tool_choice` argument, and with `ToolStrategy` it forces `tool_choice="any"` on every
turn so the model always calls *some* tool. Agents here instead run a tool loop over their helper tools with no
response format (phase 1) and then get the structured result in a separate forced call (phase 2), so how the
helper tools are bound is a config choice:

- "auto": the model decides whether to call a tool at all.
- "any":  the model must call a tool on its first turn, then decides freely. Forcing every turn would never
          end: without a structured-output tool in the loop, a plain-text answer is the only way out.
- "none": no tool loop; the agent goes straight to the structured call.

`strict=True` asks the provider to enforce each tool's JSON schema on the arguments it generates.
"""

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

log = logging.getLogger(__name__)

ToolChoice = Literal["auto", "any", "none"]


def resolve_tool_choice(policy: ToolChoice, messages: list[AnyMessage]) -> str:
    """The `tool_choice` to bind for the next model turn under `policy`."""
    if policy == "any" and not any(isinstance(m, ToolMessage) for m in messages):
        return "any"
    return "auto"


class ToolChoiceMiddleware(AgentMiddleware):
    def __init__(self, policy: ToolChoice, strict: bool):
        super().__init__()
        self.policy = policy
        self.strict = strict

    def _apply(self, request: ModelRequest) -> ModelRequest:
        settings = {**request.model_settings, "strict": True} if self.strict else request.model_settings
        return request.override(tool_choice=resolve_tool_choice(self.policy, request.messages),
                                model_settings=settings)

    def wrap_model_call(self, request: ModelRequest,
                        handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        return handler(self._apply(request))

    async def awrap_model_call(self, request: ModelRequest,
                               handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        return await handler(self._apply(request))


def build_tool_loop(chat: BaseChatModel, tools: Sequence[BaseTool], policy: ToolChoice, strict: bool,
                    middleware: Sequence[AgentMiddleware] = ()) -> CompiledStateGraph | None:
    """The phase-1 agent over `tools`, or None when `policy` is "none" or there are no tools."""
    if policy == "none" or not tools:
        return None
    return create_agent(model=chat, tools=list(tools),
                        middleware=[ToolChoiceMiddleware(policy, strict), *middleware])


@dataclass(frozen=True)
class ToolLoopResult:
    messages: list[AnyMessage]  # the transcript, ready to be sent to the structured-output call
    hit_step_limit: bool


async def run_tool_loop(agent: CompiledStateGraph | None, messages: list[AnyMessage],
                        recursion_limit: int) -> ToolLoopResult:
    """Run phase 1. Streams instead of ainvoke, so the work done so far survives hitting the step limit."""
    if agent is None:
        return ToolLoopResult(messages=messages, hit_step_limit=False)
    state: dict[str, Any] = {"messages": messages}
    hit_step_limit = False
    try:
        async for state in agent.astream({"messages": messages}, config={"recursion_limit": recursion_limit},
                                         stream_mode="values"):
            pass
    except GraphRecursionError:
        log.warning("tool loop exceeded %d steps | continuing from its transcript", recursion_limit)
        hit_step_limit = True
    transcript: list[AnyMessage] = state["messages"]
    # A cut-off run may end with tool calls that were never answered; providers reject such a transcript.
    if isinstance(transcript[-1], AIMessage) and transcript[-1].tool_calls:
        transcript = transcript[:-1]
    return ToolLoopResult(messages=transcript, hit_step_limit=hit_step_limit)
