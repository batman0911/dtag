from __future__ import annotations

import asyncio
import json
import logging
import operator
from dataclasses import dataclass, field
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

from base.contracts import ContextInput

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
    timeout: int = 60


class ModelFactory:
    """Single place that knows about providers. Swap via config, not code."""

    def __init__(self, overrides: dict[str, BaseChatModel] | None = None):
        # overrides: inject fakes in tests, or pre-configured clients (proxy, Azure, ...)
        self._overrides = overrides or {}
        # Per-instance cache: lives and dies with the factory (no leaked `self`).
        self._cache: dict[tuple[str, float, int, float], BaseChatModel] = {}

    def chat(self, model: str, temperature: float, max_retries: int, timeout_s: float) -> BaseChatModel:
        if model in self._overrides:
            return self._overrides[model]
        key = (model, temperature, max_retries, timeout_s)
        if key not in self._cache:
            self._cache[key] = init_chat_model(model, temperature=temperature,
                                               max_retries=max_retries, timeout=timeout_s)
        return self._cache[key]

    def _all(self, ref: ModelRef) -> list[BaseChatModel]:
        return [self.chat(m, ref.temperature, ref.max_retries, ref.timeout)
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
    context_inputs: tuple[ContextInput, ...] = ()  # conversation-context items this agent consumes

    def __post_init__(self) -> None:
        names = [i.name for i in self.context_inputs]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.name}: duplicate context input names {names}")
        if sum(i.kind == "dataset" for i in self.context_inputs) > 1:
            raise ValueError(f"{self.name}: at most one dataset input (it fills columns/rows/truncated)")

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