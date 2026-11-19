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

from base.agent_prop import SubAgent, AgentSpec

log = logging.getLogger("multi_agent")

InT = TypeVar("InT", bound=BaseModel)
OutT = TypeVar("OutT", bound=BaseModel)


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
        # s.input_model.model_json_schema()
        # s.output_model.model_json_schema()
        self._agents[s.name] = agent
        log.info("registry | registered %s v%s | model %s", s.name, s.version, s.model.primary)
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









