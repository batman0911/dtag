"""Composition root: builds every object once and wires them together. Nothing else instantiates infrastructure."""

import logging
from dataclasses import dataclass, field

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent.analyse import AnalyseAgent
from agent.chart import ChartAgent
from agent.dashboard import DashboardAgent
from agent.graph import Coordinator
from agent.planner import Planner
from agent.query import QueryAgent
from agent.smalltalk import SmalltalkAgent
from base.agent_registry import AgentRegistry
from base.db import Database
from base.llm import build_chat_model
from base.metadata import load_metadata
from base.prompt import PromptRegistry
from base.theme import ChartTheme, load_chart_theme
from base.trace import TraceHandler
from config import Settings
from security.policy import load_policy

log = logging.getLogger(__name__)


@dataclass
class Runtime:
    settings: Settings
    registry: AgentRegistry
    graph: CompiledStateGraph
    chart_theme: ChartTheme  # charts are drawn where results are shown, not by the chart agent
    db: Database | None = None
    callbacks: list[BaseCallbackHandler] = field(default_factory=list)  # attached to every chat turn

    async def close(self) -> None:
        if self.db is not None:
            await self.db.close()


async def build_runtime(settings: Settings) -> Runtime:
    db = Database(settings.app_database_url, settings.statement_timeout_ms, settings.db_schema)
    await db.open()
    try:
        # if await db.bypasses_rls():
        #     raise RuntimeError("the database role bypasses row-level security; connect with the app role")
        meta = await load_metadata(db)
        policy = load_policy(settings.policy_path)
        theme = load_chart_theme(settings.chart_theme_path)
    except Exception:
        await db.close()
        raise

    prompts = PromptRegistry()
    registry = AgentRegistry()
    registry.register(QueryAgent(build_chat_model(settings, settings.model_query), prompts, db, meta, policy, settings))
    registry.register(AnalyseAgent(build_chat_model(settings, settings.model_analyse), prompts, settings))
    registry.register(ChartAgent(build_chat_model(settings, settings.model_chart), prompts, settings))
    registry.register(DashboardAgent(build_chat_model(settings, settings.model_dashboard), prompts, settings))
    # Registered last: it describes the agents above to the user, from their own routing descriptions.
    capabilities = [s.description for s in registry.specs()]
    registry.register(SmalltalkAgent(build_chat_model(settings, settings.model_smalltalk), prompts, policy, meta,
                                     capabilities, settings))
    registry.freeze()

    coordinator_chat = build_chat_model(settings, settings.model_coordinator)
    planner = Planner(coordinator_chat, prompts, registry, settings)
    graph = Coordinator(registry, planner, coordinator_chat, prompts, settings).compile(InMemorySaver())
    callbacks: list[BaseCallbackHandler] = [TraceHandler(settings.log_max_chars)] if settings.log_level == "DEBUG" else []
    return Runtime(settings=settings, registry=registry, graph=graph, chart_theme=theme, db=db, callbacks=callbacks)
