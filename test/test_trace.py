"""DEBUG tracing: every LLM call names the agent that made it, and the coordinator logs its decisions."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from base.trace import LOG_FORMAT, AgentFilter, Clipped, TraceHandler, agent_scope, clip
from config import Settings
from fakes import scripted
from test_graph import USER, FakeAgent, SummaryOut, TABLE_INPUT, TableIn, agents, build, plan, spec


class AskingAgent(FakeAgent):
    """A subagent that makes its own LLM call, as the real ones do."""

    def __init__(self, chat: BaseChatModel):
        super().__init__(spec("chart", TableIn, SummaryOut, TABLE_INPUT), SummaryOut(status="ok"))
        self.chat = chat

    async def run(self, task: BaseModel) -> BaseModel:
        await self.chat.ainvoke([HumanMessage("draw it")])
        return await super().run(task)


def lines(caplog) -> list[str]:
    """Records as `agent | message`, the fields LOG_FORMAT adds around them aside."""
    return [f"{r.agent} | {r.getMessage()}" for r in caplog.records]


async def test_debug_trace_names_each_agent_and_logs_each_step(caplog):
    fakes = {**agents(), "chart": AskingAgent(scripted([AIMessage("a line chart")]))}
    graph, _, _ = build(fakes, [plan(["query"], ["analyse", "chart"])])
    caplog.handler.addFilter(AgentFilter())

    with caplog.at_level(logging.DEBUG):
        await graph.ainvoke({"messages": [HumanMessage("revenue, analyse and chart")], "question": "q",
                             "principal": USER},
                            {"configurable": {"thread_id": "t"}, "callbacks": [TraceHandler(max_chars=300)]})

    out = lines(caplog)
    has = lambda prefix: any(line.startswith(prefix) for line in out)  # noqa: E731
    assert has("coordinator.plan | llm call | ") and has("coordinator.answer | llm done | ")
    # The subagent's own call, made inside a parallel Send branch, carries its name.
    assert has("chart | llm call | ") and any(l.startswith("chart | llm done") and "a line chart" in l for l in out)
    assert has("query | run_agent | input | stage 1 | ") and has("query | run_agent | output | ok | ")
    assert has("coordinator | route | chart | input 'dataset' <- ds1 (ref)")
    assert has("coordinator | advance | bind | chart | inputs ['dataset'] -> ds1")
    # Each node logs the state it starts from and the update it returns, with the conversation context.
    for node, agent in (("plan", "coordinator.plan"), ("advance", "coordinator"), ("answer", "coordinator.answer")):
        assert has(f"{agent} | {node} | state in | ") and has(f"{agent} | {node} | update | ")
    first_advance_update = next(l for l in out if l.startswith("coordinator | advance | update | "))
    assert '"latest": "ds1"' in first_advance_update and "fetched for: query request" in first_advance_update


async def test_info_level_logs_no_trace(caplog):
    graph, _, _ = build(agents(), [plan(["query"])])
    with caplog.at_level(logging.INFO):
        await graph.ainvoke({"messages": [HumanMessage("q")], "question": "q", "principal": USER},
                            {"configurable": {"thread_id": "t"}, "callbacks": [TraceHandler(max_chars=200)]})
    assert "llm call" not in caplog.text and "state in" not in caplog.text
    assert "plan | stages [['query']] | reasoning test" in caplog.text


def test_log_format_has_pipe_separated_fields_with_agent_and_line():
    record = logging.LogRecord("agent.query", logging.INFO, "/src/agent/query.py", 42, "sql | %s", ("SELECT 1",), None)
    with agent_scope("query"):
        AgentFilter().filter(record)
    line = logging.Formatter(LOG_FORMAT).format(record)
    assert line.split(" | ")[1:] == ["INFO ", "query", "query.py:42", "sql", "SELECT 1"]


def test_clip_and_lazy_clipped():
    assert clip({"a": "x" * 50}, 10) == '{"a": "xxx... <+49 chars>'
    assert str(Clipped("short", 10)) == "short"


def test_log_level_setting_is_case_insensitive():
    assert Settings(_env_file=None, log_level="debug").log_level == "DEBUG"
    assert Settings(_env_file=None).log_level == "INFO"
