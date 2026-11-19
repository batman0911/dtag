"""QueryAgent in isolation: scripted LLM, in-memory policy/schema, fake database (no network, no Postgres)."""

from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.query import QueryAgent, QueryAgentIn
from base.metadata import Column, SchemaMetadata
from base.prompt import PromptRegistry
from config import Settings
from fakes import ScriptedChatModel, scripted, tool_call
from security.policy import parse_policy
from security.principal import Principal

TODAY = date(2026, 11, 16)
POLICY = parse_policy({
    "limits": {"max_rows": 500, "max_joins": 3, "max_in_values": 50},
    "time_grains": ["month", "year"],
    "metrics": {"order_count": {"description": "Orders.", "sql": "COUNT(DISTINCT orders.order_id)",
                                "tables": ["orders"]}},
    "roles": {"admin": {"tables": {"orders": ["*"]}}},
})
META = SchemaMetadata(tables={
    "orders": {"order_id": Column("order_id", "number"), "order_date": Column("order_date", "date")},
})
ADMIN = Principal(user_id=1, role="admin")
BY_MONTH = {"dimensions": [{"table": "orders", "column": "order_date", "time_grain": "month"}],
            "measures": [{"metric": "order_count"}]}


class FakeDatabase:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def fetch(self, sql: str, params: dict | None, principal: Principal,
                    max_rows: int = 500) -> tuple[list[str], list[dict[str, Any]]]:
        self.calls.append(sql)
        return ["order_date_month", "order_count"], [{"order_date_month": "2026-10-01", "order_count": 7}]


def make_agent(script: list[AIMessage], **overrides: Any) -> tuple[QueryAgent, ScriptedChatModel, FakeDatabase]:
    chat, db = scripted(script), FakeDatabase()
    agent = QueryAgent(chat=chat, prompt=PromptRegistry(), db=db, meta=META, policy=POLICY,  # type: ignore[arg-type]
                       settings=Settings(_env_file=None, **overrides), clock=lambda: TODAY)
    return agent, chat, db


async def test_tool_loop_then_structured_plan_runs_the_query():
    agent, chat, db = make_agent([
        tool_call("resolve_time", {"text": "last month"}),
        AIMessage("Orders by month for October 2026."),   # phase 1 ends in plain text
        tool_call("PlanOrRefusal", BY_MONTH, "p1"),      # phase 2: forced structured plan
    ])
    out = await agent.run(QueryAgentIn(question="orders last month by month", principal=ADMIN))

    assert out.status == "ok"
    assert out.rows == [{"order_date_month": "2026-10-01", "order_count": 7}]
    assert len(db.calls) == 1
    plan_view = chat.seen[-1]
    assert any(isinstance(m, ToolMessage) and "2026-10-01" in m.content for m in plan_view)  # sees tool result
    assert "structured response" in plan_view[-1].content  # the finalize prompt asks for the plan


async def test_tool_choice_none_skips_the_tool_loop():
    agent, chat, _ = make_agent([tool_call("PlanOrRefusal", BY_MONTH, "p1")], query_tool_choice="none")
    out = await agent.run(QueryAgentIn(question="orders by month", principal=ADMIN))
    assert out.status == "ok"
    assert len(chat.seen) == 1  # only the structured plan call


async def test_invalid_plan_is_retried_with_the_previous_plan_and_errors():
    bad = {**BY_MONTH, "measures": [{"func": "count", "table": "orders"}]}  # missing column: not repairable
    agent, chat, _ = make_agent([tool_call("PlanOrRefusal", bad, "p1"),
                                 tool_call("PlanOrRefusal", BY_MONTH, "p2")], query_tool_choice="none")
    out = await agent.run(QueryAgentIn(question="orders by month", principal=ADMIN))
    assert out.status == "ok"
    retry = chat.seen[-1][-2]  # the retry feedback, right before the finalize prompt
    assert isinstance(retry, HumanMessage)
    assert "Your previous plan" in retry.content
    assert "missing column" in retry.content


async def test_unanswerable_is_refused_without_querying():
    agent, _, db = make_agent([AIMessage("No such data."),
                               tool_call("PlanOrRefusal", {"unanswerable": "No cost data."}, "p1")])
    out = await agent.run(QueryAgentIn(question="margin?", principal=ADMIN))
    assert out.status == "refused"
    assert out.message == "No cost data."
    assert db.calls == []


async def test_malformed_plans_end_in_an_error_after_the_attempts():
    agent, _, db = make_agent([AIMessage("not a plan")] * 2, query_tool_choice="none", query_max_plan_attempts=2)
    out = await agent.run(QueryAgentIn(question="orders", principal=ADMIN))
    assert out.status == "error"
    assert "no valid plan returned" in out.message
    assert db.calls == []
