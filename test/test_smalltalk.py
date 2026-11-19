"""Smalltalk agent: run() with a hand-built input, a scripted model and an in-memory policy/schema."""

from langchain_core.messages import AIMessage

from agent.smalltalk import SmalltalkAgent, SmalltalkAgentIn
from base.metadata import Column, SchemaMetadata
from base.prompt import PromptRegistry
from config import Settings
from fakes import scripted
from security.policy import parse_policy
from security.principal import Principal

POLICY = parse_policy({
    "limits": {"max_rows": 500, "max_joins": 3, "max_in_values": 50},
    "time_grains": ["month", "year"],
    "metrics": {
        "revenue": {"description": "Net sales.", "sql": "SUM(orders.amount)", "tables": ["orders"]},
        "headcount": {"description": "Staff count.", "sql": "COUNT(*)", "tables": ["users"]},
    },
    "roles": {
        "admin": {"tables": {"orders": ["*"], "users": ["*"]}},
        "rep": {"tables": {"orders": ["*"]}, "deny_columns": ["orders.margin"]},
    },
})
META = SchemaMetadata(
    tables={"orders": {"amount": Column("amount", "number"), "margin": Column("margin", "number")},
            "users": {"salary": Column("salary", "number")}},
    table_comments={"orders": "Sales orders"},
)
REP = Principal(user_id=7, role="rep", name="Lan")


def make_agent(replies: list[str]):
    chat = scripted([AIMessage(r) for r in replies])
    agent = SmalltalkAgent(chat, PromptRegistry(), POLICY, META, ["Fetches sales data from the database."],
                           Settings(_env_file=None))
    return agent, chat


async def test_reply_is_scoped_to_the_callers_role():
    agent, chat = make_agent(["Chào Lan! Mình có thể giúp bạn tra cứu doanh thu."])
    out = await agent.run(SmalltalkAgentIn(question="bạn làm được gì?", principal=REP))

    assert out.status == "ok" and out.reply.startswith("Chào Lan")
    system, human = chat.seen[0][0].content, chat.seen[0][1].content
    assert human == "bạn làm được gì?"
    assert "Fetches sales data" in system and "orders (Sales orders): amount" in system
    # Tables, columns and metrics the role cannot access are never shown to the model.
    assert "users" not in system and "salary" not in system and "margin" not in system
    assert "revenue" in system and "headcount" not in system


async def test_empty_model_reply_is_an_error():
    agent, _ = make_agent(["   "])
    out = await agent.run(SmalltalkAgentIn(question="hi", principal=REP))
    assert out.status == "error" and out.reply == ""
