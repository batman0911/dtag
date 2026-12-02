"""HTTP API over a coordinator built from fakes (no DB, no network)."""

import pytest
from fastapi.testclient import TestClient

from agent.chart import ChartAgentOut
from api.app import create_app
from api.runtime import Runtime
from base.agent_registry import AgentRegistry
from base.theme import load_chart_theme
from config import Settings
from security.principal import Principal
from test_graph import TABLE_INPUT, FakeAgent, TableIn, agents, build, plan, spec
from util.chart import ChartSpec

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client():
    chart = ChartAgentOut(status="ok", charts=[ChartSpec(chart_type="line", title="Revenue", x="month", y=["revenue"])])
    fakes = {**agents(), "chart": FakeAgent(spec("chart", TableIn, ChartAgentOut, TABLE_INPUT), chart)}
    graph, _, _ = build(fakes, [plan(["query"], ["analyse", "chart"]), plan(direct_answer="Again?")])
    settings = Settings(_env_file=None, api_tokens={TOKEN: Principal(user_id=7, role="rep")})
    registry = AgentRegistry()
    for a in fakes.values():
        registry.register(a)
    runtime = Runtime(settings=settings, registry=registry.freeze(), graph=graph,
                      chart_theme=load_chart_theme(settings.chart_theme_path))

    async def build_runtime() -> Runtime:
        return runtime

    with TestClient(create_app(build_runtime)) as c:
        c.graph = graph
        yield c


def test_health_is_public(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_chat_requires_a_valid_token(client, headers):
    assert client.post("/chat", json={"question": "hi"}, headers=headers).status_code == 401


def test_agents(client):
    assert [a["name"] for a in client.get("/agents", headers=AUTH).json()] == ["query", "analyse", "chart", "smalltalk"]


def test_chat_returns_answer_runs_and_json_numbers(client):
    body = client.post("/chat", json={"question": "doanh thu"}, headers=AUTH).json()
    assert body["answer"] == "Final answer."
    assert [[s["agent"] for s in st] for st in body["stages"]] == [["query"], ["analyse", "chart"]]
    query = body["runs"][0]
    assert query["status"] == "ok" and query["output"]["rows"][0]["revenue"] == 10.5  # Decimal -> number
    chart = body["runs"][2]
    # The state keeps only the spec; the API draws the figure from it and the dataset the chart was given.
    assert chart["inputs"] == {"dataset": "ds1"} and "figures" not in chart["output"]
    assert chart["figures"][0]["data"][0]["type"] == "scatter" and chart["figures"][0]["layout"]["title"]["text"] == "Revenue"
    stored = client.graph.get_state({"configurable": {"thread_id": f"7:{body['thread_id']}"}}).values["results"]
    assert "figures" not in stored[2].output

    follow_up = client.post("/chat", json={"question": "again", "thread_id": body["thread_id"]}, headers=AUTH).json()
    assert follow_up["thread_id"] == body["thread_id"] and follow_up["answer"] == "Again?"


def test_threads_are_namespaced_by_user(client):
    body = client.post("/chat", json={"question": "doanh thu"}, headers=AUTH).json()
    stored = client.graph.get_state({"configurable": {"thread_id": f"7:{body['thread_id']}"}})
    assert stored.values["principal"].user_id == 7


def test_invalid_thread_id_is_rejected(client):
    assert client.post("/chat", json={"question": "q", "thread_id": "../x"}, headers=AUTH).status_code == 422
