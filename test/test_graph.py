"""Coordinator graph with fake subagents in a fresh registry and scripted LLMs (no network, no DB)."""

from decimal import Decimal
from typing import Any, Literal

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from agent.graph import Coordinator, compact_output
from base.contracts import ContextInput, ConversationContext, Dataset
from agent.planner import PlanError, Planner
from base.agent_prop import AgentSpec, ModelRef, SubAgent
from base.agent_registry import AgentRegistry
from base.state import Step
from base.prompt import PromptRegistry
from config import Settings
from fakes import scripted, tool_call
from security.principal import Principal

USER = Principal(user_id=7, role="rep", name="Lan")
ROWS = [{"month": "2026-01", "revenue": Decimal("10.5")}, {"month": "2026-02", "revenue": Decimal("12")},
        {"month": "2026-03", "revenue": Decimal("15")}]
Status = Literal["ok", "refused", "error"]


# --- fake subagents: same contract shapes as the real ones, recorded inputs ---------------------------

class FetchIn(BaseModel):
    question: str
    principal: Principal


class FetchOut(BaseModel):
    status: Status
    message: str | None = None
    columns: list[str] = []
    rows: list[dict[str, Any]] = []
    truncated: bool = False


class TableIn(BaseModel):
    question: str
    columns: list[str]
    rows: list[dict[str, Any]]


class SummaryOut(BaseModel):
    status: Status
    message: str | None = None
    summary: str = ""
    figure: dict[str, Any] | None = None


class ChatIn(BaseModel):
    question: str


class ReplyOut(BaseModel):
    status: Status
    message: str | None = None
    reply: str = ""


TABLE_INPUT = (ContextInput(name="dataset", kind="dataset", description="The table to work on."),)


def spec(name: str, input_model: type[BaseModel], output_model: type[BaseModel],
         context_inputs: tuple[ContextInput, ...] = ()) -> AgentSpec:
    return AgentSpec(name=name, description=f"Fake {name} agent used in coordinator tests only.",
                     input_model=input_model, output_model=output_model, model=ModelRef("fake"),
                     context_inputs=context_inputs)


class FakeAgent(SubAgent):
    def __init__(self, spec_: AgentSpec, reply: BaseModel | Exception):
        self.spec, self.reply, self.calls = spec_, reply, []

    async def run(self, task: BaseModel) -> BaseModel:
        self.calls.append(task)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def agents(query_reply: BaseModel | Exception | None = None, chart_reply: BaseModel | Exception | None = None,
           smalltalk_reply: BaseModel | None = None):
    return {
        "query": FakeAgent(spec("query", FetchIn, FetchOut),
                           query_reply or FetchOut(status="ok", columns=["month", "revenue"], rows=ROWS)),
        "analyse": FakeAgent(spec("analyse", TableIn, SummaryOut, TABLE_INPUT), SummaryOut(status="ok", summary="Up 43%.")),
        "chart": FakeAgent(spec("chart", TableIn, SummaryOut, TABLE_INPUT),
                           chart_reply or SummaryOut(status="ok", figure={"data": [{"y": list(range(500))}]})),
        "smalltalk": FakeAgent(spec("smalltalk", ChatIn, ReplyOut),
                               smalltalk_reply or ReplyOut(status="ok", reply="Chào bạn!")),
    }


def plan(*stages: list[str], direct_answer: str | None = None,
         refs: dict[str, dict[str, str]] | None = None) -> AIMessage:
    """A scripted plan; `refs` maps agent name -> that step's refs."""
    return tool_call("Plan", {"reasoning": "test", "direct_answer": direct_answer,
                              "steps": [{"agent": a, "stage": i, "request": f"{a} request", "refs": (refs or {}).get(a, {})}
                                        for i, st in enumerate(stages, 1) for a in st]})


def build(fakes: dict[str, FakeAgent], plans: list[AIMessage], answers: list[str] | None = None, **overrides):
    settings = Settings(_env_file=None, coordinator_preview_rows=1, coordinator_field_max_chars=500, **overrides)
    registry = AgentRegistry()
    for a in fakes.values():
        registry.register(a)
    registry.freeze()
    planner_chat = scripted(plans)
    answer_chat = scripted([AIMessage(a) for a in (answers or ["Final answer."])])
    prompts = PromptRegistry()
    graph = Coordinator(registry, Planner(planner_chat, prompts, registry, settings), answer_chat, prompts,
                        settings).compile()
    return graph, planner_chat, answer_chat


async def ask(graph, question: str, thread: str = "t1") -> dict:
    return await graph.ainvoke({"messages": [HumanMessage(question)], "question": question, "principal": USER},
                               {"configurable": {"thread_id": thread}})


# --- tests -----------------------------------------------------------------------------------------

async def test_full_flow_passes_data_between_stages_but_not_to_llms():
    fakes = agents()
    graph, _, answer_chat = build(fakes, [plan(["query"], ["analyse", "chart"])])

    state = await ask(graph, "Doanh thu 3 tháng đầu năm, phân tích và vẽ biểu đồ")

    assert state["answer"] == "Final answer."
    assert [(r.stage, r.agent, r.status) for r in state["results"]] == [
        (0, "query", "ok"), (1, "analyse", "ok"), (1, "chart", "ok")]
    # Each subagent got exactly its declared fields: the request written by the planner + the dataset.
    assert fakes["query"].calls == [FetchIn(question="query request", principal=USER)]
    analysed = fakes["analyse"].calls[0]
    assert analysed.question == "analyse request" and analysed.rows == ROWS
    # The answer LLM sees a preview of the table and no figure.
    prompt_text = answer_chat.seen[0][0].content
    assert '"row_count": 3' in prompt_text and "2026-02" not in prompt_text
    assert "<omitted:" in prompt_text


async def test_direct_answer_runs_no_agent():
    fakes = agents()
    graph, _, answer_chat = build(fakes, [plan(direct_answer="Xin chào!")])
    state = await ask(graph, "chào bạn")
    assert state["answer"] == "Xin chào!" and state["results"] == []
    assert not any(a.calls for a in fakes.values()) and answer_chat.seen == []


async def test_direct_reply_agent_answers_without_the_answer_llm():
    fakes = agents()
    graph, _, answer_chat = build(fakes, [plan(["smalltalk"])])
    state = await ask(graph, "chào bạn, bạn làm được gì?")
    assert state["answer"] == "Chào bạn!" and state["messages"][-1].content == "Chào bạn!"
    assert fakes["smalltalk"].calls == [ChatIn(question="smalltalk request")]
    assert answer_chat.seen == []


async def test_failed_direct_reply_falls_back_to_the_answer_llm():
    fakes = agents(smalltalk_reply=ReplyOut(status="error", message="empty reply"))
    graph, _, answer_chat = build(fakes, [plan(["smalltalk"])], answers=["Xin lỗi, có lỗi."])
    state = await ask(graph, "hi")
    assert state["answer"] == "Xin lỗi, có lỗi." and "empty reply" in answer_chat.seen[0][0].content


async def test_direct_reply_agent_must_be_alone():
    graph, planner_chat, _ = build(agents(), [plan(["smalltalk", "query"]), plan(["query"])])
    state = await ask(graph, "chào, doanh thu tháng 1?")
    assert [r.agent for r in state["results"]] == ["query"]
    assert "must be the only agent" in planner_chat.seen[1][-1].content


async def test_planner_fixes_dependency_errors():
    graph, planner_chat, _ = build(agents(), [plan(["analyse"]), plan(["query"], ["analyse"])])
    state = await ask(graph, "analyse revenue")
    assert [r.agent for r in state["results"]] == ["query", "analyse"]
    assert "needs data" in planner_chat.seen[1][-1].content


async def test_planner_gives_up():
    graph, _, _ = build(agents(), [plan(["chart"])] * 2, coordinator_max_plan_attempts=2)
    with pytest.raises(PlanError):
        await ask(graph, "chart it")


async def test_refusal_stops_later_stages():
    fakes = agents(query_reply=FetchOut(status="refused", message="no access to salaries"))
    graph, _, answer_chat = build(fakes, [plan(["query"], ["analyse"])])
    state = await ask(graph, "salaries?")
    assert [(r.agent, r.status) for r in state["results"]] == [("query", "refused")]
    assert fakes["analyse"].calls == []
    assert "no access to salaries" in answer_chat.seen[0][0].content


async def test_agent_exception_is_contained():
    graph, _, _ = build(agents(chart_reply=RuntimeError("boom")), [plan(["query"], ["analyse", "chart"])])
    state = await ask(graph, "q")
    chart = next(r for r in state["results"] if r.agent == "chart")
    assert chart.status == "error" and "RuntimeError" in chart.message and "boom" not in chart.message
    assert next(r for r in state["results"] if r.agent == "analyse").status == "ok"


async def test_second_turn_resets_results_and_sees_history():
    graph, planner_chat, _ = build(agents(), [plan(["query"]), plan(direct_answer="Đó là tháng 3.")],
                                   answers=["Doanh thu cao nhất: tháng 3."])
    await ask(graph, "doanh thu theo tháng")
    state = await ask(graph, "tháng nào cao nhất?")
    assert state["results"] == [] and state["answer"] == "Đó là tháng 3."
    history = [m.content for m in planner_chat.seen[1][1:]]
    assert history == ["doanh thu theo tháng", "Doanh thu cao nhất: tháng 3.", "tháng nào cao nhất?"]


async def test_follow_up_reuses_the_dataset_from_the_previous_turn():
    fakes = agents()
    graph, planner_chat, _ = build(fakes, [plan(["query"]), plan(["chart"])], answers=["Tổng hợp.", "Đây là biểu đồ."])
    await ask(graph, "show me summary of order in 2025 and 2026")
    state = await ask(graph, "generate a chart to visualize")

    assert [r.agent for r in state["results"]] == ["chart"] and len(fakes["query"].calls) == 1
    assert fakes["chart"].calls[0].rows == ROWS
    # The planner is told which table is available (its source and shape, not its rows).
    second_prompt = planner_chat.seen[1][0].content
    assert "fetched for: query request" in second_prompt and "month, revenue" in second_prompt
    assert "2026-02" not in second_prompt
    assert "dataset `ds1` (latest)" in second_prompt
    assert "Conversation context" not in planner_chat.seen[0][0].content
    assert list(state["context"].datasets) == ["ds1"]


ROWS_2024 = [{"month": "2024-01", "revenue": Decimal("7")}]


async def test_follow_up_can_point_at_an_earlier_dataset():
    fakes = agents()
    graph, planner_chat, _ = build(fakes, [plan(["query"]), plan(["query"]), plan(["chart"], refs={"chart": {"dataset": "ds1"}})],
                                   answers=["a1", "a2", "a3"])
    await ask(graph, "revenue 2026")
    fakes["query"].reply = FetchOut(status="ok", columns=["month", "revenue"], rows=ROWS_2024)
    await ask(graph, "revenue 2024")
    state = await ask(graph, "chart the 2026 one")

    assert fakes["chart"].calls[0].rows == ROWS  # ds1, not the latest (ds2)
    assert list(state["context"].datasets) == ["ds1", "ds2"]
    third_prompt = planner_chat.seen[2][0].content
    assert "dataset `ds1`:" in third_prompt and "dataset `ds2` (latest):" in third_prompt


async def test_unknown_dataset_id_is_sent_back_to_the_planner():
    graph, planner_chat, _ = build(agents(), [plan(["query"]), plan(["chart"], refs={"chart": {"dataset": "ds9"}}),
                                              plan(["chart"])], answers=["a1", "a2"])
    await ask(graph, "revenue")
    state = await ask(graph, "chart it")
    assert [r.agent for r in state["results"]] == ["chart"]
    assert "refs unknown dataset 'ds9'; available: ds1" in planner_chat.seen[2][-1].content


async def two_turns(fakes: dict[str, FakeAgent], plans: list[AIMessage]):
    """Turn 1 fetches 2024 (ds1); turn 2 fetches 2026 (ds2) and analyses + charts it, as `plans[1:]` say."""
    fakes["query"].reply = FetchOut(status="ok", columns=["month", "revenue"], rows=ROWS_2024)
    graph, planner_chat, _ = build(fakes, [plan(["query"]), *plans], answers=["a1", "a2"])
    await ask(graph, "revenue 2024")
    fakes["query"].reply = FetchOut(status="ok", columns=["month", "revenue"], rows=ROWS)
    return await ask(graph, "revenue 2026, analyse and chart it"), planner_chat


async def test_steps_after_a_fetch_take_its_table_without_a_retry():
    fakes = agents()
    # analyse leaves refs empty; chart points at last turn's table and at a guessed id of the coming one.
    for chart_ref in ("ds1", "ds2"):
        state, planner_chat = await two_turns(fakes, [
            plan(["query"], ["analyse", "chart"], refs={"chart": {"dataset": chart_ref}})])

        assert len(planner_chat.seen) == 2  # one planner call per turn: nothing sent back to fix
        assert fakes["analyse"].calls[-1].rows == ROWS and fakes["chart"].calls[-1].rows == ROWS
        # The coordinator bound both to the new table; the plan in the state shows it.
        assert [(s.agent, s.refs, s.awaiting) for s in state["stages"][1]] == [
            ("analyse", {"dataset": "ds2"}, []), ("chart", {"dataset": "ds2"}, [])]


async def test_a_step_cannot_take_the_data_of_two_earlier_producers():
    fakes = {**agents(), "excel": FakeAgent(spec("excel", FetchIn, FetchOut),
                                            FetchOut(status="ok", columns=["a"], rows=[{"a": 1}]))}
    graph, planner_chat, _ = build(fakes, [plan(["query", "excel"], ["chart"]), plan(["query"], ["chart"])])
    await ask(graph, "revenue and the sheet, chart it")
    assert "2 earlier steps produce one" in planner_chat.seen[1][-1].content
    assert fakes["chart"].calls[-1].rows == ROWS


def test_an_unbound_awaiting_input_gets_no_table():
    fakes = agents()
    registry = AgentRegistry()
    for a in fakes.values():
        registry.register(a)
    coordinator = Coordinator(registry, None, None, PromptRegistry(), Settings(_env_file=None))  # type: ignore[arg-type]
    state = {"principal": USER, "context": ConversationContext().with_dataset(Dataset(columns=["a"], rows=[]), 3)}
    step = Step(agent="chart", request="chart it", awaiting=["dataset"])
    task_context, inputs = coordinator._task_context(state, step)
    assert task_context.dataset is None and inputs == {}


async def test_refs_must_name_a_declared_context_input():
    graph, planner_chat, _ = build(agents(), [plan(["query"], refs={"query": {"dataset": "ds1"}}), plan(["query"])])
    await ask(graph, "revenue")
    assert "'query' has no context input 'dataset'" in planner_chat.seen[1][-1].content


def test_agent_spec_rejects_two_dataset_inputs():
    with pytest.raises(ValueError, match="at most one dataset input"):
        spec("x", TableIn, SummaryOut, (*TABLE_INPUT, ContextInput("other", "dataset", "Another table.")))


def test_conversation_keeps_the_most_recent_datasets_with_stable_ids():
    table = Dataset(columns=["a"], rows=[{"a": 1}])
    ctx = ConversationContext()
    for _ in range(3):
        ctx = ctx.with_dataset(table, max_kept=2)
    assert list(ctx.datasets) == ["ds2", "ds3"] and ctx.latest_dataset_id == "ds3"
    assert ctx.dataset() is ctx.datasets["ds3"] and ctx.dataset("ds1") is None


def test_compact_output():
    out = compact_output({"rows": [{"a": 1}] * 5, "figure": {"x": "y" * 100}, "summary": "s"},
                         preview_rows=2, field_max_chars=50)
    assert out["row_count"] == 5 and len(out["rows"]) == 2
    assert out["figure"].startswith("<omitted") and out["summary"] == "s"
