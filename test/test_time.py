"""resolve_time tool: structured specs from the LLM, dates computed in code from the injected clock."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from tool.time import TimeSpec, build_time_tool, resolve_spec

TODAY = date(2026, 11, 17)


def call(tool_args: dict) -> dict:
    return build_time_tool(lambda: TODAY).invoke(tool_args).model_dump()


def test_open_ended_range_without_phrase_runs_up_to_today():
    # The exact call a small model made for "total order by month from 2025 to the present".
    result = call({"specs": [{"kind": "range", "start": "2025-01-01"}]})
    assert [(r["start"], r["end"], r["phrase"]) for r in result["ranges"]] == [(date(2025, 1, 1), TODAY, "")]


def test_closed_range_and_other_kinds_are_unchanged():
    result = call({"specs": [
        {"phrase": "Q1 2025 to May 2025", "kind": "range", "start": "2025-01-01", "end": "2025-05-31"},
        {"phrase": "last quarter", "kind": "calendar", "unit": "quarter", "offset": -1},
    ]})
    assert [(r["start"], r["end"]) for r in result["ranges"]] == [
        (date(2025, 1, 1), date(2025, 5, 31)), (date(2026, 7, 1), date(2026, 9, 30))]


@pytest.mark.parametrize("spec, error", [
    ({"kind": "range"}, "kind 'range' needs start"),
    ({"kind": "range", "start": "2025-06-01", "end": "2025-01-01"}, "start must not be after end"),
])
def test_invalid_specs_are_rejected(spec, error):
    with pytest.raises(ValidationError, match=error):
        TimeSpec.model_validate(spec)


def test_open_range_starting_in_the_future_is_rejected():
    with pytest.raises(ValueError, match="after its end 2026-11-17"):
        resolve_spec(TimeSpec(kind="range", start=date(2027, 1, 1)), TODAY)


async def test_tool_errors_go_back_to_the_model_as_a_tool_message():
    # Inside a graph, as create_agent runs its tools.
    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([build_time_tool(lambda: TODAY)]))
    graph.add_edge(START, "tools")
    call_ = {"name": "resolve_time", "args": {"specs": [{"kind": "range", "start": "2027-01-01"}]},
             "id": "c1", "type": "tool_call"}
    out = await graph.compile().ainvoke({"messages": [AIMessage("", tool_calls=[call_])]})
    out = {"messages": out["messages"][1:]}
    message = out["messages"][0]
    assert message.status == "error" and "after its end" in message.content
