"""Tests for Tool, using a mock "add" tool. Run with `-s` to see each function's output."""

import json
from dataclasses import FrozenInstanceError

import pytest
from pydantic import BaseModel, ValidationError

from src.tool.base import Tool


class AddArgs(BaseModel):
    a: int
    b: int


class AddResult(BaseModel):
    total: int


def add(args: AddArgs) -> AddResult:
    return AddResult(total=args.a + args.b)


async def add_async(args: AddArgs) -> AddResult:
    return AddResult(total=args.a + args.b)


@pytest.fixture
def add_tool() -> Tool[AddArgs, AddResult]:
    return Tool(name="add", description="Add two integers", args_model=AddArgs, fn=add)


@pytest.fixture
def add_async_tool() -> Tool[AddArgs, AddResult]:
    return Tool(name="add_async", description="Add two integers (async)", args_model=AddArgs, fn=add_async)


def test_parse_dict(add_tool):
    parsed = add_tool._parse({"a": 1, "b": 2})
    print("\n_parse(dict)   ->", repr(parsed))
    assert parsed == AddArgs(a=1, b=2)


def test_parse_model_passthrough(add_tool):
    args = AddArgs(a=1, b=2)
    parsed = add_tool._parse(args)
    print("\n_parse(model)  ->", repr(parsed), "| same object:", parsed is args)
    assert parsed is args


def test_parse_coerces_strings(add_tool):
    parsed = add_tool._parse({"a": "3", "b": "4"})
    print("\n_parse(str)    ->", repr(parsed))
    assert parsed == AddArgs(a=3, b=4)


def test_parse_invalid_raises(add_tool):
    with pytest.raises(ValidationError) as exc:
        add_tool._parse({"a": "x"})
    print("\n_parse(bad)    ->", exc.value.error_count(), "errors:")
    for e in exc.value.errors():
        print("   ", e["loc"], e["msg"])


def test_invoke_dict(add_tool):
    out = add_tool.invoke({"a": 2, "b": 3})
    print("\ninvoke(dict)   ->", repr(out))
    assert out == AddResult(total=5)


def test_invoke_model(add_tool):
    out = add_tool.invoke(AddArgs(a=10, b=-4))
    print("\ninvoke(model)  ->", repr(out))
    assert out.total == 6


def test_invoke_invalid_args(add_tool):
    with pytest.raises(ValidationError):
        add_tool.invoke({"a": 1})  # missing b


def test_invoke_rejects_async_tool(add_async_tool):
    with pytest.raises(TypeError, match="use ainvoke") as exc:
        add_async_tool.invoke({"a": 1, "b": 2})
    print("\ninvoke(async)  ->", exc.type.__name__, ":", exc.value)


async def test_ainvoke_sync_tool(add_tool):
    out = await add_tool.ainvoke({"a": 4, "b": 5})
    print("\nainvoke(sync)  ->", repr(out))
    assert out == AddResult(total=9)


async def test_ainvoke_async_tool(add_async_tool):
    out = await add_async_tool.ainvoke({"a": 6, "b": 7})
    print("\nainvoke(async) ->", repr(out))
    assert out == AddResult(total=13)


async def test_ainvoke_invalid_args(add_async_tool):
    with pytest.raises(ValidationError):
        await add_async_tool.ainvoke({"a": "nope", "b": 1})


def test_spec(add_tool):
    spec = add_tool.spec()
    print("\nspec()         ->", json.dumps(spec, indent=2))
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "add"
    assert spec["function"]["description"] == "Add two integers"
    params = spec["function"]["parameters"]
    assert set(params["properties"]) == {"a", "b"}
    assert params["required"] == ["a", "b"]


def test_tool_is_frozen(add_tool):
    with pytest.raises(FrozenInstanceError):
        add_tool.name = "other"  # type: ignore[misc]
