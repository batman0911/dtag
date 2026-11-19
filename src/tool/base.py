"""Shared base for tool results.

Tools are plain LangChain tools (`@tool` / `StructuredTool`): deterministic code with a Pydantic args schema.
They return typed Pydantic results, so code that calls `tool.invoke(...)` directly gets the object back.
When a model calls the tool, LangChain turns the return value into the ToolMessage text with `str(result)`,
so `ToolResult.__str__` makes that text the JSON of the result.
"""

from pydantic import BaseModel


class ToolResult(BaseModel):
    def __str__(self) -> str:
        return self.model_dump_json()
