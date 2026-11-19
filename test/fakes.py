"""Test doubles shared by agent tests: a scripted chat model (no network)."""

from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage


class ScriptedChatModel(GenericFakeChatModel):
    """Replays scripted AIMessages in order and records the messages it was shown."""
    seen: list[list[BaseMessage]] = []

    def bind_tools(self, tools, **kwargs):  # tools are irrelevant to a scripted model
        return self

    def with_structured_output(self, schema, *, method: str | None = None, strict: bool | None = None, **kwargs):
        # Real providers accept `method` / `strict`; the base implementation (tool calling) is what the script follows.
        return super().with_structured_output(schema, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def scripted(script: list[AIMessage]) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(script), seen=[])


def tool_call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])
