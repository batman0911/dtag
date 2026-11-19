"""Logging setup and debug tracing.

Every line has the same fields, separated by " | ":

    time | level | agent | file:line | event | detail | detail ...

`agent` is the agent whose work emitted the line: the coordinator marks it with `agent_scope`, and the context
variable follows the async context into the subagent's own code, LLM and tool calls (parallel branches included),
so the subagent knows nothing about it. `TraceHandler` adds one DEBUG line per LLM / tool call; it is attached to a
turn only when DEBUG logging is on.
"""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

log = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s | %(levelname)-5s | %(agent)s | %(filename)s:%(lineno)d | %(message)s"
# Their DEBUG output (HTTP wire, connection pools) drowns ours; their INFO lines (one per request) stay.
CHATTY_LIBRARIES = ("httpx", "httpx2", "httpcore", "httpcore2", "openai", "urllib3", "asyncio", "psycopg", "langsmith",
                    "multipart", "python_multipart", "watchfiles")

_agent: ContextVar[str] = ContextVar("dtag_agent", default="-")


class AgentFilter(logging.Filter):
    """Adds the running agent (see `agent_scope`) to each record as `agent`, for LOG_FORMAT."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.agent = _agent.get()
        return True


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT)
    for handler in logging.getLogger().handlers:
        handler.addFilter(AgentFilter())
    if logging.getLogger().isEnabledFor(logging.DEBUG):
        for name in CHATTY_LIBRARIES:
            logging.getLogger(name).setLevel(logging.INFO)


@contextmanager
def agent_scope(name: str) -> Iterator[None]:
    """Name the agent whose work (logs, LLM and tool calls) runs inside this block, also in tasks started from it."""
    token = _agent.set(name)
    try:
        yield
    finally:
        _agent.reset(token)


def clip(value: Any, max_chars: int) -> str:
    """`value` as one log-friendly string (JSON for structures), cut to `max_chars`."""
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= max_chars else f"{text[:max_chars]}... <+{len(text) - max_chars} chars>"


class Clipped:
    """`clip(value)` computed only if the log line is emitted: DEBUG arguments cost nothing at INFO."""

    def __init__(self, value: Any, max_chars: int):
        self.value, self.max_chars = value, max_chars

    def __str__(self) -> str:
        return clip(self.value, self.max_chars)


def _text(message: BaseMessage) -> str:
    return message.content if isinstance(message.content, str) else json.dumps(message.content, default=str)


def _reasoning(message: AIMessage) -> str | None:
    """Model reasoning when the provider integration keeps it (an OpenAI-compatible client usually drops it)."""
    kwargs = message.additional_kwargs
    if reasoning := kwargs.get("reasoning_content") or kwargs.get("reasoning"):
        return reasoning if isinstance(reasoning, str) else json.dumps(reasoning, default=str)
    blocks = message.content if isinstance(message.content, list) else []
    texts = [str(b.get("reasoning") or b.get("thinking") or "") for b in blocks
             if isinstance(b, dict) and b.get("type") in ("reasoning", "thinking")]
    return "\n".join(t for t in texts if t) or None


class TraceHandler(AsyncCallbackHandler):
    """Logs every chat-model and tool call at DEBUG: what went in (last message), what came out, and how long."""

    def __init__(self, max_chars: int):
        self.max_chars = max_chars
        self._started: dict[UUID, float] = {}

    def _elapsed_ms(self, run_id: UUID) -> int:
        return int((monotonic() - self._started.pop(run_id, monotonic())) * 1000)

    async def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[BaseMessage]], *,
                                  run_id: UUID, metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self._started[run_id] = monotonic()
        prompt = messages[0] if messages else []
        model = (metadata or {}).get("ls_model_name", "?")
        last = prompt[-1] if prompt else None
        log.debug("llm call | model=%s | messages=%d | last %s | %s", model, len(prompt),
                  type(last).__name__ if last else "-", clip(_text(last), self.max_chars) if last else "")

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        elapsed = self._elapsed_ms(run_id)
        generation = response.generations[0][0] if response.generations and response.generations[0] else None
        if not isinstance(generation, ChatGeneration) or not isinstance(generation.message, AIMessage):
            log.debug("llm done | %dms", elapsed)
            return
        message = generation.message
        calls = [{"name": c["name"], "args": c["args"]} for c in message.tool_calls]
        usage = message.usage_metadata or {}
        log.debug("llm done | %dms | tokens in=%s out=%s | text %s%s", elapsed,
                  usage.get("input_tokens", "?"), usage.get("output_tokens", "?"),
                  clip(_text(message), self.max_chars), f" | tool calls {clip(calls, self.max_chars)}" if calls else "")
        if reasoning := _reasoning(message):
            log.debug("llm reasoning | %s", clip(reasoning, self.max_chars))

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        log.debug("llm failed | %dms | %r", self._elapsed_ms(run_id), error)

    async def on_tool_start(self, serialized: dict[str, Any], input_str: str, *, run_id: UUID,
                            **kwargs: Any) -> None:
        self._started[run_id] = monotonic()
        log.debug("tool call | %s | input %s", serialized.get("name", "?"), clip(input_str, self.max_chars))

    async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        content = getattr(output, "content", output)
        log.debug("tool done | %dms | output %s", self._elapsed_ms(run_id), clip(content, self.max_chars))

    async def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        log.debug("tool failed | %dms | %r", self._elapsed_ms(run_id), error)
