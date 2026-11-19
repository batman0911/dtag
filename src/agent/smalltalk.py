"""Smalltalk subagent: replies to greetings, thanks and questions about what the assistant can do.

It answers the user directly (its output carries a `reply`, see `base.contracts.reply_from`), so the
coordinator returns that text as-is instead of running its answer-writing LLM. What it may say about the
system comes only from injected facts: the capabilities of the other agents (their routing descriptions,
handed over by the composition root) and the tables / metrics the caller's role may access per the policy.
"""

import logging
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from base.agent_prop import AgentSpec, ModelRef, SubAgent
from base.metadata import SchemaMetadata
from base.prompt import PromptRegistry
from config import Settings
from security.policy import Policy
from security.principal import Principal

log = logging.getLogger(__name__)

DESCRIPTION = (
    "Replies directly to the user for small talk and questions about the assistant itself: greetings, "
    "thanks, goodbyes, 'who are you', 'what can you do', 'what data/tables/metrics can I ask about', "
    "'how should I ask'. Its reply is sent to the user as the final answer. "
    "Do NOT use it when the message asks for any actual data, numbers, analysis or chart (even if it "
    "also contains a greeting), nor for follow-ups about results already shown in the conversation."
)


class SmalltalkAgentIn(BaseModel):
    question: str = Field(description="The user's message to reply to.")
    principal: Principal = Field(description="The caller; decides which data they can be told about.")


class SmalltalkAgentOut(BaseModel):
    status: Literal["ok", "refused", "error"]
    message: str | None = None
    reply: str = Field("", description="Final, user-facing reply.")


class SmalltalkAgent(SubAgent[SmalltalkAgentIn, SmalltalkAgentOut]):
    def __init__(self, chat: BaseChatModel, prompt: PromptRegistry, policy: Policy, meta: SchemaMetadata,
                 capabilities: list[str], settings: Settings):
        self.spec = AgentSpec(
            name="smalltalk",
            description=DESCRIPTION,
            input_model=SmalltalkAgentIn,
            output_model=SmalltalkAgentOut,
            model=ModelRef(primary=settings.model_smalltalk, temperature=settings.llm_temperature,
                           max_retries=settings.llm_max_retries),
        )
        self.chat = chat
        self.prompt = prompt
        self.policy = policy
        self.meta = meta
        self.capabilities = capabilities

    async def run(self, task: SmalltalkAgentIn) -> SmalltalkAgentOut:
        system = self.prompt.render(agent="smalltalk", name="system", **self._facts(task.principal))
        reply = await self.chat.ainvoke([SystemMessage(system), HumanMessage(task.question)])
        text = reply.text.strip()
        if not text:
            return SmalltalkAgentOut(status="error", message="empty reply from the model")
        return SmalltalkAgentOut(status="ok", reply=text)

    def _facts(self, principal: Principal) -> dict:
        """What the caller may be told about: scoped to their role, never the whole schema."""
        role = principal.role
        tables = [{"name": t, "comment": self.meta.table_comments.get(t, ""), "columns": cols}
                  for t in self.meta.tables if (cols := self.policy.allowed_columns(role, t, self.meta))]
        return {
            "user_name": principal.name,
            "capabilities": self.capabilities,
            "tables": tables,
            "metrics": [{"name": m.name, "description": m.description} for m in self.policy.allowed_metrics(role)],
            "time_grains": self.policy.time_grains,
            "max_rows": self.policy.max_rows,
        }
