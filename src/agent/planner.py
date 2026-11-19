"""Coordinator planner: decides which subagents run, in which stages, with which self-contained request.

The plan schema is built from the registry, so agent names are an enum the model cannot escape. Dependencies
are checked in code from the agents' contracts: an agent with a required context input (declared in its own
spec) needs an item of that kind in the conversation or from an earlier stage, and an agent that replies to
the user directly (`reply`) must be the only agent in its plan. Invalid plans are sent back to the model to fix.

Context inputs: the model only places steps in stages and names an existing item in `refs` when the user means
one that is not the latest. Waiting is derived here, not asked of the model: an input of a step placed after a
stage that produces its kind is `awaiting` that item (the coordinator binds its id when the stage is done). A ref
in that position (an older item, or a guessed id of the coming one) contradicts the stage order and is replaced,
since every agent takes at most one dataset; this saves the model a retry it often needs to get it right.
"""

import logging
from collections import Counter
from enum import Enum

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError, model_validator

from base.agent_prop import AgentSpec
from base.agent_registry import AgentRegistry
from base.contracts import REPLY_FIELD, ContextKind, ConversationContext
from base.prompt import PromptRegistry
from base.state import Step
from base.trace import Clipped
from config import Settings

log = logging.getLogger(__name__)


class PlanError(RuntimeError):
    pass


class PlanResult(BaseModel):
    reasoning: str
    stages: list[list[Step]]
    direct_answer: str | None = None


def needs_dataset(spec: AgentSpec) -> bool:
    return any(i.kind == "dataset" and i.required for i in spec.context_inputs)


def provides_dataset(spec: AgentSpec) -> bool:
    return "rows" in spec.output_model.model_fields


def produced_kinds(spec: AgentSpec) -> set[ContextKind]:
    return {"dataset"} if provides_dataset(spec) else set()


def replies_directly(spec: AgentSpec) -> bool:
    return REPLY_FIELD in spec.output_model.model_fields


def build_plan_schema(agent_names: list[str]) -> type[BaseModel]:
    AgentName = Enum("AgentName", {n: n for n in agent_names}, type=str)

    # Flat list of steps with a stage number, not nested lists: small local models cannot produce
    # `list[list[...]]` reliably under constrained (json_schema) decoding.
    class PlannedStep(BaseModel):
        agent: AgentName
        stage: int = Field(ge=1, description="1 runs first; steps with the same number run in parallel.")
        request: str = Field(min_length=1, description=(
            "Complete, self-contained instruction for this agent in the user's language. The agent does NOT "
            "see the conversation: resolve references such as 'the same for March' into explicit terms."))
        refs: dict[str, str] = Field(default_factory=dict, description=(
            "For an agent with context inputs: input name -> id of an EXISTING conversation-context item the user "
            "means, e.g. {\"dataset\": \"ds2\"}. Required when that item is not the latest; empty means the latest. "
            "Leave it empty for data an earlier stage of this plan fetches."))

    class Plan(BaseModel):
        reasoning: str = Field(description="One or two sentences on why these agents, in this order.")
        steps: list[PlannedStep] = Field(default_factory=list, description=(
            "Agents to run. Empty only when answering directly."))
        direct_answer: str | None = Field(None, description=(
            "Only when no agent is needed (e.g. a follow-up already answered in the conversation): the reply "
            "to the user. Leave `steps` empty then."))

        @model_validator(mode="after")
        def _check(self):
            # Small models often emit "" for "nothing here"; normalise instead of rejecting the plan.
            if self.direct_answer is not None and not self.direct_answer.strip():
                self.direct_answer = None
            agents = [s.agent for s in self.steps]
            if len(agents) != len(set(agents)):
                raise ValueError("each agent may appear at most once")
            if not self.steps and not self.direct_answer:
                raise ValueError("give either steps or a direct_answer")
            return self

        def stages(self) -> list[list[Step]]:
            """Steps grouped by stage number, in order (gaps in the numbering are ignored)."""
            numbers = sorted({s.stage for s in self.steps})
            return [[Step(agent=s.agent.value, request=s.request, refs={k: v for k, v in s.refs.items() if v})
                     for s in self.steps if s.stage == n]
                    for n in numbers]

    return Plan


class Planner:
    def __init__(self, chat: BaseChatModel, prompt: PromptRegistry, registry: AgentRegistry, settings: Settings):
        self.registry = registry
        self.max_attempts = settings.coordinator_max_plan_attempts
        self.history_messages = settings.coordinator_history_messages
        self.log_max_chars = settings.log_max_chars
        self.model = chat.with_structured_output(build_plan_schema([s.name for s in registry.specs()]),
                                                 method=settings.llm_structured_method,
                                                 strict=settings.llm_structured_strict)
        self.prompt = prompt
        self.agents = [{"name": s.name, "description": s.description,
                        "needs_dataset": needs_dataset(s), "provides_dataset": provides_dataset(s),
                        "replies_directly": replies_directly(s),
                        "context_inputs": [{"name": i.name, "kind": i.kind, "description": i.description,
                                            "required": i.required} for i in s.context_inputs]}
                       for s in registry.specs()]

    def system_prompt(self, context: ConversationContext) -> str:
        return self.prompt.render(agent="coordinator", name="plan", agents=self.agents, context=context.describe())

    async def plan(self, history: list[AnyMessage], context: ConversationContext | None = None) -> PlanResult:
        """Plan the last user message, given recent conversation `history` (ending with that message) and the
        conversation context (only its summaries are shown, never bulk data)."""
        context = context or ConversationContext()
        messages: list[AnyMessage] = [SystemMessage(self.system_prompt(context)),
                                      *history[-self.history_messages:]]
        problems: list[str] = []
        log.debug("planner | input | %d history messages | context %s", len(messages) - 1,
                  Clipped(context.describe(), self.log_max_chars))
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw = await self.model.ainvoke(messages)
            except ValidationError as e:
                problems = [str(e)]
            else:
                if raw is None:
                    problems = ["no plan returned"]
                else:
                    log.debug("planner | attempt %d | model plan %s", attempt,
                              Clipped(raw.model_dump(mode="json"), self.log_max_chars))
                    result = PlanResult(reasoning=raw.reasoning, direct_answer=raw.direct_answer,
                                        stages=self._await_produced(raw.stages()))
                    problems = self._dependency_errors(result.stages, context)
                    if not problems:
                        return result
            log.info("planner | plan rejected | %s", problems)
            messages.append(HumanMessage("Your plan is invalid:\n- " + "\n- ".join(problems)
                                         + "\nReturn a corrected plan."))
        raise PlanError(f"no valid plan after {self.max_attempts} attempts: {'; '.join(problems)}")

    def _await_produced(self, stages: list[list[Step]]) -> list[list[Step]]:
        """Inputs of a step placed after a stage that produces their kind wait for that item (see module doc)."""
        produced: set[ContextKind] = set()
        out: list[list[Step]] = []
        for stage in stages:
            bound: list[Step] = []
            for step in stage:
                waiting = [i.name for i in self.registry.get(step.agent).spec.context_inputs if i.kind in produced]
                if replaced := {n: step.refs[n] for n in waiting if n in step.refs}:
                    log.info("planner | %s takes the data of an earlier stage | dropped refs %s", step.agent, replaced)
                bound.append(step.model_copy(update={
                    "refs": {n: item_id for n, item_id in step.refs.items() if n not in waiting},
                    "awaiting": waiting}) if waiting else step)
            out.append(bound)
            produced |= {k for step in stage for k in produced_kinds(self.registry.get(step.agent).spec)}
        return out

    def _dependency_errors(self, stages: list[list[Step]], context: ConversationContext) -> list[str]:
        errors: list[str] = []
        data_available = bool(context.datasets)
        producers: Counter[ContextKind] = Counter()  # producing steps in earlier stages of this plan, by kind
        flat = [s.agent for stage in stages for s in stage]
        if len(flat) > 1:
            errors += [f"'{name}' replies to the user directly and must be the only agent in the plan"
                       for name in flat if replies_directly(self.registry.get(name).spec)]
        for i, stage in enumerate(stages):
            specs = [self.registry.get(s.agent).spec for s in stage]
            errors += [f"'{s.name}' in stage {i + 1} needs data, but no earlier stage fetches it and no table is available"
                       for s in specs if needs_dataset(s) and not data_available]
            errors += [problem for s in stage for problem in self._input_errors(s, context, producers)]
            data_available = data_available or any(provides_dataset(s) for s in specs)
            producers.update(k for s in specs for k in produced_kinds(s))
        return errors

    def _input_errors(self, step: Step, context: ConversationContext, producers: Counter[ContextKind]) -> list[str]:
        inputs = {i.name: i for i in self.registry.get(step.agent).spec.context_inputs}
        errors = [f"'{step.agent}' has no context input '{name}'; its inputs: {', '.join(inputs) or 'none'} "
                  f"(leave refs empty)" for name in step.refs if name not in inputs]
        for name, item_id in step.refs.items():
            if name in inputs and item_id not in (items := context.items(inputs[name].kind)):
                errors.append(f"'{step.agent}' refs unknown {inputs[name].kind} '{item_id}'; available: "
                              f"{', '.join(items) or 'none'} (or leave it out for the latest)")
        for name in step.awaiting:  # derived in _await_produced, so always a declared input
            kind = inputs[name].kind
            if producers[kind] > 1:  # the coordinator could not tell which item to bind
                errors.append(f"'{step.agent}' takes the {kind} of an earlier stage, but {producers[kind]} earlier "
                              f"steps produce one; keep only one of them before it")
        return errors
