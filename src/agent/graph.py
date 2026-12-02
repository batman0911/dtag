"""Coordinator (hub) as a LangGraph StateGraph.

    START -> plan --route--> run_agent (x N, parallel via Send) -> advance --route--> ... -> answer -> END
                   \\--> END (direct answer, no agents)

- `plan`      the planner LLM picks stages of subagents and writes each one a self-contained request.
- `run_agent` one subagent run. Its input is built from a `TaskContext` (request, principal, conversation
              context) with only the fields its input model declares; it never sees the messages or the state.
- `advance`   gathers a stage: adds a published dataset to the conversation context, binds it into the `refs`
              of later steps `awaiting` it (the plan in the state shows which id each step used), and stops
              early when a fetch failed or nothing in the stage worked.
- `answer`    the coordinator LLM writes the reply from compact results (no full tables, no figures),
              unless the only result is a subagent's direct `reply` (e.g. small talk), which is returned as-is.

Data flows query -> analyse/chart through the conversation context in the state, never through an LLM prompt.
The context keeps the datasets of the thread by id, so a follow-up ("now chart it", "chart the 2025 one")
reuses the latest one or the one the planner points the step at, without fetching again.
"""

import asyncio
import json
import logging
from time import monotonic
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import ValidationError

from agent.planner import Planner, produced_kinds
from base.agent_registry import AgentRegistry, RegistryError
from base.contracts import (AnalysisItem, ContextInput, ConversationContext, TaskContext, analysis_from, dataset_from,
                            missing_fields, reply_from)
from base.prompt import PromptRegistry
from base.state import AgentCall, AgentResult, CoordinatorState, Step
from base.trace import Clipped, agent_scope
from config import Settings

log = logging.getLogger(__name__)

# `agent` field of the coordinator's own log lines and LLM calls (subagent work is labelled with the agent's name).
COORDINATOR_LOG = "coordinator"
PLANNER_LOG = "coordinator.plan"
ANSWER_LOG = "coordinator.answer"


def compact_output(output: dict[str, Any] | None, preview_rows: int, field_max_chars: int) -> dict[str, Any]:
    """Shrink a subagent output for the answer LLM: preview long tables, omit oversized fields."""
    out: dict[str, Any] = {}
    for key, value in (output or {}).items():
        if key == "rows" and isinstance(value, list):
            out["row_count"] = len(value)
            value = value[:preview_rows]
        text = json.dumps(value, default=str, ensure_ascii=False)
        out[key] = value if len(text) <= field_max_chars else f"<omitted: {len(text)} chars>"
    return out


class Coordinator:
    """The hub: owns planning, dispatch, error handling and the final answer."""

    def __init__(self, registry: AgentRegistry, planner: Planner, chat: BaseChatModel, prompt: PromptRegistry,
                 settings: Settings):
        self.registry = registry
        self.planner = planner
        self.chat = chat
        self.prompt = prompt
        self.settings = settings

    async def plan(self, state: CoordinatorState) -> dict:
        with agent_scope(PLANNER_LOG):
            self._log_state("plan", "state in", state)
            result = await self.planner.plan(state["messages"], self._context(state))
            log.info("plan | stages %s | reasoning %s", [[s.agent for s in st] for st in result.stages], result.reasoning)
            # `context` is deliberately not reset: it carries the conversation across turns.
            update: dict[str, Any] = {
                "stages": result.stages, 
                "stage": 0, 
                "results": None,
                "answer": result.direct_answer or ""
            }
            if result.direct_answer:
                update["messages"] = [AIMessage(result.direct_answer)]
            self._log_state("plan", "update", update)
            return update

    def route(self, state: CoordinatorState) -> list[Send] | str:
        with agent_scope(COORDINATOR_LOG):
            stages, i = state["stages"], state["stage"]
            if not stages:
                log.debug("route | no stages | -> end (direct answer)")
                return END
            if i >= len(stages):
                log.debug("route | all stages done or stopped | -> answer")
                return "answer"
            log.debug("route | stage %d/%d | -> %s in parallel", i + 1, len(stages), [s.agent for s in stages[i]])
            sends = []
            for step in stages[i]:
                task_context, inputs = self._task_context(state, step)
                sends.append(Send("run_agent", AgentCall(stage=i, step=step, context=task_context, inputs=inputs)))
            return sends

    def _task_context(self, state: CoordinatorState, step: Step) -> tuple[TaskContext, dict[str, str]]:
        """The request, the caller, and the context items the agent declares (by ref, else the latest), plus the
        ids of those items by input name."""
        context, dataset, ids = self._context(state), None, {}
        try:
            inputs = self.registry.get(step.agent).spec.context_inputs
        except RegistryError:
            inputs = ()  # run_agent reports the unknown agent
        for i in (i for i in inputs if i.kind == "dataset"):
            # Still awaiting means its producer published nothing: no item, never a fallback to an older one.
            if i.name not in step.awaiting:
                item_id = step.refs.get(i.name) or context.latest_dataset_id
                dataset = context.resolve(i.kind, item_id)
                if dataset is not None:
                    ids[i.name] = item_id
            log.debug("route | %s | input '%s' <- %s", step.agent, i.name,
                      "nothing (still awaiting: its producer published no item)" if i.name in step.awaiting
                      else f"{step.refs[i.name]} (ref)" if i.name in step.refs
                      else f"{context.latest_dataset_id} (latest)")
        analysis = self._earlier_analysis(state, inputs, next(iter(ids.values()), None))
        if analysis is not None:
            log.debug("route | %s | analysis of an earlier stage <- %d finding(s), %d chart(s)", step.agent,
                      len(analysis.findings), len(analysis.charts))
        return TaskContext(question=step.request, principal=state["principal"], dataset=dataset,
                           analysis=analysis), ids

    @staticmethod
    def _earlier_analysis(state: CoordinatorState, inputs: tuple[ContextInput, ...],
                          dataset_id: str | None) -> AnalysisItem | None:
        """For a declared `analysis` input: the latest successful analysis of an earlier stage of this plan made
        from the same dataset as this step (so its charts are drawn from the rows they were validated on)."""
        if dataset_id is None or not any(i.kind == "analysis" for i in inputs):
            return None
        analyses = [a for r in state.get("results") or []
                    if r.stage < state["stage"] and dataset_id in r.inputs.values()
                    and (a := analysis_from(r.output or {}))]
        return analyses[-1] if analyses else None

    async def run_agent(self, call: AgentCall) -> dict:
        with agent_scope(call["step"].agent):
            return await self._run_agent(call)

    async def _run_agent(self, call: AgentCall) -> dict:
        step, started = call["step"], monotonic()

        def result(status: str, message: str | None = None, output: dict | None = None) -> dict:
            run = AgentResult(stage=call["stage"], agent=step.agent, request=step.request, status=status,
                              message=message, output=output, inputs=call["inputs"],
                              duration_ms=int((monotonic() - started) * 1000))
            log.debug("run_agent | output | %s | %dms | %s | %s", status, run.duration_ms, message or "-",
                      self._clip(output) if output else "-")
            return {"results": [run]}

        try:
            agent = self.registry.get(step.agent)
        except RegistryError as e:
            return result("error", str(e))
        try:
            task = call["context"].input_for(agent.spec.input_model)
        except ValidationError as e:
            missing = missing_fields(e)
            return result("error", f"missing input: {', '.join(missing)}" if missing else f"invalid input: {e}")
        if log.isEnabledFor(logging.DEBUG):  # dumping the input copies every row
            log.debug("run_agent | input | stage %d | %s", call["stage"] + 1, self._clip(task.model_dump()))
        try:
            out = await asyncio.wait_for(agent.run(task), timeout=agent.spec.timeout_s)
        except TimeoutError:
            return result("error", f"{step.agent} timed out after {agent.spec.timeout_s}s")
        except Exception as e:  # unexpected failure: contain it at the hub boundary, keep the details in logs
            log.exception("run_agent | failed | %s", type(e).__name__)
            return result("error", f"{step.agent} failed unexpectedly ({type(e).__name__})")
        dumped = out.model_dump()
        return result(dumped.get("status", "ok"), dumped.get("message"), dumped)

    def advance(self, state: CoordinatorState) -> dict:
        with agent_scope(COORDINATOR_LOG):
            self._log_state("advance", "state in", state)
            i = state["stage"]
            stage_results = [r for r in state["results"] if r.stage == i]
            datasets = [d.model_copy(update={"source": r.request})
                        for r in stage_results if (d := dataset_from(r.output or {}))]
            # Stop when later stages lose what they depend on: a failed fetch, or a stage where nothing worked.
            # Other failures (e.g. a chart next to a working analysis) leave the rest usable; the answer explains.
            failed = (any(r.status != "ok" and self._produces_dataset(r.agent) for r in stage_results)
                      or all(r.status != "ok" for r in stage_results))
            context, published = self._context(state), []
            for dataset in datasets:
                context = context.with_dataset(dataset, self.settings.coordinator_max_datasets)
                published.append(context.latest_dataset_id)
            log.debug("advance | stage %d done | results %s | published %s | %s", i + 1,
                      [f"{r.agent}={r.status}" for r in stage_results], published or "nothing",
                      "a step failed -> stop, answer from what ran" if failed
                      else f"-> stage {i + 2}" if i + 1 < len(state["stages"]) else "-> answer")
            update = {"stage": len(state["stages"]) if failed else i + 1, "context": context,
                      "stages": [*state["stages"][:i + 1], *[[self._bind(s, published) for s in stage]
                                                             for stage in state["stages"][i + 1:]]]}
            self._log_state("advance", "update", update)
            return update

    def _bind(self, step: Step, dataset_ids: list[str]) -> Step:
        """Move awaiting dataset inputs into `refs` once this stage published their item. The planner allows one
        producing step per awaited kind, so a single published id is the one; otherwise the step keeps waiting."""
        if len(dataset_ids) != 1 or not step.awaiting:
            return step
        kinds = {i.name: i.kind for i in self.registry.get(step.agent).spec.context_inputs}
        bound = [n for n in step.awaiting if kinds.get(n) == "dataset"]
        if not bound:
            return step
        log.debug("advance | bind | %s | inputs %s -> %s", step.agent, bound, dataset_ids[0])
        return step.model_copy(update={"refs": {**step.refs, **dict.fromkeys(bound, dataset_ids[0])},
                                       "awaiting": [n for n in step.awaiting if n not in bound]})

    def _produces_dataset(self, agent: str) -> bool:
        try:
            return "dataset" in produced_kinds(self.registry.get(agent).spec)
        except RegistryError:
            return False

    @staticmethod
    def _context(state: CoordinatorState) -> ConversationContext:
        return state.get("context") or ConversationContext()

    def _clip(self, value: Any) -> Clipped:
        return Clipped(value, self.settings.log_max_chars)

    def _log_state(self, node: str, label: str, values: CoordinatorState | dict[str, Any]) -> None:
        """Log the state a node starts from ("state in") or the update it returns ("update"), compactly: ids,
        statuses, counts and the conversation context, never bulk data. In an update only the written keys appear,
        `messages` counts the added messages and `results: null` is the reset of a new turn."""
        if not log.isEnabledFor(logging.DEBUG):
            return
        view: dict[str, Any] = {}
        if "question" in values:
            view["question"] = values["question"]
        if "messages" in values:
            view["messages"] = len(values["messages"] or [])
        if "stages" in values:
            view["stages"] = [[{"agent": s.agent, "refs": s.refs, "awaiting": s.awaiting} for s in st]
                              for st in values["stages"] or []]
        if "stage" in values:
            view["next_stage"] = values["stage"] + 1
        if "results" in values:
            results = values["results"]
            view["results"] = None if results is None else [f"{r.stage + 1}:{r.agent}={r.status}" for r in results]
        if "context" in values:
            context = values["context"] or ConversationContext()
            view["context"] = {"latest": context.latest_dataset_id, "seq": context.dataset_seq,
                               "items": context.describe()}
        if "answer" in values:
            view["answer"] = values["answer"]
        log.debug("%s | %s | %s", node, label, self._clip(view), stacklevel=2)  # file:line of the node

    async def answer(self, state: CoordinatorState) -> dict:
        with agent_scope(ANSWER_LOG):
            self._log_state("answer", "state in", state)
            if len(state["results"]) == 1 and (direct := reply_from(state["results"][0].output or {})):
                log.debug("answer | direct reply from %s | no answer LLM", state["results"][0].agent)
                update = {"answer": direct, "messages": [AIMessage(direct)]}
            else:
                results = [{"agent": r.agent, "request": r.request, "status": r.status, "message": r.message,
                            "output": compact_output(r.output, self.settings.coordinator_preview_rows,
                                                     self.settings.coordinator_field_max_chars)}
                           for r in state["results"]]
                # Planned steps that never ran (the run stopped early): the answer must not claim their output.
                ran = {(r.stage, r.agent) for r in state["results"]}
                skipped = [{"agent": s.agent, "request": s.request} for i, stage in enumerate(state["stages"])
                           for s in stage if (i, s.agent) not in ran]
                system = self.prompt.render(agent="coordinator", name="answer", question=state["question"],
                                            results_json=json.dumps(results, default=str, ensure_ascii=False),
                                            skipped_json=json.dumps(skipped, ensure_ascii=False) if skipped else "")
                reply = await self.chat.ainvoke([SystemMessage(system), HumanMessage(state["question"])])
                update = {"answer": reply.text, "messages": [AIMessage(reply.text)]}
            self._log_state("answer", "update", update)
            return update

    def compile(self, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
        g = StateGraph(CoordinatorState)
        g.add_node("plan", self.plan)
        g.add_node("run_agent", self.run_agent)
        g.add_node("advance", self.advance)
        g.add_node("answer", self.answer)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self.route, ["run_agent", "answer", END])
        g.add_edge("run_agent", "advance")  # all parallel branches of a stage join here
        g.add_conditional_edges("advance", self.route, ["run_agent", "answer", END])
        g.add_edge("answer", END)
        return g.compile(checkpointer=checkpointer or InMemorySaver())
