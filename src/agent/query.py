"""Query subagent: turns a data request into a validated query plan, compiles it to SQL and runs it.

Each plan attempt has two separate phases, so helper tools and structured output never constrain each other:
1. Tool loop over the helper tools (e.g. `resolve_time`), bound as configured in `Settings` (see `base.tool_loop`).
2. One structured-output call that forces a `PlanOrRefusal` from that transcript.
The plan is then validated against the caller's policy; fixable errors go back to the LLM for another attempt.
"""

import logging
from collections.abc import Callable
from datetime import date
from time import monotonic
from typing import Any, Literal

import psycopg
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError

from base.agent_prop import AgentSpec, ModelRef, SubAgent
from base.db import Database
from base.metadata import SchemaMetadata
from base.prompt import PromptRegistry
from base.tool_loop import build_tool_loop, run_tool_loop
from base.trace import Clipped
from config import Settings
from security.policy import Policy
from security.principal import Principal
from tool.time import build_time_tool
from util.compiler import compile_plan
from util.query_plan import QueryPlan, with_default_order
from util.validator import repair_plan, validate_plan

log = logging.getLogger(__name__)


class QueryAgentIn(BaseModel):
    """Everything the query agent gets: one data request and who is asking. No conversation history."""

    question: str = Field(description=(
        "A self-contained, natural-language description of the data to fetch, in any language "
        "(e.g. 'revenue by region for last quarter'). It must not rely on earlier turns: the coordinator "
        "resolves references like 'the same for March' into a complete request before calling."))
    principal: Principal = Field(description=(
        "The authenticated caller, set by the server from the session, never from LLM output or the "
        "request body. Decides which tables, columns, metrics and rows (row-level security) are allowed."))


class PlanOrRefusal(QueryPlan):
    """Structured response of the planning LLM: a query plan, or a refusal reason."""

    unanswerable: str | None = Field(None, description=(
        "Set only when the request cannot be answered with the allowed tables, columns and metrics: "
        "a short reason for the user. Leave every other field empty in that case."))


class QueryAgentOut(BaseModel):
    """Result of one query run. Self-contained: the coordinator acts on `status` without parsing text."""

    status: Literal["ok", "refused", "error"] = Field(description=(
        "'ok': the query ran and `columns`/`rows` hold the result (possibly zero rows). "
        "'refused': the request is unanswerable with the available data, or violates the caller's "
        "access policy; do not retry, explain `message` to the user. "
        "'error': no valid plan after the allowed attempts, or the database failed; the coordinator may "
        "rephrase the request and retry, or report the failure."))
    message: str | None = Field(None, description=(
        "Human-readable reason when status is 'refused' or 'error'; None when status is 'ok'. "
        "Never contains SQL or database error details."))
    plan: QueryPlan | None = Field(None, description=(
        "The validated query plan that was executed (also set on a policy refusal or database error, "
        "for debugging). None when no plan was produced."))
    sql: str | None = Field(None, description=(
        "The parameterised SQL compiled from `plan` (placeholders, no values), for logging and display. "
        "None when the query was not compiled."))
    columns: list[str] = Field(default_factory=list, description=(
        "Output column names, in order. They are the plan's output aliases (dimension, measure or column "
        "aliases) and are the keys of every row."))
    rows: list[dict[str, Any]] = Field(default_factory=list, description=(
        "Result rows, one dict per row keyed by `columns`, with database-native values (int, Decimal, "
        "date/datetime, str, bool, None). Already filtered by the caller's row-level security."))
    truncated: bool = Field(False, description=(
        "True when the result reached the policy's row cap (`Policy.max_rows`), so more rows may exist: "
        "totals computed from `rows` can be incomplete."))


DESCRIPTION = (
    "Fetches data from the business database for the current user's question and returns it as a table "
    "(columns + rows). Handles listing records, counts, totals/averages and other metrics, grouping by "
    "dimensions or time (day/week/month/quarter/year), filtering (including relative periods like "
    "'last quarter'), sorting and top-N. Results are already restricted to what the user's role may see. "
    "Use it whenever the answer needs actual numbers or records from the database, and run it BEFORE any "
    "agent that analyses or charts data. "
    "Do NOT use it for greetings, general knowledge, questions about earlier results already in the "
    "conversation, interpreting/explaining data, or drawing charts."
)


class QueryAgent(SubAgent[QueryAgentIn, QueryAgentOut]):
    def __init__(self, chat: BaseChatModel, prompt: PromptRegistry, db: Database, meta: SchemaMetadata,
                 policy: Policy, settings: Settings, tools: list[BaseTool] | None = None,
                 clock: Callable[[], date] = date.today):
        self.spec = AgentSpec(
            name="query",
            description=DESCRIPTION,
            input_model=QueryAgentIn,
            output_model=QueryAgentOut,
            model=ModelRef(primary=settings.model_query, temperature=settings.llm_temperature,
                           max_retries=settings.llm_max_retries),
        )
        self.prompt = prompt
        self.db = db
        self.meta = meta
        self.policy = policy
        self.clock = clock
        self.log_max_chars = settings.log_max_chars
        self.recursion_limit = settings.query_recursion_limit
        self.max_attempts = settings.query_max_plan_attempts
        # Phase 1 (helper tools) and phase 2 (structured plan) are configured independently.
        self.tool_loop = build_tool_loop(chat, tools if tools is not None else [build_time_tool(clock)],
                                         settings.query_tool_choice, settings.query_tool_strict)
        self.planner: Runnable = chat.with_structured_output(PlanOrRefusal, method=settings.llm_structured_method,
                                                             strict=settings.llm_structured_strict)

    def _system_prompt(self, principal: Principal) -> str:
        role = self.policy.role(principal.role)
        tables = {
            t: [self.meta.tables[t][c] for c in self.policy.allowed_columns(principal.role, t, self.meta)]
            for t in (role.tables if role else {})
            if t in self.meta.tables
        }
        return self.prompt.render(
            agent="query",
            name="plan",
            today=self.clock().isoformat(),
            tables=tables,
            table_comments=self.meta.table_comments,
            metrics=self.policy.allowed_metrics(principal.role),
            time_grains=self.policy.time_grains,
            max_joins=self.policy.max_joins,
        )

    async def run(self, task: QueryAgentIn) -> QueryAgentOut:
        principal = task.principal
        messages: list[AnyMessage] = [
            SystemMessage(self._system_prompt(principal)),
            HumanMessage(task.question),
        ]
        errors: list[str] = []

        for attempt in range(1, self.max_attempts + 1):
            # 1. helper tools, then a forced structured plan from that transcript
            messages = (await run_tool_loop(self.tool_loop, messages, self.recursion_limit)).messages
            out = await self._plan(messages)
            if out is None:  # malformed structured output: let the model correct it
                errors = ["no valid plan returned"]
                messages.append(HumanMessage(self._retry_message(None, errors)))
                continue
            log.debug("attempt %d | plan %s", attempt, Clipped(out.model_dump(mode="json"), self.log_max_chars))

            if out.unanswerable:
                return QueryAgentOut(status="refused", message=out.unanswerable)
            plan, repairs = repair_plan(QueryPlan(**out.model_dump(exclude={"unanswerable"})), self.policy)
            if repairs:
                log.debug("attempt %d | repaired plan | %s", attempt, repairs)

            # 2. validate against the principal's policy
            res = validate_plan(plan, principal, self.policy, self.meta)
            if res.violations:  # authorization problem: never retry around it
                return QueryAgentOut(status="refused", message="; ".join(res.violations), plan=plan)
            if res.errors:  # fixable: tell the LLM and let it try again
                errors = res.errors
                log.debug("attempt %d | invalid plan, retrying | %s", attempt, errors)
                messages.append(HumanMessage(self._retry_message(plan, errors)))
                continue

            # Keys come from the plan's own output names, so the default order needs no re-validation.
            plan = with_default_order(plan)
            # 3. compile -> 4. execute (RLS and read-only txn are enforced inside Database.fetch)
            sql, params = compile_plan(plan, res.tables, self.policy, self.meta)
            log.debug("sql | %s | params %s", Clipped(sql, self.log_max_chars), Clipped(params, self.log_max_chars))
            started = monotonic()
            try:
                columns, rows = await self.db.fetch(sql, params, principal, max_rows=self.policy.max_rows)
            except psycopg.Error as e:
                log.exception("sql failed | %s", sql)
                return QueryAgentOut(status="error", message=f"query failed: {type(e).__name__}",
                                     plan=plan, sql=sql)
            log.debug("fetched | %d rows x %d columns | %dms%s", len(rows), len(columns),
                      int((monotonic() - started) * 1000), " | hit the row limit" if len(rows) >= self.policy.max_rows else "")
            return QueryAgentOut(
                status="ok", plan=plan, sql=sql, columns=columns, rows=rows,
                truncated=len(rows) >= self.policy.max_rows,
            )

        return QueryAgentOut(status="error", message="could not build a valid plan: " + "; ".join(errors))

    async def _plan(self, transcript: list[AnyMessage]) -> PlanOrRefusal | None:
        """Phase 2: the plan, forced to the `PlanOrRefusal` schema. None when the model's output is malformed."""
        ask = HumanMessage(self.prompt.render(agent="query", name="finalize"))
        try:
            return await self.planner.ainvoke([*transcript, ask])
        except (OutputParserException, ValidationError) as e:
            log.warning("could not parse the plan | %s", e)
            return None

    def _retry_message(self, plan: QueryPlan | None, errors: list[str]) -> str:
        previous = plan.model_dump_json(exclude_none=True) if plan else ""
        return self.prompt.render(agent="query", name="retry", previous=previous, errors=errors)
