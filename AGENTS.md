# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.
Read this before changing code. These rules are **design constraints**, not suggestions.

## Project at a glance

`dtag` is a multi-agent data assistant built on **LangChain** and **LangGraph**.
A **coordinator** receives the user's request and delegates work to specialised
**subagents** (e.g. `query`, `analyse`, `chart`), then assembles the final answer.

```
src/
  agent/      # coordinator graph + subagent implementations (one module per agent)
  base/       # contracts & infrastructure: AgentSpec, SubAgent, AgentRegistry, LLM, PromptRegistry, DB, state
  tool/       # LangChain tools usable by agents (pure, stateless)
  prompt/     # versioned prompts: prompt/<agent>/<name>.v<N>.md (Jinja2)
  security/   # Principal, Policy (row-level / role-based access)
  util/       # pure helpers (plan validation, SQL compilation, joins)
  api/        # FastAPI entrypoints (composition root lives here / in main)
  config.py   # Settings (pydantic-settings, read from env / .env)
test/
```

Tooling: Python ≥ 3.12, `uv` for dependencies, `pytest` (+ `pytest-asyncio`) for tests.

```bash
uv sync                 # install
uv run pytest           # run tests
```

---

## 1. Architecture: hub-and-spoke (CCA-F)

The system follows the **hub-and-spoke** multi-agent pattern from the Claude Certified
Architect – Foundations (CCA-F) guidance.

### 1.1 The coordinator is the only hub

- The coordinator **owns** the conversation, the plan, routing, and final synthesis.
- All communication flows **coordinator → subagent → coordinator**. Subagents never
  call, import, or message each other directly.
- If subagent B needs the output of subagent A, the coordinator runs A, then passes the
  relevant fields of A's result into B's input. There is no side channel.
- The coordinator decides *which* subagents run, in *what order*, and *whether to run them
  in parallel* (LangGraph `Send` fan-out). Subagents never decide what runs next.
- The coordinator is responsible for aggregating results, handling subagent errors,
  and deciding whether to retry, re-route, ask the user, or give up.

### 1.2 Subagents do NOT inherit coordinator context

This is the most important rule in the repo.

- A subagent receives **only** its typed input model (`AgentSpec.input_model`, a Pydantic
  model). It never sees the coordinator's message history, graph state, scratchpad,
  system prompt, or other subagents' outputs unless the coordinator **explicitly** copies
  a value into the input model.
- Anything a subagent needs (user question, `Principal`, prior results, constraints,
  time zone, …) must be an **explicit field** on its input model. If it is not in the
  input, the subagent does not have it.
- Subagents return **only** their typed output model (`AgentSpec.output_model`). The
  output must be self-contained and structured (status, payload, error message), so the
  coordinator can act on it without parsing free text.
- Do not pass `state`, `messages`, `config`, or the whole `AgentState` into a subagent.
  Do not read global/shared mutable state from inside a subagent.

```python
# ✅ Good — coordinator selects exactly what the subagent needs
task = AnalyseAgentIn(question=state.question, columns=q.columns, rows=q.rows)
result = await registry.get("analyse").run(task)

# ❌ Bad — leaks coordinator context into the subagent
result = await analyse_agent.run(state)                  # whole state
result = await analyse_agent.run_with_history(messages)  # conversation history
```

### 1.3 Subagent contract

Every subagent:

1. Subclasses `SubAgent[InT, OutT]` (or `LLMSubAgent`) from `base/agent_prop.py`.
2. Declares an `AgentSpec` with a unique `name`, a routing `description`
   (*what it does / when to use it / when NOT to use it*), `input_model`, `output_model`,
   and model reference.
3. Implements `async def run(self, task: InT) -> OutT` — a pure function of its input
   plus injected dependencies. No hidden inputs.
4. Is registered in `AgentRegistry` at startup; the coordinator discovers agents via
   `registry.specs()` / `registry.routing_tools()`, never by importing them.
5. Reports failures through its output model (e.g. `status="error" | "refused"`,
   `message=...`) instead of raising for expected/business failures. Unexpected
   exceptions may propagate; the coordinator catches them at the boundary.

### 1.4 Adding a new subagent — checklist

- [ ] `src/agent/<name>.py` with `<Name>AgentIn`, `<Name>AgentOut`, `<Name>Agent`.
- [ ] Prompt(s) in `src/prompt/<name>/<prompt>.v1.md`.
- [ ] Model name added to `Settings` (e.g. `model_<name>`), not hard-coded.
- [ ] Registered in the composition root; **no** edits needed inside other subagents.
- [ ] Tests that call `run()` with a hand-built input model and fake dependencies.

---

## 2. Framework: LangChain + LangGraph

- **LangGraph** is used for orchestration: the coordinator is a `StateGraph`
  (nodes, conditional edges, `Send` for parallel fan-out, `Command` for routing,
  `interrupt` for human-in-the-loop, a checkpointer for persistence).
- **LangChain** is used inside agents: `init_chat_model`, `create_agent`,
  `with_structured_output` / `ToolStrategy`, `BaseTool` / `@tool`, message types.
- Use framework primitives instead of re-implementing them (retries → `max_retries` /
  `with_fallbacks`; structured output → `with_structured_output`; tool calling →
  `bind_tools` / `create_agent`; parallelism → `Send`).
- Keep graph state (`base/state.py`) small and typed (`TypedDict` / Pydantic). Use reducers
  (`add_messages`, `operator.add`) explicitly for fields written by parallel branches.
- Prefer async APIs (`ainvoke`, `astream`) end to end.
- Model provider is chosen through config (`provider:model` strings or `Settings`),
  never by importing a provider-specific class in agent code.

---

## 3. Code style: explicit and concise

- **Explicit over clever.** Clear names, typed signatures, Pydantic models at every
  boundary. No `**kwargs` pass-through, no magic dict keys, no metaprogramming.
- **Concise.** Small functions with one responsibility. Delete dead code and commented-out
  code rather than leaving it. Avoid speculative abstractions — add one only when a second
  real use appears.
- **Typed everything.** Full type hints; `Any` only at true I/O boundaries.
- **Imports:** only what is used. No unused import blocks copied between modules.
- **Comments** explain *why*, not *what*. Module docstring for each non-trivial module.
- **Logging** via `logging.getLogger(__name__)`; no `print` in library code.
- **Errors:** raise specific exceptions with actionable messages; never swallow
  exceptions silently.

---

## 4. Loose coupling & no hard-coding

### 4.1 Dependency direction

```
api / main (composition root)
      │ wires everything
      ▼
agent/*  ──depends on──►  base/* (contracts) , tool/* , util/* , security/*
```

- `base/`, `util/`, `tool/`, `security/` must **not** import from `agent/` or `api/`.
- Subagent modules must **not** import each other.
- The coordinator depends on the `SubAgent` / `AgentSpec` **contracts** and the
  `AgentRegistry`, not on concrete subagent classes.

### 4.2 Dependency injection

- Pass collaborators (`LLM`/`ModelFactory`, `PromptRegistry`, `Database`, `Policy`,
  `SchemaMetadata`, tools) through constructors. Objects are built **once** in the
  composition root and injected.
- Do not instantiate infrastructure (DB pools, LLM clients, settings) at import time or
  as class attributes. ❌ `settings = get_settings()` at class level → ✅ inject the
  value (or `Settings`) via `__init__`/factory.
- Tools are injectable (`tools: list[BaseTool] | None`) so tests can swap them.

### 4.3 No hard-coding

| Thing | Where it belongs |
|---|---|
| Model names, temperatures, timeouts, retries | `Settings` (`config.py`, env / `.env`) |
| URLs, DSNs, API keys, DB schema name | `Settings` — **never** commit secrets |
| Prompts / instructions | `src/prompt/<agent>/<name>.v<N>.md`, loaded via `PromptRegistry` |
| Agent names used for routing | `AgentSpec.name`, looked up via the registry |
| Limits (max attempts, row caps, …) | `Settings` or a named constant with a single owner |
| Table / column / business metadata | `SchemaMetadata`, not string literals in agents |

- No inline prompt strings longer than a sentence inside Python code.
- No string literals of other agents' names inside an agent.
- Magic numbers become named constants or settings.

---

## 5. Testing

- Every subagent is testable **in isolation**: construct its input model by hand, inject
  fake LLM / DB / tools, call `run()`, assert on the output model. If a test needs the
  coordinator to test a subagent, the coupling is wrong.
- Coordinator tests use fake subagents registered in a fresh `AgentRegistry`.
- No network calls in unit tests (use fake chat models / overrides in `ModelFactory`).

---

## 6. Before you finish a change

- [ ] Hub-and-spoke preserved: no subagent→subagent calls, no implicit context sharing.
- [ ] New inputs a subagent needs are explicit fields on its input model.
- [ ] No new hard-coded models, URLs, prompts, credentials, or magic numbers.
- [ ] No new import from `agent/` into `base/`, `util/`, `tool/`, `security/`.
- [ ] Code is typed, minimal, and free of dead code / unused imports.
- [ ] `uv run pytest` passes.
