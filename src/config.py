from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from base.tool_loop import ToolChoice
from security.principal import Principal

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App connects with the read-only RLS role, never the owner.
    app_database_url: str = "postgresql://data_agent_app:data_agent_app@localhost:5433/sales"
    db_schema: str = "data_agent"  # Postgres schema holding the tables (see scripts/seed_db.py)
    statement_timeout_ms: int = 5000
    policy_path: Path = PROJECT_ROOT / "policy.yaml"  # roles, metrics, limits

    # 'openrouter' (default) or 'openai_compatible' (any OpenAI-style endpoint: OpenAI, Ollama, vLLM, ...)
    llm_provider: str = "openrouter"
    llm_base_url: str = "http://localhost:11434/v1"  # used when llm_provider = openai_compatible
    openrouter_base_url: str = "https://openrouter.ai/api/v1"  # used when llm_provider = openrouter
    llm_api_key: str = ""

    model_coordinator: str = Field("meta-llama/llama-3.3-70b-instruct:free",
                                   validation_alias=AliasChoices("model_coordinator", "model_router"))
    model_query: str = "meta-llama/llama-3.3-70b-instruct:free"
    model_analyse: str = "meta-llama/llama-3.3-70b-instruct:free"
    model_chart: str = "meta-llama/llama-3.3-70b-instruct:free"
    model_smalltalk: str = "meta-llama/llama-3.3-70b-instruct:free"
    model_dashboard: str = "meta-llama/llama-3.3-70b-instruct:free"
    # How to get structured output: function_calling | json_schema | json_mode.
    # LM Studio rejects the forced tool_choice that function_calling sends: use json_schema there.
    llm_structured_method: str = "function_calling"
    # Provider-side schema enforcement for structured output (None = provider default).
    llm_structured_strict: bool | None = None
    llm_temperature: float = 0.0
    llm_max_retries: int = 2

    # Analyse agent: the LLM gets a pandas profile, not the raw rows; these bound what it can see.
    analyse_sample_rows: int = 5        # example rows shown to the LLM (0 = none)
    analyse_tool_max_rows: int = 50     # max rows a drill-down tool may return
    analyse_top_k: int = 5              # top categories / contributors per column in the profile
    analyse_recursion_limit: int = 20   # LangGraph steps (LLM + tool calls) per analysis
    analyse_max_data_tool_calls: int = 2  # calls per drill-down tool per analysis (stops repeated calls)
    # Helper-tool binding, independent of the structured report: auto | any (first turn) | none (no tools).
    # LM Studio may reject a forced tool_choice ("any"), as it does for function_calling above.
    analyse_tool_choice: ToolChoice = "auto"
    analyse_tool_strict: bool = False  # provider-side schema enforcement of helper-tool arguments
    analyse_max_charts: int = 2         # charts the analysis may draw with the chart tool (0 = no chart tool)

    # Query agent: helper tools (resolve_time) run in their own loop; the plan comes from a separate structured call.
    query_tool_choice: ToolChoice = "auto"  # auto | any (first turn) | none (no tools)
    query_tool_strict: bool = False
    query_recursion_limit: int = 10     # LangGraph steps (LLM + tool calls) per plan attempt
    query_max_plan_attempts: int = 3    # rounds of: LLM produces a plan -> validator checks it

    # Chart agent: the LLM picks a structured ChartSpec; Plotly renders it with the external theme.
    chart_theme_path: Path = PROJECT_ROOT / "theme" / "chart.yaml"
    chart_sample_rows: int = 5          # example rows shown to the LLM (0 = none)
    chart_max_attempts: int = 3         # rounds of: LLM proposes a spec -> validator checks it
    chart_max_points: int = 5000        # rows plotted after aggregation / top-N
    chart_max_pie_slices: int = 8
    chart_max_transforms: int = 6       # data transforms (date parts, running totals, ...) per chart

    # Dashboard agent: composes the analysis (and its charts) of a plan into one page. Phase 1 may add a few
    # overview charts with the chart tool; phase 2 is the structured layout (title, KPIs, chart order).
    dashboard_max_kpis: int = 4
    dashboard_max_attempts: int = 3     # rounds of: LLM proposes the layout -> KPIs are checked on the data
    dashboard_max_extra_charts: int = 2  # charts it may add to the analysis' ones (0 = no chart tool)
    dashboard_tool_choice: ToolChoice = "auto"
    dashboard_tool_strict: bool = False
    dashboard_recursion_limit: int = 10  # LangGraph steps (LLM + tool calls) of phase 1

    # Coordinator (hub): plans stages of subagents, then writes the final answer from compact results.
    coordinator_max_plan_attempts: int = 3  # planner retries when its plan is invalid
    coordinator_history_messages: int = 10  # recent conversation messages the planner sees
    coordinator_preview_rows: int = 10      # rows of a result table shown to the answer-writing LLM
    coordinator_field_max_chars: int = 3000  # larger result fields (e.g. figures) are omitted for the LLM
    coordinator_recursion_limit: int = 25   # LangGraph steps per turn
    coordinator_max_datasets: int = 5       # tables kept per conversation; the oldest is dropped first

    # API auth (placeholder until real SSO): bearer token -> principal, as JSON in the env, e.g.
    # API_TOKENS='{"dev-admin-token": {"user_id": 1, "role": "admin", "name": "Admin"}}'
    api_tokens: dict[str, Principal] = Field(default_factory=dict)

    api_url: str = "http://localhost:8000"  # used by the Streamlit app
    ui_api_token: str = ""                  # bearer token the Streamlit app sends

    # DEBUG traces each turn: coordinator state per node, plans, subagent inputs/outputs, every LLM and tool call.
    # It logs prompts and fetched data, so keep it off in production.
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_max_chars: int = 2000  # DEBUG lines cut prompts, model output and payloads to this length

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    return Settings()
