"""What the coordinator remembers across a conversation, and what it may hand to a subagent.

`ConversationContext` holds the facts of one conversation (thread) that persist across its turns. The
coordinator owns it and is its only writer; values come from the system (e.g. tables subagents fetched)
and, later, from the user. The planner sees only `describe()` (short summaries, never bulk data).

Items are kept by short, stable ids (`ds1`, `ds2`, ...). An agent declares in its own spec which context
items it consumes (`ContextInput`); the planner then fills `Step.refs` (input name -> item id) when the user
refers to an older item. An input without a ref gets the latest item of its kind.

Subagents never see coordinator state. For each run the coordinator builds a `TaskContext` and copies into
the subagent's input model ONLY the fields that model declares, by name, from this fixed vocabulary:

    question    the coordinator-written, self-contained request for that agent
    principal   the authenticated caller
    columns, rows, truncated   the item bound to the agent's `dataset` context input (if declared)
    analysis    the latest analysis of THIS plan's earlier stages, made from that same dataset (`analysis` input),
                with the charts it drew

A subagent asks for a value by declaring a field with that name; it cannot receive anything else.

Datasets are conversation items (kept across turns, referable by id). An analysis is a *result*: it exists only
within the plan that produced it, is never referenced by id, and reaches a later step only when that step declares
an `analysis` input. This is how a composing agent (e.g. a dashboard) builds on the work of another agent without
calling it: the coordinator runs it first and copies its typed result in.

To add a conversation-wide fact: declare a typed field on `ConversationContext`, summarise it in
`describe()` if the planner should know it, add it to `TaskContext` if subagents may request it, and write
it in exactly one place in the coordinator.

Output conventions the coordinator recognises by field name:

    columns + rows   publishes a dataset for later stages (`dataset_from`)
    summary + findings   an analysis, passed to later `analysis` inputs (`analysis_from`)
    reply            a final, user-facing reply sent as the answer as-is (`reply_from`)
    charts           chart specs (made with `tool.chart`), drawn from the dataset the run was given only where
                     they are shown (`chart_specs_from`); figures and their copy of the data never enter the state
    charts + kpis    a dashboard: KPI cards and its charts, shown as one page (`dashboard_from`)
"""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from security.principal import Principal
from util.chart import ChartSpec

DATASET_FIELDS = ("columns", "rows", "truncated")
REPLY_FIELD = "reply"
CHARTS_FIELD = "charts"
DASHBOARD_FIELDS = (CHARTS_FIELD, "kpis")
ANALYSIS_FIELDS = ("summary", "findings")

ContextKind = Literal["dataset", "analysis"]
STORED_KINDS: tuple[ContextKind, ...] = ("dataset",)  # kept in the conversation; the others are results of a plan


@dataclass(frozen=True)
class ContextInput:
    """A conversation-context item an agent consumes, declared in the agent's own spec.

    `name` is the key the planner uses in `Step.refs`; `description` tells the planner what the item is for.
    A `dataset` input is copied into the agent's `columns` / `rows` / `truncated` fields; an `analysis` input
    into its `analysis` field.
    """
    name: str
    kind: ContextKind
    description: str
    required: bool = True


class Finding(BaseModel):
    statement: str = Field(description="One insight, in plain language.")
    evidence: str = Field(description="The exact figures backing it and where they came from.")
    chart: int | None = Field(None, description="Number of the chart that shows it, if one was drawn.")


class AnalysisItem(BaseModel):
    """An analysis made by an earlier step of the plan, as a later step receives it."""
    summary: str
    findings: list[Finding] = []
    caveats: list[str] = []
    charts: list[ChartSpec] = []  # validated on the same dataset; a finding's `chart` is a number in this list


class Dataset(BaseModel):
    """A table produced by one subagent (e.g. a database fetch) and consumed by later ones."""
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool = False
    source: str = ""  # the request that fetched it; shown to the planner, never passed to subagents

    def describe(self) -> str:
        truncated = " (truncated)" if self.truncated else ""
        return f"fetched for: {self.source}; columns: {', '.join(self.columns)}; {len(self.rows)} rows{truncated}"


class ConversationContext(BaseModel):
    """Facts that persist across the turns of one conversation. Written by the coordinator only."""
    model_config = ConfigDict(extra="forbid")  # a misspelt field must fail loudly, not vanish
    datasets: dict[str, Dataset] = {}  # by id, oldest first (system-written)
    dataset_seq: int = 0  # last id number handed out; ids are never reused, even after eviction

    @property
    def latest_dataset_id(self) -> str | None:
        latest = f"ds{self.dataset_seq}"
        return latest if latest in self.datasets else None

    def dataset(self, dataset_id: str | None = None) -> Dataset | None:
        """The dataset with `dataset_id`, or the latest one when no id is given."""
        return self.datasets.get(dataset_id or self.latest_dataset_id or "")

    def with_dataset(self, dataset: Dataset, max_kept: int) -> "ConversationContext":
        """A copy with `dataset` added as the latest, keeping only the `max_kept` most recent ones."""
        seq = self.dataset_seq + 1
        kept = list({**self.datasets, f"ds{seq}": dataset}.items())[-max_kept:]
        return ConversationContext(datasets=dict(kept), dataset_seq=seq)

    def items(self, kind: ContextKind) -> dict[str, Dataset]:
        """All items of `kind`, by id, oldest first (none for result kinds, which are not kept)."""
        return self.datasets if kind == "dataset" else {}

    def resolve(self, kind: ContextKind, item_id: str | None) -> Dataset | None:
        """The item `item_id` of `kind`, or the latest item of that kind when no id is given."""
        return self.dataset(item_id) if kind == "dataset" else None

    def describe(self) -> list[str]:
        """Compact summary lines for the planner prompt; never bulk data."""
        latest = self.latest_dataset_id
        return [f"dataset `{ds_id}`{' (latest)' if ds_id == latest else ''}: {ds.describe()}"
                for ds_id, ds in self.datasets.items()]


class TaskContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    principal: Principal
    dataset: Dataset | None = None  # selected by the coordinator for this step
    analysis: AnalysisItem | None = None  # result of an earlier stage of this plan, on the same dataset

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {"question": self.question, "principal": self.principal}
        if self.dataset is not None:
            out.update(columns=self.dataset.columns, rows=self.dataset.rows, truncated=self.dataset.truncated)
        if self.analysis is not None:
            out["analysis"] = self.analysis
        return out

    def input_for(self, input_model: type[BaseModel]) -> BaseModel:
        """Build `input_model` from the declared fields only. Raises ValidationError if one is missing."""
        values = self.values()
        return input_model.model_validate({k: values[k] for k in input_model.model_fields if k in values})


def dataset_from(output: dict[str, Any]) -> Dataset | None:
    """A successful output that carries `columns` + `rows` publishes a dataset for later stages."""
    if output.get("status") != "ok" or not all(k in output for k in ("columns", "rows")):
        return None
    try:
        return Dataset.model_validate({k: output[k] for k in DATASET_FIELDS if k in output})
    except ValidationError:
        return None


def analysis_from(output: dict[str, Any]) -> AnalysisItem | None:
    """A successful output with `summary` + `findings` is an analysis a later `analysis` input can take."""
    if output.get("status") != "ok" or not all(k in output for k in ANALYSIS_FIELDS):
        return None
    try:
        return AnalysisItem.model_validate({k: output[k] for k in (*ANALYSIS_FIELDS, "caveats", CHARTS_FIELD)
                                            if k in output})
    except ValidationError:
        return None


def reply_from(output: dict[str, Any]) -> str | None:
    """A successful output with a non-empty `reply` is the final answer to the user."""
    reply = output.get(REPLY_FIELD)
    return reply if output.get("status") == "ok" and isinstance(reply, str) and reply.strip() else None


def chart_specs_from(output: dict[str, Any]) -> list[dict[str, Any]]:
    """The chart specs of a successful output, drawn where results are shown, from the run's dataset."""
    charts = output.get(CHARTS_FIELD)
    if output.get("status") != "ok" or not isinstance(charts, list):
        return []
    return [c for c in charts if isinstance(c, dict)]


def dashboard_from(output: dict[str, Any]) -> dict[str, Any] | None:
    """A successful output with `charts` + `kpis` is a dashboard, drawn where results are shown, from the run's dataset."""
    if output.get("status") != "ok" or not all(isinstance(output.get(k), list) for k in DASHBOARD_FIELDS):
        return None
    return output


def missing_fields(error: ValidationError) -> list[str]:
    return [".".join(str(p) for p in e["loc"]) for e in error.errors() if e["type"] == "missing"]
