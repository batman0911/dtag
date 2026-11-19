from dataclasses import dataclass, field
from pathlib import Path

import yaml

from base.metadata import SchemaMetadata

@dataclass(frozen=True)
class Metric:
    name: str
    description: str
    sql: str
    tables: tuple[str, ...]


@dataclass(frozen=True)
class RolePolicy:
    name: str
    tables: dict[str, list[str]]
    deny_columns: frozenset[str]
    scope_filters: dict[str, str]


@dataclass
class Policy:
    max_rows: int
    max_joins: int
    max_in_values: int
    time_grains: list[str]
    metrics: dict[str, Metric]
    roles: dict[str, RolePolicy] = field(default_factory=dict)

    def role(self, name: str) -> RolePolicy | None:
        return self.roles.get(name)

    def allowed_columns(self, role: str, table: str, meta: SchemaMetadata) -> list[str]:
        """Columns of `table` the role may reference (allow-list minus deny-list)."""
        rp = self.roles.get(role)
        if rp is None or table not in rp.tables or table not in meta.tables:
            return []
        cols = list(meta.tables[table]) if "*" in rp.tables[table] else [
            c for c in rp.tables[table] if c in meta.tables[table]]
        return [c for c in cols if f"{table}.{c}" not in rp.deny_columns]

    def allowed_metrics(self, role: str) -> list[Metric]:
        rp = self.roles.get(role)
        if rp is None:
            return []
        return [m for m in self.metrics.values() if all(t in rp.tables for t in m.tables)]


def parse_policy(raw: dict) -> Policy:
    metrics = {k: Metric(k, v["description"], v["sql"], tuple(v["tables"])) for k, v in raw["metrics"].items()}
    roles = {
        k: RolePolicy(k, v["tables"], frozenset(v.get("deny_columns", [])), v.get("scope_filters", {}))
        for k, v in raw["roles"].items()
    }
    lim = raw["limits"]
    return Policy(lim["max_rows"], lim["max_joins"], lim["max_in_values"], raw["time_grains"], metrics, roles)


def load_policy(path: Path) -> Policy:
    """Read the policy file once at startup (composition root)."""
    if not path.exists():
        raise FileNotFoundError(f"policy file not found: {path} (set POLICY_PATH)")
    return parse_policy(yaml.safe_load(path.read_text()))
