from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    """The authenticated caller. Built server-side only; never from LLM output or request bodies."""

    user_id: int
    role: str  # 'admin' | 'rep'
    name: str = ""
    region: str | None = None


# Used by server code for internal lookups (e.g. resolving users). Never exposed to agents.
SYSTEM = Principal(user_id=0, role="admin", name="system")
