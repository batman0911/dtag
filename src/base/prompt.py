"""Versioned prompt files: prompt/<agent>/<name>.v<N>.md, rendered with Jinja2."""

import re
from pathlib import Path

from jinja2 import Environment, StrictUndefined

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompt"


class PromptRegistry:
    def __init__(self, root: Path = PROMPT_DIR):
        self.root = root
        self.env = Environment(undefined=StrictUndefined, keep_trailing_newline=True)

    def latest_version(self, agent: str, name: str) -> int:
        pattern = re.compile(rf"^{re.escape(name)}\.v(\d+)\.md$")
        versions = [int(m.group(1)) for p in (self.root / agent).glob("*.md") if (m := pattern.match(p.name))]
        if not versions:
            raise FileNotFoundError(f"no prompt {agent}/{name}")
        return max(versions)

    def render(self, agent: str, name: str, version: int | None = None, **variables) -> str:
        version = version or self.latest_version(agent, name)
        text = (self.root / agent / f"{name}.v{version}.md").read_text()
        return self.env.from_string(text).render(**variables)
