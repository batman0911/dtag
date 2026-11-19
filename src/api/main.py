"""ASGI entrypoint: `uv run uvicorn api.main:app --app-dir src`."""

from api.app import create_app
from api.runtime import build_runtime
from base.trace import configure_logging
from config import get_settings

settings = get_settings()
configure_logging(settings.log_level)

app = create_app(lambda: build_runtime(settings))
