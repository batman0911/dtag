"""Run the API: `uv run python main.py` (same as `uv run uvicorn api.main:app --app-dir src`)."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("api.main:app", app_dir="src", host="127.0.0.1", port=8000)
