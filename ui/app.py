"""Streamlit chat UI over the dtag API.

Run: `PYTHONPATH=src uv run streamlit run ui/app.py` (the API must be running).
The UI only talks HTTP to the API; it renders each agent run by what its output contains:
a table (`rows`), an analysis (`findings`) or a chart (the Plotly `figure` the API draws from its spec).
"""

from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import get_settings

REQUEST_TIMEOUT_S = 300.0
STATUS_ICON = {"ok": "✅", "refused": "⛔", "error": "❌"}

settings = get_settings()
st.set_page_config(page_title="dtag", page_icon="📊", layout="wide")


def ask(api_url: str, token: str, question: str, thread_id: str | None) -> dict[str, Any]:
    response = httpx.post(f"{api_url.rstrip('/')}/chat", json={"question": question, "thread_id": thread_id},
                          headers={"Authorization": f"Bearer {token}"}, timeout=REQUEST_TIMEOUT_S)
    if response.status_code != 200:
        detail = response.json().get("detail", response.text) if response.headers.get(
            "content-type", "").startswith("application/json") else response.text
        raise RuntimeError(f"{response.status_code}: {detail}")
    return response.json()


def render_table(out: dict[str, Any]) -> None:
    st.dataframe(pd.DataFrame(out["rows"], columns=out.get("columns") or None), width="stretch", hide_index=True)
    caption = f"{len(out['rows'])} rows" + (" (truncated by the row limit)" if out.get("truncated") else "")
    st.caption(caption)
    if out.get("sql"):
        with st.expander("SQL"):
            st.code(out["sql"], language="sql")


def render_analysis(out: dict[str, Any]) -> None:
    with st.expander("Analysis details", expanded=False):
        for f in out["findings"]:
            st.markdown(f"- **{f['statement']}**  \n  <small>{f['evidence']}</small>", unsafe_allow_html=True)
        for c in out.get("caveats") or []:
            st.caption(f"⚠️ {c}")


def render_runs(runs: list[dict[str, Any]]) -> None:
    for run in runs:
        out = run.get("output") or {}
        if run.get("figure"):
            st.plotly_chart(go.Figure(run["figure"]), width="stretch")
        if out.get("rows"):
            render_table(out)
        if out.get("findings"):
            render_analysis(out)
    if runs:
        with st.expander("Agent steps"):
            st.dataframe(pd.DataFrame([{
                "stage": r["stage"] + 1, "agent": r["agent"], "status": f"{STATUS_ICON.get(r['status'], '')} {r['status']}",
                "ms": r["duration_ms"], "message": r.get("message") or "", "request": r["request"],
            } for r in runs]), width="stretch", hide_index=True)


if "turns" not in st.session_state:
    st.session_state.turns = []
    st.session_state.thread_id = None

with st.sidebar:
    st.header("dtag")
    api_url = st.text_input("API URL", settings.api_url)
    token = st.text_input("API token", settings.ui_api_token, type="password")
    if st.button("New conversation", width="stretch"):
        st.session_state.turns = []
        st.session_state.thread_id = None
        st.rerun()
    if st.session_state.thread_id:
        st.caption(f"Thread: `{st.session_state.thread_id}`")

st.title("📊 Data assistant")

for turn in st.session_state.turns:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        render_runs(turn.get("runs") or [])

if question := st.chat_input("Ask about your data, e.g. 'Doanh thu theo tháng năm nay, vẽ biểu đồ'"):
    st.session_state.turns.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                data = ask(api_url, token, question, st.session_state.thread_id)
        except (httpx.HTTPError, RuntimeError) as e:
            st.error(f"Request failed: {e}")
        else:
            st.session_state.thread_id = data["thread_id"]
            st.session_state.turns.append({"role": "assistant", "content": data["answer"], "runs": data["runs"]})
            st.rerun()
