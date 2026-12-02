"""Streamlit chat UI over the dtag API.

Run: `PYTHONPATH=src uv run streamlit run ui/app.py` (the API must be running).
The UI only talks HTTP to the API; it renders each agent run by what its output contains:
a table (`rows`), an analysis (`findings`), charts (the Plotly `figures` the API draws from their specs)
or a dashboard, shown as a card in the chat that opens the dashboard in a canvas on the right.
"""

from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import get_settings

REQUEST_TIMEOUT_S = 300.0
STATUS_ICON = {"ok": "✅", "refused": "⛔", "error": "❌"}
CHAT_CANVAS_RATIO = (2, 3)   # column widths when the canvas is open
CANVAS_HEIGHT_PX = 820       # the canvas scrolls on its own, beside the chat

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


# ---------------------------------------------------------------------------
# Chat: one message per turn, each agent run rendered by what it produced
# ---------------------------------------------------------------------------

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
            chart = f" (chart {f['chart']})" if f.get("chart") else ""
            st.markdown(f"- **{f['statement']}**{chart}  \n  <small>{f['evidence']}</small>", unsafe_allow_html=True)
        for c in out.get("caveats") or []:
            st.caption(f"⚠️ {c}")


def render_dashboard_card(dashboard: dict[str, Any], key: str) -> None:
    """A compact card in the chat; the dashboard itself opens in the canvas."""
    with st.container(border=True):
        st.markdown(f"**📊 {dashboard['title'] or 'Dashboard'}**")
        st.caption(f"{len(dashboard['kpis'])} KPI · {len(dashboard['charts'])} charts · "
                   f"{len(dashboard['insights'])} insights")
        is_open = st.session_state.canvas == key
        if st.button("Đang mở trong canvas" if is_open else "Mở dashboard ↗", key=f"open-{key}",
                     disabled=is_open, type="primary"):
            st.session_state.canvas = key
            st.rerun()


def render_problems(runs: list[dict[str, Any]], stages: list[list[dict[str, Any]]]) -> None:
    """Say what did not work, so a missing table / chart / dashboard is never silent: failed or refused runs, and
    planned steps that did not run because the turn stopped early."""
    ran = {(r["stage"], r["agent"]) for r in runs}
    lines = [f"**{r['agent']}** {r['status']}: {r.get('message') or 'no details'}" for r in runs if r["status"] != "ok"]
    lines += [f"**{s['agent']}** did not run (an earlier step failed)"
              for i, stage in enumerate(stages) for s in stage if (i, s["agent"]) not in ran]
    if lines:
        st.warning("\n".join(f"- {line}" for line in lines), icon="⚠️")


def render_runs(runs: list[dict[str, Any]], turn_index: int, stages: list[list[dict[str, Any]]]) -> None:
    render_problems(runs, stages)
    # A dashboard composes the turn's charts and analysis: show them once, in the canvas, not also in the chat.
    composed = any(run.get("dashboard") for run in runs)
    for run_index, run in enumerate(runs):
        out = run.get("output") or {}
        if run.get("dashboard"):
            render_dashboard_card(run["dashboard"], dashboard_key(turn_index, run_index))
            continue
        if not composed:
            for n, figure in enumerate(run.get("figures") or [], start=1):
                if figure:
                    st.plotly_chart(go.Figure(figure), width="stretch", key=f"chart-{turn_index}-{run_index}-{n}")
        if out.get("rows"):
            render_table(out)
        if out.get("findings") and not composed:
            render_analysis(out)
    if runs:
        with st.expander("Agent steps"):
            st.dataframe(pd.DataFrame([{
                "stage": r["stage"] + 1, "agent": r["agent"], "status": f"{STATUS_ICON.get(r['status'], '')} {r['status']}",
                "ms": r["duration_ms"], "message": r.get("message") or "", "request": r["request"],
            } for r in runs]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Canvas: the open dashboard, on the right of the chat
# ---------------------------------------------------------------------------

def dashboard_key(turn_index: int, run_index: int) -> str:
    return f"{turn_index}:{run_index}"


def find_dashboard(key: str | None) -> dict[str, Any] | None:
    if key is None:
        return None
    turn_index, run_index = (int(i) for i in key.split(":"))
    try:
        return st.session_state.turns[turn_index]["runs"][run_index]["dashboard"]
    except (IndexError, KeyError):
        return None


def format_value(value: float | None, unit: str | None) -> str:
    if value is None:
        return "—"
    text = f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{text} {unit}" if unit else text


def render_kpis(kpis: list[dict[str, Any]]) -> None:
    for col, kpi in zip(st.columns(len(kpis)), kpis):
        delta = f"{kpi['delta_pct']:+.1f}%" if kpi.get("delta_pct") is not None else None
        help_text = (f"Kỳ gần nhất: {kpi['period']} · kỳ trước: {format_value(kpi.get('previous'), kpi.get('unit'))}"
                     if kpi.get("period") else None)
        col.metric(kpi["label"], format_value(kpi.get("value"), kpi.get("unit")), delta=delta, help=help_text,
                   border=True)


def render_charts(charts: list[dict[str, Any]]) -> None:
    """Full-width charts on their own row; consecutive half-width charts side by side, two per row."""
    row: list[int] = []  # indexes of the pending half-width charts
    for i in [*range(len(charts)), None]:  # None flushes the last pending half
        if i is not None and charts[i]["width"] == "half":
            row.append(i)
            if len(row) < 2:
                continue
        for col, j in zip(st.columns(2) if row else [], row):
            col.plotly_chart(go.Figure(charts[j]["figure"]), width="stretch", key=f"canvas-chart-{j}")
        row = []
        if i is not None and charts[i]["width"] == "full":
            st.plotly_chart(go.Figure(charts[i]["figure"]), width="stretch", key=f"canvas-chart-{i}")


def render_canvas(dashboard: dict[str, Any]) -> None:
    with st.container(height=CANVAS_HEIGHT_PX, border=True):
        title_col, close_col = st.columns([6, 1], vertical_alignment="center")
        title_col.subheader(dashboard["title"] or "Dashboard")
        if close_col.button("✕", key="close-canvas", help="Đóng canvas"):
            st.session_state.canvas = None
            st.rerun()
        if dashboard["summary"]:
            st.markdown(dashboard["summary"])
        if dashboard["kpis"]:
            render_kpis(dashboard["kpis"])
        render_charts(dashboard["charts"])
        if dashboard["insights"]:
            st.markdown("#### Insights")
            for i in dashboard["insights"]:
                st.markdown(f"- **{i['statement']}**  \n  <small>{i['evidence']}</small>", unsafe_allow_html=True)
        for c in dashboard["caveats"]:
            st.caption(f"⚠️ {c}")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

if "turns" not in st.session_state:
    st.session_state.turns = []
    st.session_state.thread_id = None
    st.session_state.canvas = None  # key of the open dashboard (turn:run), or None

with st.sidebar:
    st.header("dtag")
    api_url = st.text_input("API URL", settings.api_url)
    token = st.text_input("API token", settings.ui_api_token, type="password")
    if st.button("New conversation", width="stretch"):
        st.session_state.turns = []
        st.session_state.thread_id = None
        st.session_state.canvas = None
        st.rerun()
    if st.session_state.thread_id:
        st.caption(f"Thread: `{st.session_state.thread_id}`")

open_dashboard = find_dashboard(st.session_state.canvas)
if open_dashboard is not None:
    chat_area, canvas_area = st.columns(CHAT_CANVAS_RATIO, gap="medium")
    with canvas_area:
        render_canvas(open_dashboard)
else:
    chat_area = st.container()

with chat_area:
    st.title("📊 Data assistant")
    for index, turn in enumerate(st.session_state.turns):
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            render_runs(turn.get("runs") or [], index, turn.get("stages") or [])

if question := st.chat_input("Ask about your data, e.g. 'Tạo dashboard doanh thu năm nay theo tháng và khu vực'"):
    st.session_state.turns.append({"role": "user", "content": question})
    with chat_area:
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
                st.session_state.turns.append({"role": "assistant", "content": data["answer"], "runs": data["runs"],
                                               "stages": data["stages"]})
                # A new dashboard opens in the canvas right away; older ones reopen from their card.
                turn_index = len(st.session_state.turns) - 1
                new = [i for i, r in enumerate(data["runs"]) if r.get("dashboard")]
                if new:
                    st.session_state.canvas = dashboard_key(turn_index, new[-1])
                st.rerun()
