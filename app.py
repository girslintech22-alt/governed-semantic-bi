"""Streamlit UI for Governed Agentic Semantic BI Platform."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import AgentResponse, DiskCache, GeminiClient, run_bi_agent
from engine import (
    build_plotly_figure,
    load_and_validate_semantic_yaml,
    load_csvs_to_sqlite,
)

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent


def _resolve_cache_dir() -> Path:
    """Use local cache/ when writable, otherwise fall back to OS temp directory."""
    preferred = ROOT_DIR / "cache"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "governed_bi_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _get_secret(key: str, default: str = "") -> str:
    """Read config from st.secrets first, falling back to environment / .env."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


CACHE_DIR = _resolve_cache_dir()
DB_PATH = CACHE_DIR / "app_bi.db"
CACHE_PATH = CACHE_DIR / "query_cache.json"
BUDGET_PATH = CACHE_DIR / "usage_stats.json"
DEFAULT_METRICS_PATH = ROOT_DIR / "metrics.yaml"

EXAMPLE_QUESTIONS = [
    "What is our net revenue?",
    "What is the average order value?",
    "Show net revenue by category",
    "Show monthly net revenue trend",
    "Which city has the highest net revenue?",
    "Compare order count and net revenue by customer segment",
]


def _get_session_db_path() -> Path:
    """Return a per-session SQLite path so concurrent users/reruns never collide."""
    if "db_path" not in st.session_state:
        st.session_state["db_path"] = CACHE_DIR / f"app_bi_{uuid.uuid4().hex[:12]}.db"
    return Path(st.session_state["db_path"])


def _init_session_state() -> None:
    db_path = _get_session_db_path()
    if "metrics_yaml" not in st.session_state:
        st.session_state["metrics_yaml"] = DEFAULT_METRICS_PATH.read_text(encoding="utf-8")

    if "dataset_meta" not in st.session_state:
        meta = load_csvs_to_sqlite(
            {
                "customers.csv": ROOT_DIR / "data" / "customers.csv",
                "orders.csv": ROOT_DIR / "data" / "orders.csv",
            },
            db_path,
        )
        st.session_state["dataset_meta"] = meta

    if "semantic_cfg" not in st.session_state or "semantic_hash" not in st.session_state:
        avail = set(st.session_state["dataset_meta"]["tables"].keys())
        cfg, c_hash = load_and_validate_semantic_yaml(
            st.session_state["metrics_yaml"], available_tables=avail
        )
        st.session_state["semantic_cfg"] = cfg
        st.session_state["semantic_hash"] = c_hash

    if "session_cache" not in st.session_state:
        st.session_state["session_cache"] = {}
    if "pinned_kpis" not in st.session_state:
        st.session_state["pinned_kpis"] = []
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "last_response" not in st.session_state:
        st.session_state["last_response"] = None
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = EXAMPLE_QUESTIONS[0]


def _format_kpi_value(resp: AgentResponse) -> tuple[str, str]:
    """Safely format a KPI label and value from an AgentResponse, handling empty/NULL/NaN."""
    if not resp.rows:
        return resp.metric_used or "KPI", "N/A (0 rows)"
    first_row = resp.rows[0]
    if not first_row:
        return resp.metric_used or "KPI", "N/A"
    # Prefer last column (usually the aggregated metric)
    col = list(first_row.keys())[-1]
    val = first_row[col]
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return col, "NULL / Div-by-0"
    if isinstance(val, (int, float)):
        return col, f"{val:,.2f}" if isinstance(val, float) else f"{val:,}"
    return col, str(val)


def main() -> None:
    st.set_page_config(page_title="Governed Semantic BI", layout="wide")
    _init_session_state()

    db_path = _get_session_db_path()
    api_key = _get_secret("GEMINI_API_KEY")
    model_name = _get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
    rpm_limit = int(_get_secret("GEMINI_RPM_LIMIT", "10") or "10")
    daily_budget = int(_get_secret("GEMINI_DAILY_BUDGET", "250") or "250")

    llm_client = GeminiClient(
        api_key=api_key,
        model=model_name,
        rpm_limit=rpm_limit,
        daily_budget=daily_budget,
        budget_file=BUDGET_PATH,
    )
    disk_cache = DiskCache(CACHE_PATH)

    # --- Sidebar ---
    with st.sidebar:
        st.title("Governed Semantic BI")
        st.caption(f"Tiered Agentic BI (SQLite + Semantic YAML + {model_name})")

        st.subheader("1. Data Source")
        uploaded_files = st.file_uploader(
            "Upload CSV files (max 5 MB each)",
            type=["csv"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Load Uploaded CSVs"):
            try:
                sources = {f.name: f.getvalue() for f in uploaded_files}
                meta = load_csvs_to_sqlite(sources, db_path)
                st.session_state["dataset_meta"] = meta
                st.session_state["session_cache"] = {}
                st.success(f"Loaded {len(sources)} table(s). Hash: {meta['dataset_hash']}")
            except Exception as exc:
                st.error(f"Upload error: {exc}")

        if st.button("Load Sample Data"):
            meta = load_csvs_to_sqlite(
                {
                    "customers.csv": ROOT_DIR / "data" / "customers.csv",
                    "orders.csv": ROOT_DIR / "data" / "orders.csv",
                },
                db_path,
            )
            st.session_state["dataset_meta"] = meta
            st.session_state["session_cache"] = {}
            st.success("Loaded sample customers.csv and orders.csv.")

        meta = st.session_state["dataset_meta"]
        with st.expander("Dataset Info", expanded=True):
            st.write(f"Dataset Hash: `{meta['dataset_hash']}`")
            for tbl, info in meta["tables"].items():
                st.write(f"**{tbl}** ({info['rows']} rows): `{', '.join(info['columns'])}`")

        st.subheader("2. Semantic Layer (YAML)")
        yaml_draft = st.text_area(
            "Edit metrics.yaml",
            value=st.session_state["metrics_yaml"],
            height=220,
        )
        if st.button("Validate & Apply YAML"):
            try:
                avail = set(meta["tables"].keys())
                cfg, c_hash = load_and_validate_semantic_yaml(yaml_draft, available_tables=avail)
                st.session_state["metrics_yaml"] = yaml_draft
                st.session_state["semantic_cfg"] = cfg
                st.session_state["semantic_hash"] = c_hash
                st.session_state["session_cache"] = {}
                st.success(f"YAML valid & applied. Hash: {c_hash}")
            except Exception as exc:
                st.error(f"YAML validation failed: {exc}")

        st.subheader("3. API Status & Daily Budget")
        has_key = bool(api_key and api_key != "your_gemini_api_key_here")
        budget = llm_client.get_budget_status()
        st.write(f"Gemini API Key: {'Configured' if has_key else 'Missing (Tier 0 & cache only)'}")
        st.write(
            f"Daily Calls: **{budget['daily_used']} / {budget['daily_budget']}** "
            f"(RPM cap: {budget['rpm_limit']})"
        )

    # --- Main Area ---
    st.header("Ask a Business Question")
    ex_cols = st.columns(3)
    for idx, ex in enumerate(EXAMPLE_QUESTIONS):
        if ex_cols[idx % 3].button(ex, key=f"ex_{idx}", use_container_width=True):
            st.session_state["question_input"] = ex

    question = st.text_input("Question", key="question_input")
    run_clicked = st.button("Run Governed Query", type="primary")

    if run_clicked and question.strip():
        d_hash = st.session_state["dataset_meta"]["dataset_hash"]
        c_hash = st.session_state["semantic_hash"]
        s_key = DiskCache.make_key(d_hash, question, c_hash)

        if s_key in st.session_state["session_cache"]:
            resp = st.session_state["session_cache"][s_key].model_copy(
                update={"cache_hit": True, "llm_calls": 0}
            )
        else:
            resp = run_bi_agent(
                question=question,
                db_path=db_path,
                dataset_hash=d_hash,
                semantic_config=st.session_state["semantic_cfg"],
                semantic_config_hash=c_hash,
                llm_client=llm_client,
                cache=disk_cache,
            )
            if resp.status == "ok":
                st.session_state["session_cache"][s_key] = resp

        st.session_state["last_response"] = resp
        st.session_state["history"].append(resp)

    resp: AgentResponse | None = st.session_state.get("last_response")
    if resp is not None:
        st.divider()
        if resp.status in ("needs_clarification", "unanswerable"):
            st.warning(f"**{resp.status.replace('_', ' ').title()}:** {resp.clarification}")
        elif resp.status == "error":
            st.error(f"**Execution Error:** {resp.error}")
        else:
            st.success(f"**Grounded Insight:** {resp.insight}")

            c1, c2 = st.columns([3, 1])
            with c1:
                st.caption(
                    f"Metric: `{resp.metric_used or 'custom'}` | "
                    f"LLM calls: `{resp.llm_calls}` | "
                    f"Template hit: `{resp.template_hit}` | "
                    f"Cache hit: `{resp.cache_hit}` | "
                    f"Latency: `{resp.total_latency_ms} ms`"
                )
            with c2:
                if st.button("Pin KPI Card"):
                    label, val_str = _format_kpi_value(resp)
                    st.session_state["pinned_kpis"].append(
                        {"question": resp.question, "label": label, "value": val_str}
                    )

            if resp.sql:
                with st.expander("Final Governed SQL", expanded=True):
                    st.code(resp.sql, language="sql")

            df = pd.DataFrame(resp.rows)
            fig = build_plotly_figure(df, resp.chart_spec)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df, use_container_width=True)

        if resp.trace:
            st.subheader("Execution Trace")
            trace_rows = [
                {
                    "Attempt": t.attempt,
                    "Tier": t.tier,
                    "Status": t.status,
                    "SQL": t.sql or "",
                    "Error / Observation": t.observation,
                    "Latency (ms)": t.latency_ms,
                    "LLM Calls": t.llm_calls,
                }
                for t in resp.trace
            ]
            st.dataframe(pd.DataFrame(trace_rows), use_container_width=True)

    # --- Pinned KPI Cards ---
    if st.session_state["pinned_kpis"]:
        st.divider()
        st.subheader("Pinned KPI Cards")
        grid = st.columns(2)
        for idx, card in enumerate(st.session_state["pinned_kpis"]):
            with grid[idx % 2]:
                st.metric(label=f"{card['label']} ({card['question'][:40]})", value=card["value"])

    # --- Observability Panel ---
    st.divider()
    st.subheader("Observability Panel")
    hist: list[AgentResponse] = st.session_state["history"]
    total_q = len(hist)
    successes = sum(1 for r in hist if r.status == "ok")
    failures = sum(1 for r in hist if r.status == "error")
    corrections = sum(r.correction_count for r in hist)
    total_llm = sum(r.llm_calls for r in hist)
    cache_hits = sum(1 for r in hist if r.cache_hit)
    template_hits = sum(1 for r in hist if r.template_hit)
    avg_agent_ms = round(sum(r.total_latency_ms for r in hist) / total_q, 2) if total_q else 0.0
    sql_latencies = [t.latency_ms for r in hist for t in r.trace if t.sql]
    avg_sql_ms = round(sum(sql_latencies) / len(sql_latencies), 2) if sql_latencies else 0.0

    m_cols = st.columns(5)
    m_cols[0].metric("Questions", total_q)
    m_cols[1].metric("Success / Fail", f"{successes} / {failures}")
    m_cols[2].metric("LLM Calls (Corr.)", f"{total_llm} ({corrections})")
    m_cols[3].metric("Cache / Template", f"{cache_hits} / {template_hits}")
    m_cols[4].metric("Avg Agent / SQL ms", f"{avg_agent_ms} / {avg_sql_ms}")


if __name__ == "__main__":
    main()
