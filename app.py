"""Streamlit UI for Governed Agentic Semantic BI Platform."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import (
    DEFAULT_MODEL,
    AgentResponse,
    DiskCache,
    GeminiClient,
    RateLimitExceededError,
    is_overview_question,
    run_bi_agent,
)
from engine import (
    build_plotly_figure,
    check_metric_schema_compatibility,
    cleanup_stale_session_dbs,
    generate_example_questions,
    humanize_label,
    load_and_validate_semantic_yaml,
    load_csvs_to_sqlite,
    match_tier0_metric,
    resolve_writable_cache_dir,
)
from observability import LangfuseTracer

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
GITHUB_REPO_URL = "https://github.com/girslintech22-alt/governed-semantic-bi"
CI_BADGE_URL = f"{GITHUB_REPO_URL}/actions/workflows/tests.yml/badge.svg"


def _resolve_cache_dir() -> Path:
    """Use local cache/ when writable, otherwise fall back to OS temp directory."""
    return resolve_writable_cache_dir(ROOT_DIR / "cache")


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


def _get_session_db_path() -> Path:
    """Return a per-session SQLite path so concurrent users/reruns never collide."""
    if "db_path" not in st.session_state:
        st.session_state["db_path"] = CACHE_DIR / f"app_bi_{uuid.uuid4().hex[:12]}.db"
    return Path(st.session_state["db_path"])


def _init_session_state() -> None:
    db_path = _get_session_db_path()
    cleanup_stale_session_dbs(CACHE_DIR, keep_path=db_path)
    if "metrics_yaml" not in st.session_state:
        st.session_state["metrics_yaml"] = DEFAULT_METRICS_PATH.read_text(encoding="utf-8")

    if "dataset_meta" not in st.session_state or not db_path.exists():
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
        examples = generate_example_questions(
            st.session_state.get("semantic_cfg"),
            st.session_state["dataset_meta"],
        )
        st.session_state["question_input"] = examples[0] if examples else ""


def _format_kpi_value(resp: AgentResponse) -> tuple[str, str]:
    """Safely format a KPI label and value from an AgentResponse, handling empty/NULL/NaN."""
    if not resp.rows:
        return humanize_label(resp.metric_used or "KPI"), "N/A (0 rows)"
    first_row = resp.rows[0]
    if not first_row:
        return humanize_label(resp.metric_used or "KPI"), "N/A"
    col = list(first_row.keys())[-1]
    val = first_row[col]
    label = humanize_label(col)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return label, "NULL / Div-by-0"
    if isinstance(val, (int, float)):
        is_currency = any(k in col.lower() for k in ("revenue", "amount", "aov", "discount", "sales"))
        formatted = f"{val:,.2f}" if isinstance(val, float) else f"{val:,}"
        return label, (f"${formatted}" if is_currency else formatted)
    return label, str(val)


def _format_display_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Humanize column names and format numeric/currency columns for display."""
    if df.empty:
        return df
    out = df.copy()
    rename_map = {col: humanize_label(str(col)) for col in out.columns}
    for orig_col in df.columns:
        if pd.api.types.is_numeric_dtype(out[orig_col]):
            col_l = str(orig_col).lower()
            is_currency = any(k in col_l for k in ("revenue", "amount", "aov", "discount", "sales"))
            if pd.api.types.is_float_dtype(out[orig_col]):
                out[orig_col] = out[orig_col].map(
                    lambda v: (f"${v:,.2f}" if is_currency else f"{v:,.2f}") if pd.notna(v) else "NULL"
                )
            elif not col_l.endswith("_id") and col_l != "order_id" and col_l != "customer_id":
                out[orig_col] = out[orig_col].map(
                    lambda v: (f"${v:,}" if is_currency else f"{v:,}") if pd.notna(v) else "NULL"
                )
    return out.rename(columns=rename_map)


def _answered_via(resp: AgentResponse) -> str:
    if resp.cache_hit:
        return "Cache"
    if resp.profile_hit:
        return "Dataset profile"
    if resp.template_hit:
        return "Template"
    return "Gemini"


def _execute_question(
    question: str,
    db_path: Path,
    llm_client: Any,
    disk_cache: DiskCache,
    degraded_reason: str | None,
) -> None:
    d_hash = st.session_state["dataset_meta"]["dataset_hash"]
    c_hash = st.session_state["semantic_hash"]
    s_key = DiskCache.make_key(d_hash, question, c_hash)

    with st.status("Running governed BI pipeline...", expanded=False) as status:
        status.write("1. **Plan:** Checking cache and Tier 0 semantic templates...")
        if s_key in st.session_state["session_cache"]:
            resp = st.session_state["session_cache"][s_key].model_copy(
                update={"cache_hit": True, "llm_calls": 0}
            )
            status.write("2. **Execute:** Served from session cache (0 LLM calls).")
            status.update(label="Completed via Cache", state="complete")
        else:
            is_tier0 = match_tier0_metric(question, st.session_state["semantic_cfg"]) is not None
            is_overview = is_overview_question(question)
            in_disk = disk_cache.get(DiskCache.make_key(d_hash, question, c_hash)) is not None

            if degraded_reason and not is_tier0 and not is_overview and not in_disk:
                resp = AgentResponse(
                    question=question,
                    status="needs_clarification",
                    clarification=(
                        f"LLM queries are currently unavailable ({degraded_reason}). "
                        "Try a Tier 0 metric question (e.g. 'What is our net revenue?') or a cached question."
                    ),
                )
                status.update(label="Degraded mode: LLM unavailable", state="complete")
            else:
                try:
                    tracer = LangfuseTracer(
                        public_key=_get_secret("LANGFUSE_PUBLIC_KEY"),
                        secret_key=_get_secret("LANGFUSE_SECRET_KEY"),
                        host=_get_secret("LANGFUSE_HOST") or _get_secret("LANGFUSE_BASE_URL"),
                    )
                    resp = run_bi_agent(
                        question=question,
                        db_path=db_path,
                        dataset_hash=d_hash,
                        semantic_config=st.session_state["semantic_cfg"],
                        semantic_config_hash=c_hash,
                        llm_client=llm_client,
                        cache=disk_cache,
                        tracer=tracer,
                    )
                    if resp.status == "ok":
                        st.session_state["session_cache"][s_key] = resp
                    for step in resp.trace:
                        status.write(
                            f"Attempt {step.attempt} ({step.tier}): {step.status} — {step.observation}"
                        )
                    status.update(
                        label=f"Completed via {_answered_via(resp)}",
                        state="complete" if resp.status != "error" else "error",
                    )
                except RateLimitExceededError:
                    resp = AgentResponse(
                        question=question,
                        status="needs_clarification",
                        clarification=(
                            "Daily or per-minute Gemini quota was reached. "
                            "Tier 0 template questions and cached questions remain available; quota resets daily."
                        ),
                    )
                    status.update(label="Quota reached (degraded mode)", state="complete")
                except Exception:
                    resp = AgentResponse(
                        question=question,
                        status="error",
                        error="Unable to complete this query right now. Please rephrase or try a Tier 0 question.",
                    )
                    status.update(label="Query could not be completed", state="error")

    st.session_state["last_response"] = resp
    st.session_state["history"].append(resp)


def main() -> None:
    st.set_page_config(page_title="Governed Semantic BI", layout="wide")
    st.markdown("<style>footer {visibility: hidden;}</style>", unsafe_allow_html=True)
    _init_session_state()

    db_path = _get_session_db_path()
    api_key = _get_secret("GEMINI_API_KEY")
    model_name = _get_secret("GEMINI_MODEL", DEFAULT_MODEL)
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

    has_key = bool(api_key and api_key != "your_gemini_api_key_here")
    budget = llm_client.get_budget_status()
    quota_exhausted = budget.get("daily_remaining", daily_budget - budget.get("daily_used", 0)) <= 0
    degraded_reason: str | None = None
    if not has_key:
        degraded_reason = "GEMINI_API_KEY is missing"
    elif quota_exhausted:
        degraded_reason = f"Daily Gemini budget ({budget['daily_budget']}) exhausted; resets at midnight UTC"

    meta = st.session_state["dataset_meta"]
    compat = check_metric_schema_compatibility(st.session_state["semantic_cfg"], meta)

    # --- Sidebar ---
    with st.sidebar:
        st.title("Governed Semantic BI")
        st.caption("Deterministic SQLite + Semantic YAML + Gemini")

        st.subheader("1. Data Source")
        uploaded_files = st.file_uploader(
            "Upload CSV files (max 5 MB each)",
            type=["csv"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Load Uploaded CSVs"):
            try:
                sources = {f.name: f.getvalue() for f in uploaded_files}
                new_meta = load_csvs_to_sqlite(sources, db_path)
                st.session_state["dataset_meta"] = new_meta
                st.session_state["session_cache"] = {}
                st.session_state["last_response"] = None
                st.success(f"Loaded {len(sources)} table(s). Hash: {new_meta['dataset_hash']}")
                st.rerun()
            except Exception:
                st.error("Could not load uploaded CSV(s). Ensure valid UTF-8 CSV files under 5 MB.")

        if st.button("Load Sample Data"):
            new_meta = load_csvs_to_sqlite(
                {
                    "customers.csv": ROOT_DIR / "data" / "customers.csv",
                    "orders.csv": ROOT_DIR / "data" / "orders.csv",
                },
                db_path,
            )
            st.session_state["dataset_meta"] = new_meta
            st.session_state["session_cache"] = {}
            st.session_state["last_response"] = None
            st.success("Loaded sample customers.csv and orders.csv.")

        meta = st.session_state["dataset_meta"]
        compat = check_metric_schema_compatibility(st.session_state["semantic_cfg"], meta)
        st.markdown("**Dataset Summary**")
        for tbl, info in meta["tables"].items():
            col_cnt = info.get("column_count", len(info["columns"]))
            st.caption(f"**{tbl}** — {info['rows']:,} rows, {col_cnt} cols")

        with st.expander("Data Profile & Columns", expanded=False):
            for tbl, info in meta["tables"].items():
                st.markdown(f"**{tbl}**")
                nulls = info.get("null_counts", {})
                dtypes = info.get("dtypes", {})
                prof_rows = [
                    {
                        "Column": c,
                        "Type": dtypes.get(c, "text"),
                        "Nulls": nulls.get(c, 0),
                    }
                    for c in info["columns"]
                ]
                st.dataframe(pd.DataFrame(prof_rows), use_container_width=True, hide_index=True)

        if compat["unavailable"]:
            unavail_txt = "; ".join(f"`{m}` ({why})" for m, why in compat["unavailable"].items())
            st.warning(f"Unavailable governed metrics for this dataset: {unavail_txt}")

        st.subheader("2. API Status & Budget")
        st.caption(f"Model: `{model_name}`")
        st.write(f"Key: {'Configured' if has_key else 'Missing (Tier 0 & cache only)'}")
        st.write(
            f"Daily Calls: **{budget['daily_used']} / {budget['daily_budget']}** "
            f"(RPM cap: {budget['rpm_limit']})"
        )

        st.divider()
        if st.button("Reset Session", use_container_width=True):
            st.session_state["session_cache"] = {}
            st.session_state["pinned_kpis"] = []
            st.session_state["history"] = []
            st.session_state["last_response"] = None
            st.success("Session cache, history, and pinned cards cleared.")
            st.rerun()

    # --- Header ---
    st.title("Governed Semantic BI")
    st.caption(
        f"Ask business questions backed by a governed semantic layer and read-only SQLite engine. "
        f"| Dataset Hash: `{meta['dataset_hash']}`"
    )

    tab_ask, tab_dash, tab_yaml, tab_mon = st.tabs(["Ask", "Dashboard", "Semantic Layer", "Monitoring"])

    # --- Tab 1: Ask ---
    with tab_ask:
        if degraded_reason:
            st.info(
                f"**Degraded Mode ({degraded_reason}):** LLM queries are unavailable, "
                "but Tier 0 governed templates and cached questions still work."
            )

        examples = generate_example_questions(st.session_state["semantic_cfg"], meta)
        if examples:
            ex_cols = st.columns(3)
            for idx, ex in enumerate(examples):
                if ex_cols[idx % 3].button(ex, key=f"ex_{idx}", use_container_width=True):
                    st.session_state["question_input"] = ex

        question = st.text_input("Question", key="question_input")
        if st.button("Run Governed Query", type="primary") and question.strip():
            _execute_question(question, db_path, llm_client, disk_cache, degraded_reason)

        resp: AgentResponse | None = st.session_state.get("last_response")
        if resp is not None:
            st.divider()
            if resp.status in ("needs_clarification", "unanswerable"):
                st.warning(f"**{resp.status.replace('_', ' ').title()}:** {resp.clarification}")
                if resp.status == "needs_clarification":
                    clar_reply = st.text_input(
                        "Add clarification to re-run",
                        key="clarification_reply",
                        placeholder="e.g., Use net revenue grouped by category",
                    )
                    if st.button("Submit Clarification") and clar_reply.strip():
                        combined = f"{resp.question} (Clarification: {clar_reply.strip()})"
                        _execute_question(combined, db_path, llm_client, disk_cache, degraded_reason)
                        st.rerun()
            elif resp.status == "error":
                st.error(
                    f"**Query could not be completed:** {resp.error or 'See Execution Trace for details.'}"
                )
            else:
                label, val_str = _format_kpi_value(resp)
                via = _answered_via(resp)
                is_governed = bool(
                    resp.metric_used and resp.metric_used in st.session_state["semantic_cfg"].metrics
                )
                metric_badge = (
                    f"`{resp.metric_used}` (governed)" if is_governed else f"`{resp.metric_used or 'custom'}`"
                )
                dim_badge = (
                    " | Dimensions: " + ", ".join(f"`{d}`" for d in resp.dimensions_used)
                    if resp.dimensions_used
                    else ""
                )

                if len(resp.rows) == 1 and not resp.profile_hit:
                    st.metric(label=label, value=val_str)
                st.success(f"**Grounded Insight:** {resp.insight}")

                st.caption(
                    f"Metric: {metric_badge}{dim_badge} | "
                    f"Answered via: **{via}** | "
                    f"Gemini calls: `{resp.llm_calls}` | "
                    f"Latency: `{resp.total_latency_ms} ms`"
                )

                act1, act2, _ = st.columns([1, 1, 3])
                with act1:
                    if st.button("Pin to Dashboard", use_container_width=True):
                        st.session_state["pinned_kpis"].append(
                            {
                                "question": resp.question,
                                "label": label,
                                "value": val_str,
                                "metric": resp.metric_used or "custom",
                            }
                        )
                        st.toast("Pinned to Dashboard")
                with act2:
                    raw_df = pd.DataFrame(resp.rows)
                    st.download_button(
                        "Download CSV",
                        data=raw_df.to_csv(index=False).encode("utf-8"),
                        file_name="query_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                fig = build_plotly_figure(raw_df, resp.chart_spec)
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True)
                st.dataframe(_format_display_dataframe(raw_df), use_container_width=True, hide_index=True)

                if resp.sql and not resp.profile_hit:
                    with st.expander("Final Governed SQL (copy from top-right)", expanded=False):
                        st.code(resp.sql, language="sql")

                with st.expander("Why this answer", expanded=False):
                    cfg = st.session_state["semantic_cfg"]
                    if resp.metric_used and resp.metric_used in cfg.metrics:
                        m_def = cfg.metrics[resp.metric_used]
                        st.markdown(f"**Metric `{resp.metric_used}`:** {m_def.description}")
                        if m_def.business_rules:
                            st.markdown("**Applied Business Rules:**")
                            for rule in m_def.business_rules:
                                st.markdown(f"- {rule}")
                    else:
                        st.markdown("**Custom SQL Query:** Validated against schema and safety rules.")
                    st.markdown(
                        "**Security Checks:** Deterministic (`mode=ro`, SQLite `set_authorizer`, "
                        "`SELECT`/`WITH`-only gate, `EXPLAIN QUERY PLAN`, `LIMIT 200`, `2.0s` timeout) | "
                        "Heuristic (declared-join check, `COUNT(DISTINCT)` double-counting check, truncated sample rows)."
                    )

            if resp.investigation_steps:
                with st.expander("Investigation Steps", expanded=False):
                    st.dataframe(
                        pd.DataFrame(resp.investigation_steps), use_container_width=True, hide_index=True
                    )

            if resp.trace:
                with st.expander("Execution Trace", expanded=False):
                    trace_rows = [
                        {
                            "Attempt": t.attempt,
                            "Tier": t.tier,
                            "Status": t.status,
                            "SQL": t.sql or "",
                            "Observation": t.observation,
                            "Latency (ms)": t.latency_ms,
                            "LLM Calls": t.llm_calls,
                        }
                        for t in resp.trace
                    ]
                    st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)

        # Query History (last 10)
        hist_list: list[AgentResponse] = st.session_state["history"]
        if hist_list:
            st.divider()
            st.subheader("Recent Query History")
            for idx, item in enumerate(reversed(hist_list[-10:])):
                via_lbl = _answered_via(item)
                h_col1, h_col2 = st.columns([4, 1])
                h_col1.caption(
                    f"**[{via_lbl}]** {item.question} (`{item.status}`, {item.total_latency_ms} ms)"
                )
                if h_col2.button("Re-run", key=f"hist_rerun_{idx}", use_container_width=True):
                    st.session_state["question_input"] = item.question
                    _execute_question(item.question, db_path, llm_client, disk_cache, degraded_reason)
                    st.rerun()

    # --- Tab 2: Dashboard ---
    with tab_dash:
        st.subheader("Pinned KPI Dashboard")
        if not st.session_state["pinned_kpis"]:
            st.info("No KPI cards pinned yet. Run a query in the **Ask** tab and click **Pin to Dashboard**.")
        else:
            grid = st.columns(2)
            for idx, card in enumerate(st.session_state["pinned_kpis"]):
                with grid[idx % 2]:
                    st.metric(
                        label=f"{card['label']} ({card.get('metric', 'custom')})",
                        value=card["value"],
                    )
                    st.caption(card["question"])

    # --- Tab 3: Semantic Layer ---
    with tab_yaml:
        st.subheader("Semantic Layer (`metrics.yaml`)")
        yaml_draft = st.text_area(
            "Edit governed metric definitions and business rules",
            value=st.session_state["metrics_yaml"],
            height=360,
        )
        if st.button("Validate & Apply YAML", type="primary"):
            try:
                avail = set(meta["tables"].keys())
                cfg, c_hash = load_and_validate_semantic_yaml(yaml_draft, available_tables=avail)
                st.session_state["metrics_yaml"] = yaml_draft
                st.session_state["semantic_cfg"] = cfg
                st.session_state["semantic_hash"] = c_hash
                st.session_state["session_cache"] = {}
                st.success(f"YAML validated and applied (Hash: `{c_hash}`).")
            except ValueError as exc:
                st.error(f"YAML validation error: {exc}")
            except Exception:
                st.error("Could not parse YAML. Please check indentation and syntax.")

    # --- Tab 4: Monitoring ---
    with tab_mon:
        st.subheader("Observability & Monitoring")
        hist: list[AgentResponse] = st.session_state["history"]
        if not hist:
            st.info(
                "No queries executed in this session yet. Run a question in the **Ask** tab to view metrics."
            )
        else:
            total_q = len(hist)
            successes = sum(1 for r in hist if r.status == "ok")
            failures = sum(1 for r in hist if r.status == "error")
            corrections = sum(r.correction_count for r in hist)
            total_llm = sum(r.llm_calls for r in hist)
            cache_hits = sum(1 for r in hist if r.cache_hit)
            template_hits = sum(1 for r in hist if r.template_hit)
            profile_hits = sum(1 for r in hist if r.profile_hit)
            avg_agent_ms = round(sum(r.total_latency_ms for r in hist) / total_q, 2)
            sql_latencies = [t.latency_ms for r in hist for t in r.trace if t.sql]
            avg_sql_ms = round(sum(sql_latencies) / len(sql_latencies), 2) if sql_latencies else 0.0

            m_cols = st.columns(5)
            m_cols[0].metric("Questions", total_q)
            m_cols[1].metric("Success / Fail", f"{successes} / {failures}")
            m_cols[2].metric("LLM Calls (Corr.)", f"{total_llm} ({corrections})")
            m_cols[3].metric("Cache / Templ. / Prof.", f"{cache_hits} / {template_hits} / {profile_hits}")
            m_cols[4].metric("Avg Agent / SQL ms", f"{avg_agent_ms} / {avg_sql_ms}")

        lf_enabled = bool(_get_secret("LANGFUSE_PUBLIC_KEY") and _get_secret("LANGFUSE_SECRET_KEY"))
        st.caption(
            f"Observability (Langfuse): **{'Enabled (redacted)' if lf_enabled else 'Disabled (no keys)'}** | "
            "Offline Replay Baseline: **34/34 deterministic fixture suite** (see `docs/EVAL.md`)"
        )

    # --- Custom Footer ---
    st.divider()
    st.markdown(
        f"[GitHub Repository]({GITHUB_REPO_URL}) · "
        f"[![Tests]({CI_BADGE_URL})]({GITHUB_REPO_URL}/actions/workflows/tests.yml) · "
        "Offline replay: 34/34 deterministic suite (SQLGlot AST + SQLite read-only) · "
        "*Privacy: schema, up to 2 truncated sample rows, and your question are sent to Gemini on Tier 1 queries.*",
    )


if __name__ == "__main__":
    main()
