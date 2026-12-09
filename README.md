# Governed Agentic Semantic BI Platform

[![Tests](https://github.com/girslintech22-alt/governed-semantic-bi/actions/workflows/tests.yml/badge.svg)](https://github.com/girslintech22-alt/governed-semantic-bi/actions/workflows/tests.yml)

A governed natural-language Business Intelligence platform combining a deterministic SQLite execution engine, a YAML semantic layer (`metrics.yaml`), a tiered agentic loop (`PLAN -> EXECUTE -> OBSERVE -> CORRECT -> RESPOND`) powered by Gemini (`gemini-3.5-flash-lite` default, configurable via `GEMINI_MODEL`), a Streamlit UI (`app.py`), and an MCP server (`mcp_server.py`).

## Architecture

```mermaid
flowchart TD
    U["User / MCP Client"] --> UI["Streamlit UI (app.py)"]
    U --> MCP["MCP Server (mcp_server.py, stdio)"]
    UI --> Cache["Session & Disk Cache"]
    Cache -->|Hit| UI
    Cache -->|Miss| T0["Tier 0: Semantic Template Match"]
    T0 -->|Match| Eng["Deterministic Engine (engine.py)"]
    T0 -->|No Match| T1["Tier 1: Gemini 3.5 Flash-Lite Planner"]
    T1 --> Eng
    Eng -->|SQLite Error / Safety Reject| Corr["Observe & Correct (up to 3 attempts)"]
    Corr --> T1
    Eng -->|Rows + Chart Spec + Grounded Insight| Cache
    MCP --> Eng
    YAML["Semantic Layer (metrics.yaml)"] --> T0
    YAML --> T1
    YAML --> Eng
```

## Agentic Loop

1. **Cache Lookup:** Checks session state and `DiskCache` keyed by `(dataset_hash, normalized_question, semantic_config_hash)`. Any CSV reload or `metrics.yaml` edit invalidates stale entries automatically.
2. **Tier 0 (Zero LLM Calls):** `match_tier0_metric` matches ungrouped KPI questions against `metrics.yaml` synonyms and executes the governed `sql_template` directly.
3. **Tier 1 (`PLAN -> EXECUTE -> OBSERVE -> CORRECT -> RESPOND`):** If Tier 0 does not match, `GeminiClient` (model `gemini-2.5-flash`, capped at 10 RPM and 250 daily calls) receives the compact schema, truncated sample rows, and relevant semantic metric definitions, and returns a structured `BIPlan`.
4. **Self-Correction:** If deterministic validation, `EXPLAIN QUERY PLAN`, or SQLite execution fails, the error is fed back into the next `CORRECT` attempt (up to `MAX_ATTEMPTS = 3`).
5. **Grounded Response:** `choose_chart_spec` selects `kpi`, `line`, `bar`, or `table` fallback, and `generate_grounded_insight` formats numbers directly from the executed result rows.

## Run Locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=...
streamlit run app.py
```

Run the test suite (offline, no API quota):

```powershell
pytest -q
```

## MCP Client Connection

`mcp_server.py` uses the official `mcp` SDK (`MCPServer`, `stdio` transport) and exposes three read-only tools: `get_database_schema`, `get_semantic_metrics`, and `execute_readonly_sql`.

Example MCP client configuration:

```json
{
  "mcpServers": {
    "governed-semantic-bi": {
      "command": "python",
      "args": ["c:/Users/ashuj/Downloads/BI Agent/mcp_server.py"],
      "env": {
        "BI_DB_PATH": "c:/Users/ashuj/Downloads/BI Agent/cache/bi_mcp.db",
        "BI_METRICS_PATH": "c:/Users/ashuj/Downloads/BI Agent/metrics.yaml"
      }
    }
  }
}
```

## Security Model

### Deterministic Controls (Hard Enforcement)
- **Read-only SQLite connection:** Opened with `file:...?mode=ro` and `uri=True`.
- **SQLite Authorizer (`set_authorizer`):** Allows only `SELECT`, `READ`, and `FUNCTION` actions; denies writes, DDL, `PRAGMA`, and `ATTACH`.
- **SQL Gate (`validate_sql_safety`):** Strips markdown fences and trailing semicolon, rejects multi-statement `;`, rejects `FORBIDDEN_SQL_KEYWORDS`, and requires a single `SELECT` or `WITH` statement.
- **Pre-execution `EXPLAIN QUERY PLAN`:** Catches missing tables/columns before running the query.
- **Resource & Upload Caps:** Enforces `LIMIT 200` (`DEFAULT_ROW_LIMIT`), `2.0s` query timeout (`DEFAULT_TIMEOUT_SECONDS`), `5 MB` max CSV upload (`MAX_UPLOAD_BYTES`), and identifier sanitization.
- **YAML Governance:** `load_and_validate_semantic_yaml` validates `metrics.yaml` via Pydantic and runs `validate_sql_safety` on every `sql_template` and `sql_expression`.

### Heuristic Checks (Advisory / Best-Effort)
- **Join Governance Check:** Regex-based check comparing queried tables against declared `joins` in `metrics.yaml`.
- **Double-Counting Warning:** Warns when a `JOIN` query uses `COUNT(` or `SUM(` without `DISTINCT`.
- **Prompt-Injection Mitigation:** Truncates sample cell values (`max_str_len=40`) in schema prompts and labels them untrusted data.

## Screenshots

*Placeholder: add screenshots of the Ask, Dashboard, Semantic Layer, and Monitoring tabs after live verification.*

## Known Limitations

- Uses local SQLite (`cache/app_bi.db` / `cache/bi_mcp.db`); not designed for concurrent multi-writer production databases.
- SQL safety and join checks use regex/token scanning rather than a full SQL AST parser.
- Live LLM queries require `GEMINI_API_KEY` and are subject to free-tier rate/daily limits (`GEMINI_RPM_LIMIT=10`, `GEMINI_DAILY_BUDGET=250`).
