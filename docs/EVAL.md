# Evaluation Report

All numbers below are directly measured from test and live runs in this workspace.

## 1. Automated Test Suite (`pytest -q`)

- **Command:** `pytest -q`
- **Result:** **34 passed, 1 skipped** in **9.81s** (offline suite; `test_live_gemini_smoke_and_ablation` skipped when `RUN_LIVE_TESTS != 1`).

### Offline Golden Evaluation (`tests/test_evaluation.py::test_golden_evaluation_offline`)
- **Questions evaluated:** 16 (`GOLDEN_SUITE`, `G01`–`G16`)
- **Pass rate:** 16 / 16 (100% matched expected status, metric, and ground-truth SQLite rows)
- **Tier 0 template hits (0 LLM calls):** 4 / 16 (`G01`–`G04`)
- **Tier 1 / Clarify / Unanswerable (offline `ReplayLLMClient`):** 12 / 16

## 2. Streamlit UI Smoke Test (`streamlit.testing.v1.AppTest`)

- **Tests:** `tests/test_app.py` (`test_secrets_precedence_over_env`, `test_data_profile_compatibility_and_examples`, `test_app_smoke_ui_flows`, `test_app_degraded_mode_no_api_key`) — all included in the 34 passed above.
- **LLM Client:** `ReplayLLMClient` (0 API quota used)
- **Verified flows:** `st.secrets` precedence, degraded mode (no key), data profile & metric compatibility warnings, schema-aware examples, 4-tab layout (`Ask` / `Dashboard` / `Semantic Layer` / `Monitoring`), Tier 0 (`llm_calls=0`), repeat cache hit (`llm_calls=0`), clarification flow, Pin to Dashboard, invalid YAML rejection, chart fallback to table, and Reset Session.

## 3. Minimal-Quota Live Gemini Check (`gemini-3.5-flash-lite`)

5 questions executed against live Gemini API (`gemini-3.5-flash-lite`):

| Tag | Question | Status | Template Hit | LLM Calls | Corrections | Latency (ms) | Tokens | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `T0-1` | What is our net revenue? | `ok` | `true` | 0 | 0 | 4.02 | 0 | Tier 0 SQLite only |
| `T0-2` | What is the average order value? | `ok` | `true` | 0 | 0 | 2.62 | 0 | Tier 0 SQLite only |
| `T1-1` | Show net revenue by category | `ok` | `false` | 1 | 0 | 3345.89 | 760 | Single-pass Tier 1 success |
| `T1-2` | Which city has the highest net revenue? | `ok` | `false` | 1 | 0 | 965.23 | 810 | Single-pass Tier 1 + JOIN |
| `CORR-1` | Show net revenue by city | `ok` | `false` | 2 (1 injected + 1 live) | 1 | 2321.64 | 203 | Attempt 1 injected bad SQL; Attempt 2 live correction added `JOIN customers` and succeeded |
