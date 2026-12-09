# Evaluation & Architecture Benchmarks

## 1. Golden Evaluation Suite (34 Questions)

Categories covered across `GOLDEN_SUITE` (`tests/test_evaluation.py`):
- **KPI (Tier 0 templates):** 4 questions (`G01`–`G04`)
- **Filter & Group:** 8 questions (`G05`–`G10`, `G17`–`G18`)
- **Time Series:** 3 questions (`G19`–`G21`)
- **Joins:** 6 questions (`G11`–`G14`, `G22`–`G25`)
- **Ambiguous (`needs_clarification`):** 4 questions (`G15`, `G26`–`G28`)
- **Unsupported (`unanswerable`):** 4 questions (`G16`, `G29`–`G31`)
- **Multi-step Investigation:** 2 questions (`G32`–`G33`)
- **SQL Self-Correction:** 1 question (`G34`, plus `test_correction_loop_and_max_retries`)

### Offline Replay Results (Measured)
Executed with deterministic **`ReplayLLMClient` replay fixtures** (not live Gemini calls) against SQLite (`customers.csv`: 18 rows, `orders.csv`: 200 rows), `use_cache=False`. Offline 100% accuracy reflects deterministic pipeline, SQLGlot AST validation, golden-SQL result matching, correction loop, and investigation playbook behavior under scripted plans:

| Metric | Measured Value |
| --- | --- |
| Questions evaluated | 34 |
| Execution accuracy | 100.0% |
| Metric selection accuracy | 100.0% |
| Result correctness (vs golden SQL) | 100.0% |
| Tool-selection accuracy | 100.0% |
| Answer correctness | 100.0% |
| Corrections triggered | 1 |
| Avg latency per question | 6.87 ms |
| Avg LLM calls per question | 0.91 (31 total) |
| Max LLM calls per question | 2 (`G34` correction; hard cap is 3) |

### Live Gemini Results (Measured)
Executed via `scripts/run_live_eval.py` against live Gemini (`GEMINI_MODEL` from `.env`, `RPM=10`, `use_cache=False`) on 12 questions (2 Tier 0, 7 Tier 1, 2 Investigation, 1 Forced Correction):

| Metric | Measured Value |
| --- | --- |
| Questions evaluated | 12 |
| Execution accuracy | 91.7% (11/12) |
| Metric selection accuracy | 91.7% (11/12) |
| Result correctness (vs golden SQL) | 83.3% (10/12) |
| Corrections triggered | 2 (`G34` forced correction hit 3-call cap) |
| Avg LLM calls per question | 1.0 (12 total) |
| Max LLM calls per question | 3 |
| Avg latency per question | 5175.45 ms (includes RPM=10 backoff on `G34`; 5–7 ms Tier 0, 825–2252 ms Tier 1/Investigation) |

---

## 2. Architecture Decisions (Measured)

### DuckDB vs SQLite (`scripts/bench_duckdb.py`)
Benchmarked on `data/customers.csv` (18 rows) and `data/orders.csv` (200 rows), 20 iterations:

| Operation | SQLite | DuckDB |
| --- | --- | --- |
| CSV load (`customers` + `orders`) | 32.01 ms | 54.17 ms |
| Template + JOIN aggregation (avg/iter) | 0.867 ms | 7.516 ms |
| Template compatibility (4/4) | 4/4 | 4/4 |

**Decision:** Keep **SQLite**. On <=5 MB CSV uploads, SQLite is faster on both load and aggregation, requires zero extra native binary dependencies, and provides `mode=ro`, `set_authorizer`, and `set_progress_handler` natively.

### LangGraph vs Custom State Machine
**Decision:** Keep the **explicit deterministic Python state machine** (`Plan -> Select tool -> Validate -> Execute -> Observe -> (Investigate | Correct | Respond)`) with `MAX_TOOL_CALLS=6` and `MAX_LLM_CALLS=3`. It provides the same explicit state transitions, conditional routing, and loop protection without adding `langgraph` + `langchain-core` + `langsmith` transitive dependencies or Streamlit Cloud cold-start overhead.
