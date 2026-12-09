# Architecture Decisions

## 1. Keep SQLite (Omit DuckDB)
Benchmarked `scripts/bench_duckdb.py` on `data/customers.csv` (18 rows) and `data/orders.csv` (200 rows) over 20 iterations:

| Operation | SQLite | DuckDB |
| --- | --- | --- |
| CSV load (`customers` + `orders`) | 32.01 ms | 54.17 ms |
| Template + JOIN aggregation (avg/iter) | 0.867 ms | 7.516 ms |
| Template compatibility | 4/4 | 4/4 |

**Decision:** Keep **SQLite**. On <=5 MB CSV uploads, SQLite is faster for both ingestion and aggregation, adds zero extra native binary dependencies, and provides `mode=ro`, `set_authorizer`, and `set_progress_handler` out of the box.

## 2. Keep Deterministic Python State Machine (Omit LangGraph)
Compared `langgraph` (`StateGraph`) against an explicit deterministic Python state machine (`Plan -> Select tool -> Validate -> Execute -> Observe -> (Investigate | Correct | Respond)`) with `MAX_TOOL_CALLS=6` and `MAX_LLM_CALLS=3`.

**Decision:** Keep the **custom deterministic Python state machine** in `agent.py`. It delivers the same explicit state, conditional routing, and loop/budget caps without pulling `langgraph`, `langchain-core`, and `langsmith` transitive dependencies or slowing Streamlit Cloud cold starts.
