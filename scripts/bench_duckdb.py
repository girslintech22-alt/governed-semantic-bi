"""Time-boxed benchmark comparing SQLite vs DuckDB on project CSV datasets."""

from __future__ import annotations

import sqlite3
import tempfile
import time
from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CUSTOMERS_CSV = ROOT / "data" / "customers.csv"
ORDERS_CSV = ROOT / "data" / "orders.csv"
METRICS_YAML = ROOT / "metrics.yaml"


def run_benchmark(iterations: int = 20) -> dict[str, object]:
    cfg = yaml.safe_load(METRICS_YAML.read_text(encoding="utf-8"))
    templates = {k: v["sql_template"].strip() for k, v in cfg["metrics"].items()}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sqlite_db = tmp_dir / "bench.db"

        # 1. Load benchmark (CSV -> DB)
        t0 = time.perf_counter()
        c_df = pd.read_csv(CUSTOMERS_CSV)
        o_df = pd.read_csv(ORDERS_CSV)
        s_conn = sqlite3.connect(sqlite_db)
        c_df.to_sql("customers", s_conn, if_exists="replace", index=False)
        o_df.to_sql("orders", s_conn, if_exists="replace", index=False)
        s_conn.commit()
        sqlite_load_ms = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        d_conn = duckdb.connect(":memory:")
        d_conn.execute(f"CREATE TABLE customers AS SELECT * FROM read_csv_auto('{CUSTOMERS_CSV.as_posix()}')")
        d_conn.execute(f"CREATE TABLE orders AS SELECT * FROM read_csv_auto('{ORDERS_CSV.as_posix()}')")
        duckdb_load_ms = round((time.perf_counter() - t0) * 1000, 2)

        # 2. Aggregation & template compatibility benchmark
        join_agg_sql = (
            "SELECT c.city, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
            "THEN COALESCE(o.amount, 0) - COALESCE(o.discount, 0) ELSE 0 END), 2) AS net_revenue "
            "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.city"
        )

        sqlite_compat = {}
        duckdb_compat = {}

        t0 = time.perf_counter()
        for _ in range(iterations):
            for name, sql in templates.items():
                s_conn.execute(sql).fetchall()
                sqlite_compat[name] = True
            s_conn.execute(join_agg_sql).fetchall()
        sqlite_agg_ms = round(((time.perf_counter() - t0) * 1000) / iterations, 3)

        t0 = time.perf_counter()
        for _ in range(iterations):
            for name, sql in templates.items():
                try:
                    d_conn.execute(sql).fetchall()
                    duckdb_compat[name] = True
                except Exception:
                    duckdb_compat[name] = False
            d_conn.execute(join_agg_sql).fetchall()
        duckdb_agg_ms = round(((time.perf_counter() - t0) * 1000) / iterations, 3)

        # Check SQLite-specific strftime compatibility (used in time-series & investigation)
        strftime_sql = "SELECT strftime('%Y-%m', order_date) AS m, COUNT(*) FROM orders GROUP BY m"
        try:
            d_conn.execute(strftime_sql).fetchall()
            duckdb_strftime_ok = True
        except Exception:
            duckdb_strftime_ok = False

        s_conn.close()
        d_conn.close()

    return {
        "rows_customers": len(c_df),
        "rows_orders": len(o_df),
        "sqlite_load_ms": sqlite_load_ms,
        "duckdb_load_ms": duckdb_load_ms,
        "sqlite_agg_ms": sqlite_agg_ms,
        "duckdb_agg_ms": duckdb_agg_ms,
        "sqlite_template_compat": sqlite_compat,
        "duckdb_template_compat": duckdb_compat,
        "duckdb_strftime_ok": duckdb_strftime_ok,
    }


if __name__ == "__main__":
    res = run_benchmark()
    for k, v in res.items():
        print(f"{k}: {v}")
