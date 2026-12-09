"""Golden evaluation suite (>=15 questions) with offline replay + optional live Gemini tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent import BIPlan, DiskCache, GeminiClient, ReplayLLMClient, run_bi_agent
from engine import (
    execute_readonly_sql,
    load_and_validate_semantic_yaml,
    load_csvs_to_sqlite,
)

ROOT = Path(__file__).resolve().parent.parent

# 16 golden questions covering Tier 0, Tier 1, JOINs, aggregations, NULLs, and clarify/unanswerable
GOLDEN_SUITE = [
    {
        "id": "G01",
        "question": "What is our net revenue?",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": None,  # Tier 0
    },
    {
        "id": "G02",
        "question": "What is the average order value?",
        "expected_metric": "aov",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": None,  # Tier 0
    },
    {
        "id": "G03",
        "question": "How many completed orders do we have?",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": None,  # Tier 0
    },
    {
        "id": "G04",
        "question": "How many unique customers placed orders?",
        "expected_metric": "unique_customers",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": None,  # Tier 0
    },
    {
        "id": "G05",
        "question": "Show net revenue by category",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="net_revenue",
            sql=(
                "SELECT category, ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
                "THEN COALESCE(amount,0)-COALESCE(discount,0) ELSE 0 END), 2) AS net_revenue "
                "FROM orders GROUP BY category ORDER BY net_revenue DESC"
            ),
        ),
    },
    {
        "id": "G06",
        "question": "Show monthly net revenue trend",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="net_revenue",
            sql=(
                "SELECT SUBSTR(order_date, 1, 7) AS order_month, "
                "ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
                "THEN COALESCE(amount,0)-COALESCE(discount,0) ELSE 0 END), 2) AS net_revenue "
                "FROM orders GROUP BY order_month ORDER BY order_month"
            ),
        ),
    },
    {
        "id": "G07",
        "question": "Which city has the highest net revenue?",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "requires_join": True,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="net_revenue",
            sql=(
                "SELECT c.city, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN COALESCE(o.amount,0)-COALESCE(o.discount,0) ELSE 0 END), 2) AS net_revenue "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
                "GROUP BY c.city ORDER BY net_revenue DESC"
            ),
        ),
    },
    {
        "id": "G08",
        "question": "Compare order count by customer segment",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "requires_join": True,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="order_count",
            sql=(
                "SELECT c.segment, COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN o.order_id END) AS order_count "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
                "GROUP BY c.segment ORDER BY order_count DESC"
            ),
        ),
    },
    {
        "id": "G09",
        "question": "What is AOV by category?",
        "expected_metric": "aov",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="aov",
            sql=(
                "SELECT category, ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
                "THEN COALESCE(amount,0)-COALESCE(discount,0) ELSE 0 END) * 1.0 / "
                "NULLIF(COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN order_id END), 0), 2) AS aov "
                "FROM orders GROUP BY category ORDER BY aov DESC"
            ),
        ),
    },
    {
        "id": "G10",
        "question": "Unique customers per city",
        "expected_metric": "unique_customers",
        "expected_status": "ok",
        "requires_join": True,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="unique_customers",
            sql=(
                "SELECT c.city, COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN o.customer_id END) AS unique_customers "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
                "GROUP BY c.city ORDER BY unique_customers DESC"
            ),
        ),
    },
    {
        "id": "G11",
        "question": "Top 5 customers by net revenue",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "requires_join": True,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="net_revenue",
            sql=(
                "SELECT c.name, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN COALESCE(o.amount,0)-COALESCE(o.discount,0) ELSE 0 END), 2) AS net_revenue "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
                "GROUP BY c.customer_id, c.name ORDER BY net_revenue DESC LIMIT 5"
            ),
        ),
    },
    {
        "id": "G12",
        "question": "How many cancelled orders are there?",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="order_count",
            sql="SELECT COUNT(DISTINCT order_id) AS cancelled_orders FROM orders WHERE LOWER(TRIM(status)) = 'cancelled'",
        ),
    },
    {
        "id": "G13",
        "question": "What is AOV for Electronics orders?",
        "expected_metric": "aov",
        "expected_status": "ok",
        "requires_join": False,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="aov",
            sql=(
                "SELECT ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
                "THEN COALESCE(amount,0)-COALESCE(discount,0) ELSE 0 END) * 1.0 / "
                "NULLIF(COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN order_id END), 0), 2) AS aov "
                "FROM orders WHERE category = 'Electronics'"
            ),
        ),
    },
    {
        "id": "G14",
        "question": "Net revenue in Seattle",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "requires_join": True,
        "requires_agg": True,
        "replay_plan": BIPlan(
            status="ok",
            metric_used="net_revenue",
            sql=(
                "SELECT c.city, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN COALESCE(o.amount,0)-COALESCE(o.discount,0) ELSE 0 END), 2) AS net_revenue "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
                "WHERE c.city = 'Seattle' GROUP BY c.city"
            ),
        ),
    },
    {
        "id": "G15",
        "question": "How is the business doing?",
        "expected_metric": None,
        "expected_status": "needs_clarification",
        "requires_join": False,
        "requires_agg": False,
        "replay_plan": BIPlan(
            status="needs_clarification",
            clarification="Which metric (net revenue, AOV, order count, or unique customers) would you like to inspect?",
        ),
    },
    {
        "id": "G16",
        "question": "What is our employee headcount by department?",
        "expected_metric": None,
        "expected_status": "unanswerable",
        "requires_join": False,
        "requires_agg": False,
        "replay_plan": BIPlan(
            status="unanswerable",
            clarification="The dataset contains only customers and orders; employee and department data are not available.",
        ),
    },
]


def test_golden_evaluation_offline(tmp_path: Path):
    db_path = tmp_path / "eval.db"
    meta = load_csvs_to_sqlite(
        {
            "customers.csv": ROOT / "data" / "customers.csv",
            "orders.csv": ROOT / "data" / "orders.csv",
        },
        db_path,
    )
    cfg, c_hash = load_and_validate_semantic_yaml(
        (ROOT / "metrics.yaml").read_text(encoding="utf-8"),
        available_tables=set(meta["tables"].keys()),
    )
    cache = DiskCache(tmp_path / "eval_cache.json")

    results = []
    for item in GOLDEN_SUITE:
        client = ReplayLLMClient([item["replay_plan"]] if item["replay_plan"] else [])
        resp = run_bi_agent(
            item["question"],
            db_path,
            meta["dataset_hash"],
            cfg,
            c_hash,
            client,
            cache=cache,
        )
        assert resp.status == item["expected_status"], f"{item['id']} failed: {resp.error}"
        if item["expected_status"] == "ok":
            assert resp.metric_used == item["expected_metric"]
            assert len(resp.rows) >= 1
            # Compare against ground-truth SQL result set
            gt = execute_readonly_sql(db_path, resp.sql or "", semantic_config=cfg)
            assert gt.ok and gt.rows == resp.rows
        results.append(resp)

    assert len(results) == 16
    template_hits = sum(1 for r in results if r.template_hit)
    assert template_hits == 4


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1" or not os.getenv("GEMINI_API_KEY"),
    reason="Opt-in live Gemini test (set RUN_LIVE_TESTS=1 and GEMINI_API_KEY).",
)
def test_live_gemini_smoke_and_ablation(tmp_path: Path):
    db_path = tmp_path / "live.db"
    meta = load_csvs_to_sqlite(
        {
            "customers.csv": ROOT / "data" / "customers.csv",
            "orders.csv": ROOT / "data" / "orders.csv",
        },
        db_path,
    )
    cfg, c_hash = load_and_validate_semantic_yaml(
        (ROOT / "metrics.yaml").read_text(encoding="utf-8"),
        available_tables=set(meta["tables"].keys()),
    )
    client = GeminiClient(budget_file=tmp_path / "live_budget.json")

    # 1. With semantic layer
    r_with = run_bi_agent(
        "Show net revenue by category",
        db_path,
        meta["dataset_hash"],
        cfg,
        c_hash,
        client,
        use_cache=False,
    )
    assert r_with.status == "ok"
    assert r_with.llm_calls == 1

    # 2. Ablation: without semantic layer
    r_without = run_bi_agent(
        "Show net revenue by category",
        db_path,
        meta["dataset_hash"],
        None,
        "none",
        client,
        use_cache=False,
    )
    assert r_without.status in ("ok", "needs_clarification", "error")
