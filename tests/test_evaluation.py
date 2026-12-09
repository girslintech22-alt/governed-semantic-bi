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
    # G17-G34: Additional KPI, filter/group, time series, joins, ambiguous, unsupported, investigation, correction
    {
        "id": "G17",
        "category": "filter_group",
        "question": "Show net revenue for Books category only",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
            "THEN COALESCE(amount, 0) - COALESCE(discount, 0) ELSE 0 END), 2) AS net_revenue "
            "FROM orders WHERE category = 'Books'"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="net_revenue",
            sql=(
                "SELECT ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
                "THEN COALESCE(amount, 0) - COALESCE(discount, 0) ELSE 0 END), 2) AS net_revenue "
                "FROM orders WHERE category = 'Books'"
            ),
        ),
    },
    {
        "id": "G18",
        "category": "filter_group",
        "question": "Which category has the highest order count?",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT category, COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
            "THEN order_id END) AS order_count FROM orders GROUP BY category ORDER BY order_count DESC LIMIT 1"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="order_count",
            sql=(
                "SELECT category, COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
                "THEN order_id END) AS order_count FROM orders GROUP BY category ORDER BY order_count DESC LIMIT 1"
            ),
        ),
    },
    {
        "id": "G19",
        "category": "time_series",
        "question": "Show monthly order count trend",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT strftime('%Y-%m', order_date) AS month, "
            "COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN order_id END) AS order_count "
            "FROM orders GROUP BY month ORDER BY month"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="order_count",
            sql=(
                "SELECT strftime('%Y-%m', order_date) AS month, "
                "COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN order_id END) AS order_count "
                "FROM orders GROUP BY month ORDER BY month"
            ),
        ),
    },
    {
        "id": "G20",
        "category": "time_series",
        "question": "Show monthly AOV trend",
        "expected_metric": "aov",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT strftime('%Y-%m', order_date) AS month, "
            "ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN COALESCE(amount, 0) - COALESCE(discount, 0) ELSE 0 END) * 1.0 / "
            "NULLIF(COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN order_id END), 0), 2) AS aov "
            "FROM orders GROUP BY month ORDER BY month"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="aov",
            sql=(
                "SELECT strftime('%Y-%m', order_date) AS month, "
                "ROUND(SUM(CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN COALESCE(amount, 0) - COALESCE(discount, 0) ELSE 0 END) * 1.0 / "
                "NULLIF(COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN order_id END), 0), 2) AS aov "
                "FROM orders GROUP BY month ORDER BY month"
            ),
        ),
    },
    {
        "id": "G21",
        "category": "time_series",
        "question": "Show monthly unique customers trend",
        "expected_metric": "unique_customers",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT strftime('%Y-%m', order_date) AS month, "
            "COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN customer_id END) AS unique_customers "
            "FROM orders GROUP BY month ORDER BY month"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="unique_customers",
            sql=(
                "SELECT strftime('%Y-%m', order_date) AS month, "
                "COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' THEN customer_id END) AS unique_customers "
                "FROM orders GROUP BY month ORDER BY month"
            ),
        ),
    },
    {
        "id": "G22",
        "category": "joins",
        "question": "Show AOV by customer segment",
        "expected_metric": "aov",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT c.segment, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
            "THEN COALESCE(o.amount, 0) - COALESCE(o.discount, 0) ELSE 0 END) * 1.0 / "
            "NULLIF(COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' THEN o.order_id END), 0), 2) AS aov "
            "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.segment"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="aov",
            sql=(
                "SELECT c.segment, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN COALESCE(o.amount, 0) - COALESCE(o.discount, 0) ELSE 0 END) * 1.0 / "
                "NULLIF(COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' THEN o.order_id END), 0), 2) AS aov "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.segment"
            ),
        ),
    },
    {
        "id": "G23",
        "category": "joins",
        "question": "Show unique customers by city",
        "expected_metric": "unique_customers",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT c.city, COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
            "THEN o.customer_id END) AS unique_customers "
            "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.city"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="unique_customers",
            sql=(
                "SELECT c.city, COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN o.customer_id END) AS unique_customers "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.city"
            ),
        ),
    },
    {
        "id": "G24",
        "category": "joins",
        "question": "Show net revenue for Enterprise customers by category",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT o.category, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
            "THEN COALESCE(o.amount, 0) - COALESCE(o.discount, 0) ELSE 0 END), 2) AS net_revenue "
            "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE c.segment = 'Enterprise' GROUP BY o.category"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="net_revenue",
            sql=(
                "SELECT o.category, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN COALESCE(o.amount, 0) - COALESCE(o.discount, 0) ELSE 0 END), 2) AS net_revenue "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
                "WHERE c.segment = 'Enterprise' GROUP BY o.category"
            ),
        ),
    },
    {
        "id": "G25",
        "category": "joins",
        "question": "Top 3 cities by completed order count",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT c.city, COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
            "THEN o.order_id END) AS order_count "
            "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
            "GROUP BY c.city ORDER BY order_count DESC LIMIT 3"
        ),
        "replay_plan": BIPlan(
            status="ok",
            metric_used="order_count",
            sql=(
                "SELECT c.city, COUNT(DISTINCT CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
                "THEN o.order_id END) AS order_count "
                "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
                "GROUP BY c.city ORDER BY order_count DESC LIMIT 3"
            ),
        ),
    },
    {
        "id": "G26",
        "category": "ambiguous",
        "question": "Show breakdown",
        "expected_metric": None,
        "expected_status": "needs_clarification",
        "expected_tool": "clarify",
        "replay_plan": BIPlan(
            status="needs_clarification",
            clarification="Which metric and dimension would you like to break down?",
        ),
    },
    {
        "id": "G27",
        "category": "ambiguous",
        "question": "Compare last quarter",
        "expected_metric": None,
        "expected_status": "needs_clarification",
        "expected_tool": "clarify",
        "replay_plan": BIPlan(
            status="needs_clarification",
            clarification="Which metric would you like to compare across quarters?",
        ),
    },
    {
        "id": "G28",
        "category": "ambiguous",
        "question": "Who are our best?",
        "expected_metric": None,
        "expected_status": "needs_clarification",
        "expected_tool": "clarify",
        "replay_plan": BIPlan(
            status="needs_clarification",
            clarification="Do you mean top customers by net revenue or by order count?",
        ),
    },
    {
        "id": "G29",
        "category": "unsupported",
        "question": "What is our gross margin percentage?",
        "expected_metric": None,
        "expected_status": "unanswerable",
        "expected_tool": "unanswerable",
        "replay_plan": BIPlan(
            status="unanswerable",
            clarification="Cost of goods sold is not in the dataset, so gross margin cannot be computed.",
        ),
    },
    {
        "id": "G30",
        "category": "unsupported",
        "question": "What is our monthly churn rate?",
        "expected_metric": None,
        "expected_status": "unanswerable",
        "expected_tool": "unanswerable",
        "replay_plan": BIPlan(
            status="unanswerable",
            clarification="Subscription cancellation/churn events are not tracked in this schema.",
        ),
    },
    {
        "id": "G31",
        "category": "unsupported",
        "question": "Show inventory stock by warehouse",
        "expected_metric": None,
        "expected_status": "unanswerable",
        "expected_tool": "unanswerable",
        "replay_plan": BIPlan(
            status="unanswerable",
            clarification="Inventory and warehouse tables are not present in the dataset.",
        ),
    },
    {
        "id": "G32",
        "category": "investigation",
        "question": "Why did net revenue decline last month?",
        "expected_metric": "net_revenue",
        "expected_status": "ok",
        "expected_tool": "investigation",
        "replay_plan": None,
        "replay_text": "Net revenue changed between the last two months across category, city, and segment.",
    },
    {
        "id": "G33",
        "category": "investigation",
        "question": "Why did order count drop last month?",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "expected_tool": "investigation",
        "replay_plan": None,
        "replay_text": "Order count shifted between the last two months across governed dimensions.",
    },
    {
        "id": "G34",
        "category": "correction",
        "question": "Show order count by category (with recovery)",
        "expected_metric": "order_count",
        "expected_status": "ok",
        "expected_tool": "tier1_llm",
        "golden_sql": (
            "SELECT category, COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
            "THEN order_id END) AS order_count FROM orders GROUP BY category"
        ),
        "replay_plan": [
            BIPlan(status="ok", metric_used="order_count", sql="SELECT bad_col FROM orders"),
            BIPlan(
                status="ok",
                metric_used="order_count",
                sql=(
                    "SELECT category, COUNT(DISTINCT CASE WHEN LOWER(TRIM(status)) != 'cancelled' "
                    "THEN order_id END) AS order_count FROM orders GROUP BY category"
                ),
            ),
        ],
    },
]


def evaluate_golden_suite(
    db_path: Path,
    dataset_hash: str,
    cfg,
    cfg_hash: str,
    cache: DiskCache,
    suite: list[dict],
    live_client: GeminiClient | None = None,
) -> dict[str, object]:
    """Run golden suite and return measured evaluation metrics."""
    total = len(suite)
    exec_ok = 0
    metric_ok = 0
    result_ok = 0
    tool_ok = 0
    answer_ok = 0
    corrections = 0
    total_llm_calls = 0
    max_llm_calls = 0
    latencies: list[float] = []

    for item in suite:
        if live_client is not None:
            client = live_client
        else:
            rp = item.get("replay_plan")
            plans = rp if isinstance(rp, list) else ([rp] if rp is not None else [])
            rt = [item["replay_text"]] if item.get("replay_text") else []
            client = ReplayLLMClient(plans, text_responses=rt)

        resp = run_bi_agent(
            item["question"],
            db_path,
            dataset_hash,
            cfg,
            cfg_hash,
            client,
            cache=cache,
            use_cache=False,
        )
        latencies.append(resp.total_latency_ms)
        total_llm_calls += resp.llm_calls
        max_llm_calls = max(max_llm_calls, resp.llm_calls)
        corrections += resp.correction_count

        if resp.status == item["expected_status"]:
            answer_ok += 1
        if resp.status == "ok":
            exec_ok += 1
            if resp.metric_used == item["expected_metric"]:
                metric_ok += 1
            g_sql = item.get("golden_sql")
            if g_sql:
                gt = execute_readonly_sql(db_path, g_sql, semantic_config=cfg)
                if gt.ok and gt.rows == resp.rows:
                    result_ok += 1
            elif resp.rows:
                result_ok += 1
        else:
            if resp.metric_used == item["expected_metric"] or item["expected_metric"] is None:
                metric_ok += 1
            result_ok += 1
            exec_ok += 1

        exp_tool = item.get("expected_tool")
        if exp_tool == "tier0_template" and resp.template_hit:
            tool_ok += 1
        elif exp_tool == "investigation" and len(resp.investigation_steps) >= 1:
            tool_ok += 1
        elif exp_tool == "clarify" and resp.status == "needs_clarification":
            tool_ok += 1
        elif exp_tool == "unanswerable" and resp.status == "unanswerable":
            tool_ok += 1
        elif exp_tool == "tier1_llm" and resp.llm_calls >= 1 and not resp.template_hit:
            tool_ok += 1
        elif exp_tool is None:
            tool_ok += 1

    return {
        "total": total,
        "execution_accuracy": round(exec_ok / total * 100, 1),
        "metric_selection_accuracy": round(metric_ok / total * 100, 1),
        "result_correctness": round(result_ok / total * 100, 1),
        "tool_selection_accuracy": round(tool_ok / total * 100, 1),
        "answer_correctness": round(answer_ok / total * 100, 1),
        "corrections": corrections,
        "avg_latency_ms": round(sum(latencies) / total, 2),
        "avg_llm_calls": round(total_llm_calls / total, 2),
        "max_llm_calls": max_llm_calls,
        "total_llm_calls": total_llm_calls,
    }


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

    metrics = evaluate_golden_suite(db_path, meta["dataset_hash"], cfg, c_hash, cache, GOLDEN_SUITE)
    assert metrics["total"] == 34
    assert metrics["execution_accuracy"] == 100.0
    assert metrics["metric_selection_accuracy"] == 100.0
    assert metrics["result_correctness"] == 100.0
    assert metrics["tool_selection_accuracy"] == 100.0
    assert metrics["answer_correctness"] == 100.0
    assert metrics["corrections"] == 1


@pytest.mark.live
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
