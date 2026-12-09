"""Tests for governed BI agent loop, caching, corrections, clarification, and rate limits."""

from pathlib import Path

import pytest

from agent import (
    BIPlan,
    DiskCache,
    RateLimitExceededError,
    ReplayLLMClient,
    run_bi_agent,
)
from engine import load_and_validate_semantic_yaml, load_csvs_to_sqlite

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def env_setup(tmp_path: Path):
    db_path = tmp_path / "bi.db"
    meta = load_csvs_to_sqlite(
        {
            "customers.csv": ROOT / "data" / "customers.csv",
            "orders.csv": ROOT / "data" / "orders.csv",
        },
        db_path,
    )
    yaml_text = (ROOT / "metrics.yaml").read_text(encoding="utf-8")
    cfg, cfg_hash = load_and_validate_semantic_yaml(yaml_text, available_tables=set(meta["tables"].keys()))
    cache = DiskCache(tmp_path / "cache.json")
    return db_path, meta["dataset_hash"], cfg, cfg_hash, cache


def test_tier0_template_hit_uses_zero_llm_calls(env_setup):
    db_path, d_hash, cfg, c_hash, cache = env_setup
    client = ReplayLLMClient([])  # Would fail if called
    resp = run_bi_agent("What is our net revenue?", db_path, d_hash, cfg, c_hash, client, cache=cache)
    assert resp.status == "ok"
    assert resp.template_hit is True
    assert resp.llm_calls == 0
    assert resp.metric_used == "net_revenue"
    assert resp.rows[0]["net_revenue"] > 0


def test_tier1_llm_one_call_and_cache_invalidation(env_setup):
    db_path, d_hash, cfg, c_hash, cache = env_setup
    sql = (
        "SELECT c.city, ROUND(SUM(CASE WHEN LOWER(TRIM(o.status)) != 'cancelled' "
        "THEN COALESCE(o.amount,0)-COALESCE(o.discount,0) ELSE 0 END), 2) AS net_revenue "
        "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.city"
    )
    client = ReplayLLMClient([BIPlan(status="ok", metric_used="net_revenue", sql=sql)])
    resp1 = run_bi_agent("Net revenue by city", db_path, d_hash, cfg, c_hash, client, cache=cache)
    assert resp1.status == "ok"
    assert resp1.llm_calls == 1
    assert resp1.chart_spec["type"] == "bar"

    # Duplicate question hits disk cache -> 0 LLM calls
    resp2 = run_bi_agent("  net revenue by city ", db_path, d_hash, cfg, c_hash, client, cache=cache)
    assert resp2.cache_hit is True
    assert resp2.llm_calls == 0

    # Changing dataset_hash or semantic_config_hash invalidates cache
    client2 = ReplayLLMClient([BIPlan(status="ok", metric_used="net_revenue", sql=sql)])
    resp3 = run_bi_agent("Net revenue by city", db_path, "new_hash", cfg, c_hash, client2, cache=cache)
    assert resp3.cache_hit is False
    assert resp3.llm_calls == 1


def test_correction_loop_and_max_retries(env_setup):
    db_path, d_hash, cfg, c_hash, cache = env_setup
    # First attempt has bad column, second succeeds
    client = ReplayLLMClient([
        BIPlan(status="ok", metric_used="order_count", sql="SELECT COUNT(bad_col) FROM orders"),
        BIPlan(status="ok", metric_used="order_count", sql="SELECT COUNT(DISTINCT order_id) AS cnt FROM orders"),
    ])
    resp = run_bi_agent("Count all order records", db_path, d_hash, cfg, c_hash, client, cache=cache)
    assert resp.status == "ok"
    assert resp.correction_count == 1
    assert resp.llm_calls == 2
    assert len(resp.trace) == 2

    # Max 3 attempts exhausted
    failing_client = ReplayLLMClient([
        BIPlan(status="ok", sql="SELECT bad1 FROM orders"),
        BIPlan(status="ok", sql="SELECT bad2 FROM orders"),
        BIPlan(status="ok", sql="SELECT bad3 FROM orders"),
    ])
    resp_fail = run_bi_agent("Broken query test", db_path, d_hash, cfg, c_hash, failing_client, cache=cache)
    assert resp_fail.status == "error"
    assert resp_fail.llm_calls == 3
    assert len(resp_fail.trace) == 3


def test_needs_clarification_and_rate_limit_exhaustion(env_setup):
    db_path, d_hash, cfg, c_hash, cache = env_setup
    client = ReplayLLMClient([
        BIPlan(status="needs_clarification", clarification="Which metric would you like: net revenue or order count?")
    ])
    resp = run_bi_agent("How are we doing?", db_path, d_hash, cfg, c_hash, client, cache=cache)
    assert resp.status == "needs_clarification"
    assert "metric" in (resp.clarification or "").lower()

    rl_client = ReplayLLMClient([RateLimitExceededError("429 quota exhausted")])
    resp_rl = run_bi_agent("Revenue by segment", db_path, d_hash, cfg, c_hash, rl_client, cache=cache)
    assert resp_rl.status == "error"
    assert "429" in (resp_rl.error or "")
