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


def test_multistep_investigation_playbook_and_degraded_fallback(env_setup):
    db_path, d_hash, cfg, c_hash, cache = env_setup
    # With scripted 1-call explanation
    client = ReplayLLMClient(
        responses=[],
        text_responses=["Net revenue changed between periods based on category and city shifts."],
    )
    resp = run_bi_agent(
        "Why did revenue decline last month?",
        db_path,
        d_hash,
        cfg,
        c_hash,
        client,
        cache=cache,
        use_cache=False,
    )
    assert resp.status == "ok"
    assert resp.metric_used == "net_revenue"
    assert resp.llm_calls <= 1
    assert 1 <= resp.tool_calls <= 6
    assert len(resp.investigation_steps) >= 2
    assert set(resp.dimensions_used) >= {"category", "city", "segment"}

    # Degraded mode (no text response / no API key) still completes deterministically
    degraded_client = ReplayLLMClient(responses=[])
    resp_deg = run_bi_agent(
        "Why did revenue decline last month?",
        db_path,
        d_hash,
        cfg,
        c_hash,
        degraded_client,
        cache=cache,
        use_cache=False,
    )
    assert resp_deg.status == "ok"
    assert resp_deg.llm_calls == 0
    assert "net_revenue" in resp_deg.insight


def test_unsupported_metric_lists_available_metrics(env_setup):
    db_path, d_hash, cfg, c_hash, cache = env_setup
    client = ReplayLLMClient([
        BIPlan(status="unanswerable", clarification="Customer churn rate is not in the schema.")
    ])
    resp = run_bi_agent("What is our churn rate?", db_path, d_hash, cfg, c_hash, client, cache=cache)
    assert resp.status == "unanswerable"
    assert "net_revenue" in (resp.clarification or "")
    assert "aov" in (resp.clarification or "")
    assert "category" in (resp.clarification or "")
    assert "Try:" in (resp.clarification or "")


def test_langfuse_redaction_and_noop_without_keys(monkeypatch):
    from observability import LangfuseTracer, redact_prompt_samples

    prompt = "SCHEMA: orders\n<untrusted_data>\norders samples: [{\"secret\": 123}]\n</untrusted_data>\nQUESTION: hi"
    redacted = redact_prompt_samples(prompt)
    assert "secret" not in redacted
    assert "[REDACTED]" in redacted

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    tracer = LangfuseTracer()
    assert tracer.enabled is False
    tracer.record_query_trace(question="hi", status="ok", metric_used="net_revenue")
    tracer.flush()


def test_max_three_gemini_calls_hard_cap(env_setup):
    """Regression: no single question can ever trigger more than 3 LLM calls."""
    db_path, d_hash, cfg, c_hash, cache = env_setup

    class CountingClient(ReplayLLMClient):
        def __init__(self, responses, text_responses=None):
            super().__init__(responses, text_responses=text_responses)
            self.total_invocations = 0

        def generate_plan(self, prompt: str):
            self.total_invocations += 1
            assert self.total_invocations <= 3, "Exceeded 3 Gemini calls!"
            return super().generate_plan(prompt)

        def generate_text(self, prompt: str):
            self.total_invocations += 1
            assert self.total_invocations <= 3, "Exceeded 3 Gemini calls!"
            return super().generate_text(prompt)

    # 1. Failing SQL retries: supply 5 bad plans, must stop at 3 calls
    c_retry = CountingClient([BIPlan(status="ok", sql=f"SELECT bad_{i} FROM orders") for i in range(5)])
    r_retry = run_bi_agent("Broken query cap test", db_path, d_hash, cfg, c_hash, c_retry, cache=cache, use_cache=False)
    assert r_retry.status == "error"
    assert c_retry.total_invocations == 3
    assert r_retry.llm_calls == 3

    # 2. Multi-step investigation: <= 1 LLM call (well under cap of 3)
    c_inv = CountingClient([], text_responses=["Grounded explanation."])
    r_inv = run_bi_agent("Why did revenue decline last month?", db_path, d_hash, cfg, c_hash, c_inv, cache=cache, use_cache=False)
    assert r_inv.status == "ok"
    assert c_inv.total_invocations == 1
    assert r_inv.llm_calls == 1


def test_overview_intent_routing():
    from agent import is_overview_question

    for phrase in (
        "What is this data about?",
        "Describe the dataset",
        "What tables/columns do I have?",
        "What can I ask?",
        "Summarize the data",
        "Show me the schema",
    ):
        assert is_overview_question(phrase), f"Expected overview match for {phrase!r}"

    for non_overview in (
        "net revenue by category",
        "What is our net revenue?",
        "Why did revenue decline last month?",
    ):
        assert not is_overview_question(non_overview), f"Did not expect overview match for {non_overview!r}"


def test_dataset_overview_sample_and_custom_csv_zero_llm_calls(env_setup, tmp_path: Path):
    db_path, d_hash, cfg, c_hash, cache = env_setup
    client = ReplayLLMClient([])  # Would fail if any LLM call was made
    resp = run_bi_agent("What is this data about?", db_path, d_hash, cfg, c_hash, client, cache=cache, use_cache=False)
    assert resp.status == "ok"
    assert resp.profile_hit is True
    assert resp.llm_calls == 0
    assert len(resp.rows) == 2
    assert "orders" in resp.insight and "customers" in resp.insight
    assert "net_revenue" in resp.insight
    assert "Try asking:" in resp.insight

    # Custom uploaded CSV with different columns -> lists unavailable metrics, 0 LLM calls
    custom_db = tmp_path / "custom_prod.db"
    custom_meta = load_csvs_to_sqlite(
        {"products.csv": b"product_id,name,category,price\n1,Widget,Hardware,19.99\n2,Gadget,Hardware,29.99\n"},
        custom_db,
    )
    resp_custom = run_bi_agent(
        "Describe the data",
        custom_db,
        custom_meta["dataset_hash"],
        cfg,
        c_hash,
        client,
        cache=cache,
        use_cache=False,
    )
    assert resp_custom.status == "ok"
    assert resp_custom.profile_hit is True
    assert resp_custom.llm_calls == 0
    assert "Unavailable metrics" in resp_custom.insight
    assert "net_revenue" in resp_custom.insight
