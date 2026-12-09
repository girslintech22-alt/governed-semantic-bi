"""UI & deterministic feature tests for app.py and engine.py (0 API quota)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import app as app_module
from agent import BIPlan, ReplayLLMClient
from agent import DiskCache as RealDiskCache
from engine import (
    check_metric_schema_compatibility,
    generate_example_questions,
    load_and_validate_semantic_yaml,
    load_csvs_to_sqlite,
)

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app.py")


def _click_button(buttons, label: str):
    for btn in buttons:
        if btn.label == label:
            btn.click()
            return
    raise AssertionError(f"Button {label!r} not found")


def test_secrets_precedence_over_env(monkeypatch):
    """st.secrets must take precedence over os.environ/.env."""
    monkeypatch.setenv("GEMINI_API_KEY", "env_key_value")
    monkeypatch.setattr(app_module.st, "secrets", {"GEMINI_API_KEY": "secrets_key_value"})
    assert app_module._get_secret("GEMINI_API_KEY") == "secrets_key_value"

    monkeypatch.setattr(app_module.st, "secrets", {})
    assert app_module._get_secret("GEMINI_API_KEY") == "env_key_value"


def test_data_profile_compatibility_and_examples(tmp_path: Path):
    """Profile includes null counts/types; missing columns warn and adapt examples."""
    db_path = tmp_path / "custom.db"
    meta = load_csvs_to_sqlite(
        {"orders.csv": b"order_id,category,status\n1,Books,completed\n2,,cancelled\n"},
        db_path,
    )
    assert meta["tables"]["orders"]["column_count"] == 3
    assert meta["tables"]["orders"]["null_counts"]["category"] == 1
    assert "dtypes" in meta["tables"]["orders"]

    cfg, _ = load_and_validate_semantic_yaml((ROOT / "metrics.yaml").read_text(encoding="utf-8"))
    compat = check_metric_schema_compatibility(cfg, meta)
    assert "order_count" in compat["available"]
    assert "net_revenue" in compat["unavailable"]
    assert "aov" in compat["unavailable"]

    examples = generate_example_questions(cfg, meta)
    assert len(examples) >= 1
    assert all("net revenue" not in q.lower() for q in examples)


def test_app_smoke_ui_flows(monkeypatch, tmp_path: Path):
    """Cover tabs, degraded mode, Tier 0, cache hit, clarification, Pin, YAML, chart fallback, reset."""
    class TempDiskCache(RealDiskCache):
        def __init__(self, _path=None) -> None:
            super().__init__(tmp_path / "app_cache.json")

    fake_client = ReplayLLMClient(
        [
            BIPlan(
                status="needs_clarification",
                clarification="Do you want net revenue by category or city?",
            ),
            BIPlan(
                status="ok",
                metric_used="custom",
                sql="SELECT category, status FROM orders LIMIT 5",
            ),
        ]
    )
    monkeypatch.setattr("agent.GeminiClient", lambda *args, **kwargs: fake_client)
    monkeypatch.setattr("agent.DiskCache", TempDiskCache)
    monkeypatch.setenv("GEMINI_API_KEY", "test_key_for_mock")

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4

    # 1. Sample data load button
    _click_button(at.sidebar.button, "Load Sample Data")
    at.run()
    assert not at.exception
    assert any("Loaded sample" in s.value for s in at.sidebar.success)

    # 2. Tier 0 (template) question -> 0 LLM calls
    at.text_input[0].set_value("What is our net revenue?")
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    resp1 = at.session_state["last_response"]
    assert resp1.status == "ok"
    assert resp1.template_hit is True
    assert resp1.llm_calls == 0

    # 2b. Dataset overview -> 0 LLM calls + Dataset profile badge
    at.text_input[0].set_value("What is this data about?")
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    ov_resp = at.session_state["last_response"]
    assert ov_resp.status == "ok"
    assert ov_resp.profile_hit is True
    assert ov_resp.llm_calls == 0
    assert any("Dataset profile" in c.value for c in at.caption)

    # 3. Repeat question -> cache hit + history populated
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    resp2 = at.session_state["last_response"]
    assert resp2.cache_hit is True
    assert resp2.llm_calls == 0
    assert len(at.session_state["history"]) == 3

    # 4. Pin to Dashboard
    _click_button(at.button, "Pin to Dashboard")
    at.run()
    assert not at.exception
    assert len(at.session_state["pinned_kpis"]) == 1

    # 5. Clarification flow -> Submit Clarification -> chart fallback to table
    at.text_input[0].set_value("Show breakdown")
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    assert at.session_state["last_response"].status == "needs_clarification"

    clar_inputs = [ti for ti in at.text_input if "clarification" in ti.label.lower()]
    assert len(clar_inputs) == 1
    clar_inputs[0].set_value("category and status")
    _click_button(at.button, "Submit Clarification")
    at.run()
    assert not at.exception
    resp3 = at.session_state["last_response"]
    assert resp3.status == "ok"
    assert resp3.chart_spec["type"] == "table"

    # 6. Invalid YAML rejection in Semantic Layer tab
    at.text_area[0].set_value("metrics:\n  bad: [unclosed")
    _click_button(at.button, "Validate & Apply YAML")
    at.run()
    assert not at.exception
    assert len(at.error) >= 1

    # 7. Reset Session clears history, cache, and pinned cards
    _click_button(at.sidebar.button, "Reset Session")
    at.run()
    assert not at.exception
    assert at.session_state["history"] == []
    assert at.session_state["pinned_kpis"] == []


def test_app_degraded_mode_no_api_key(monkeypatch, tmp_path: Path):
    """With no API key, degraded banner is shown, Tier 0 works, and Tier 1 degrades cleanly."""
    class TempDiskCache(RealDiskCache):
        def __init__(self, _path=None) -> None:
            super().__init__(tmp_path / "degraded_cache.json")

    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr("streamlit.secrets", {})
    monkeypatch.setattr("agent.DiskCache", TempDiskCache)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Degraded Mode" in i.value for i in at.info)

    # Pre-seed a cached Tier 1 question on disk and verify degraded mode serves it
    d_hash = at.session_state["dataset_meta"]["dataset_hash"]
    c_hash = at.session_state["semantic_hash"]
    cached_q = "Show net revenue by city"
    disk_cache = TempDiskCache()
    from agent import AgentResponse
    disk_cache.set(
        RealDiskCache.make_key(d_hash, cached_q, c_hash),
        AgentResponse(
            question=cached_q,
            status="ok",
            metric_used="net_revenue",
            sql="SELECT 'Austin' AS city, 100.0 AS net_revenue",
            rows=[{"city": "Austin", "net_revenue": 100.0}],
            columns=["city", "net_revenue"],
            insight="Cached city revenue.",
        ),
    )

    at.text_input[0].set_value(cached_q)
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    assert at.session_state["last_response"].status == "ok"
    assert at.session_state["last_response"].cache_hit is True
    assert at.session_state["last_response"].llm_calls == 0

    # Tier 0 works with 0 key
    at.text_input[0].set_value("What is our net revenue?")
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    assert at.session_state["last_response"].status == "ok"
    assert at.session_state["last_response"].template_hit is True

    # Dataset overview works in degraded mode with 0 key
    at.text_input[0].set_value("What tables/columns do I have?")
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    assert at.session_state["last_response"].status == "ok"
    assert at.session_state["last_response"].profile_hit is True
    assert at.session_state["last_response"].llm_calls == 0

    # Tier 1 degrades gracefully without crashing
    at.text_input[0].set_value("Show net revenue by category")
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    assert at.session_state["last_response"].status == "needs_clarification"


def test_app_recovers_if_session_db_deleted_between_reruns(monkeypatch, tmp_path: Path):
    """Regression: if temp SQLite DB is deleted between Streamlit reruns, _init_session_state rebuilds it."""
    class TempDiskCache(RealDiskCache):
        def __init__(self, _path=None) -> None:
            super().__init__(tmp_path / "rerun_cache.json")

    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("streamlit.secrets", {})
    monkeypatch.setattr("agent.DiskCache", TempDiskCache)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    db_file = Path(at.session_state["db_path"])
    assert db_file.exists()
    db_file.unlink()
    assert not db_file.exists()

    # Rerun without clearing session_state["dataset_meta"] -> should rebuild DB cleanly
    at.run()
    assert not at.exception
    assert db_file.exists()
