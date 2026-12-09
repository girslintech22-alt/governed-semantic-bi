"""UI smoke tests for app.py using streamlit.testing.v1.AppTest (no API quota)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import app as app_module
from agent import BIPlan, ReplayLLMClient

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _click_button(buttons, label: str):
    for btn in buttons:
        if btn.label == label:
            btn.click()
            return
    raise AssertionError(f"Button {label!r} not found")


def test_app_smoke_ui_flows(monkeypatch, tmp_path: Path):
    """Cover sample data load, Tier 0, cache hit, invalid YAML, Pin KPI Card, and chart fallback."""
    from agent import DiskCache as RealDiskCache

    fake_client = ReplayLLMClient(
        [
            BIPlan(
                status="ok",
                metric_used="custom",
                sql="SELECT category, status FROM orders LIMIT 5",
            )
        ]
    )
    class TempDiskCache(RealDiskCache):
        def __init__(self, _path=None) -> None:
            super().__init__(tmp_path / "app_cache.json")

    monkeypatch.setattr("agent.GeminiClient", lambda *args, **kwargs: fake_client)
    monkeypatch.setattr("agent.DiskCache", TempDiskCache)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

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

    # 3. Repeat question -> cache hit
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    resp2 = at.session_state["last_response"]
    assert resp2.cache_hit is True
    assert resp2.llm_calls == 0

    # 4. Pin KPI Card
    _click_button(at.button, "Pin KPI Card")
    at.run()
    assert not at.exception
    assert len(at.session_state["pinned_kpis"]) == 1

    # 5. Invalid YAML rejection
    at.sidebar.text_area[0].set_value("metrics:\n  bad: [unclosed")
    _click_button(at.sidebar.button, "Validate & Apply YAML")
    at.run()
    assert not at.exception
    assert len(at.sidebar.error) >= 1

    # 6. Chart fallback to table (multi-column non-chartable result -> table, no plotly exception)
    at.text_input[0].set_value("List sample order ids, categories, and statuses")
    _click_button(at.button, "Run Governed Query")
    at.run()
    assert not at.exception
    resp3 = at.session_state["last_response"]
    assert resp3.status == "ok"
    assert resp3.chart_spec["type"] == "table"
    assert len(at.dataframe) >= 1
