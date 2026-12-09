"""Tests for semantic layer loading, validation, and Tier 0 matching."""

from pathlib import Path

import pytest

from engine import (
    load_and_validate_semantic_yaml,
    match_tier0_metric,
    select_relevant_metrics,
)

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "metrics.yaml"


def test_load_default_metrics_yaml():
    text = METRICS_PATH.read_text(encoding="utf-8")
    cfg, cfg_hash = load_and_validate_semantic_yaml(text, available_tables={"orders", "customers"})
    assert len(cfg_hash) == 16
    assert set(cfg.metrics.keys()) == {"net_revenue", "aov", "order_count", "unique_customers"}
    assert len(cfg.joins) == 1
    assert cfg.joins[0].left_table == "orders"


def test_invalid_yaml_syntax_rejected():
    with pytest.raises(ValueError, match="Invalid YAML"):
        load_and_validate_semantic_yaml("metrics: [unclosed")


def test_forbidden_sql_in_yaml_rejected():
    bad_yaml = """
version: "1.0"
metrics:
  evil:
    description: "bad"
    sql_expression: "SUM(amount)"
    sql_template: "DROP TABLE orders"
    synonyms: ["evil"]
    tables: ["orders"]
"""
    with pytest.raises(ValueError, match="sql_template invalid"):
        load_and_validate_semantic_yaml(bad_yaml)


def test_unknown_table_in_yaml_rejected():
    bad_yaml = """
version: "1.0"
metrics:
  foo:
    description: "bad table"
    sql_expression: "COUNT(*)"
    sql_template: "SELECT COUNT(*) FROM missing_tbl"
    synonyms: ["foo"]
    tables: ["missing_tbl"]
"""
    with pytest.raises(ValueError, match="unknown table"):
        load_and_validate_semantic_yaml(bad_yaml, available_tables={"orders", "customers"})


def test_tier0_synonym_matching_and_grouping_bypass():
    cfg, _ = load_and_validate_semantic_yaml(METRICS_PATH.read_text(encoding="utf-8"))
    # Direct metric questions should match Tier 0
    m = match_tier0_metric("What is our net revenue?", cfg)
    assert m is not None and m[0] == "net_revenue"

    m2 = match_tier0_metric("Show me the average order value", cfg)
    assert m2 is not None and m2[0] == "aov"

    # Grouped/filtered questions must NOT hit ungrouped Tier 0 template
    assert match_tier0_metric("What is net revenue by category?", cfg) is None
    assert match_tier0_metric("Show net revenue per month", cfg) is None


def test_select_relevant_metrics_filters_to_question():
    cfg, _ = load_and_validate_semantic_yaml(METRICS_PATH.read_text(encoding="utf-8"))
    rel = select_relevant_metrics("What is our average order value by city?", cfg)
    assert "aov" in rel
    assert "net_revenue" in rel
    assert "unique_customers" not in rel
