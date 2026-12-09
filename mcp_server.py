"""Governed BI MCP Server (official mcp 2.x SDK, stdio transport).

Exposes typed read-only BI tools reusing engine.py security guarantees:
- get_database_schema
- get_semantic_metrics
- execute_readonly_sql
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from engine import (
    ExecutionResult,
    load_and_validate_semantic_yaml,
    load_csvs_to_sqlite,
    resolve_writable_cache_dir,
)
from engine import (
    execute_readonly_sql as _execute_readonly_sql,
)
from engine import (
    get_database_schema as _get_database_schema,
)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = Path(os.getenv("BI_DB_PATH", str(resolve_writable_cache_dir() / "bi_mcp.db")))
DEFAULT_METRICS_PATH = Path(os.getenv("BI_METRICS_PATH", str(ROOT_DIR / "metrics.yaml")))


class SchemaOutput(BaseModel):
    tables: dict[str, Any] = Field(default_factory=dict)


class MetricsOutput(BaseModel):
    version: str
    global_rules: list[str]
    joins: list[dict[str, Any]]
    metrics: dict[str, dict[str, Any]]


def _ensure_default_db(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Ensure the SQLite DB exists by loading sample CSVs if missing."""
    if not db_path.exists():
        customers_csv = ROOT_DIR / "data" / "customers.csv"
        orders_csv = ROOT_DIR / "data" / "orders.csv"
        if customers_csv.exists() and orders_csv.exists():
            load_csvs_to_sqlite(
                {"customers.csv": customers_csv, "orders.csv": orders_csv},
                db_path,
            )
    return db_path


def create_mcp_server(
    db_path: Path = DEFAULT_DB_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> MCPServer:
    """Create and configure the governed BI MCPServer instance."""
    mcp = MCPServer("GovernedSemanticBI")

    @mcp.tool()
    def get_database_schema(sample_rows: int = 2) -> SchemaOutput:
        """Return SQLite table schemas, row counts, and truncated untrusted sample rows."""
        resolved_db = _ensure_default_db(db_path)
        schema = _get_database_schema(resolved_db, sample_rows=max(0, min(sample_rows, 5)))
        return SchemaOutput(tables=schema.get("tables", {}))

    @mcp.tool()
    def get_semantic_metrics() -> MetricsOutput:
        """Return governed semantic metrics, joins, and global business rules from metrics.yaml."""
        yaml_text = metrics_path.read_text(encoding="utf-8")
        cfg, _ = load_and_validate_semantic_yaml(yaml_text)
        return MetricsOutput(
            version=cfg.version,
            global_rules=cfg.global_rules,
            joins=[j.model_dump() for j in cfg.joins],
            metrics={k: v.model_dump() for k, v in cfg.metrics.items()},
        )

    @mcp.tool()
    def execute_readonly_sql(sql: str) -> ExecutionResult:
        """Validate, EXPLAIN, and execute a read-only SELECT/WITH SQL query."""
        resolved_db = _ensure_default_db(db_path)
        cfg = None
        if metrics_path.exists():
            cfg, _ = load_and_validate_semantic_yaml(metrics_path.read_text(encoding="utf-8"))
        return _execute_readonly_sql(resolved_db, sql, semantic_config=cfg)

    return mcp


mcp_server = create_mcp_server()

if __name__ == "__main__":
    mcp_server.run(transport="stdio")
