"""Deterministic SQL safety, execution, semantic layer validation, and chart/insight generation."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sqlglot
import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlglot import exp
from sqlglot.errors import ParseError

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
DEFAULT_ROW_LIMIT = 200
DEFAULT_TIMEOUT_SECONDS = 2.0

logger = logging.getLogger(__name__)

FORBIDDEN_SQL_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "PRAGMA",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "REINDEX",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
    "RELEASE",
}

ALLOWED_SQLITE_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    ALLOWED_SQLITE_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


class JoinDefinition(BaseModel):
    left_table: str
    right_table: str
    left_key: str
    right_key: str
    join_type: str = "LEFT JOIN"
    description: str = ""


class DimensionDefinition(BaseModel):
    table: str
    column: str
    description: str = ""

    @field_validator("table", "column")
    @classmethod
    def _valid_ident(cls, v: str) -> str:
        return sanitize_identifier(v)


class MetricDefinition(BaseModel):
    description: str
    sql_expression: str
    sql_template: str
    synonyms: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    business_rules: list[str] = Field(default_factory=list)

    @field_validator("sql_expression", "sql_template")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("SQL field must not be empty")
        return v.strip()


class SemanticConfig(BaseModel):
    version: str = "1.0"
    time_column: str = "orders.order_date"
    global_rules: list[str] = Field(default_factory=list)
    joins: list[JoinDefinition] = Field(default_factory=list)
    dimensions: dict[str, DimensionDefinition] = Field(default_factory=dict)
    metrics: dict[str, MetricDefinition]


class ExecutionResult(BaseModel):
    ok: bool
    sql: str
    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    null_counts: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


def resolve_writable_cache_dir(preferred: Path | str | None = None) -> Path:
    """Return a writable cache directory, falling back to OS temp if local dir is read-only."""
    candidates: list[Path] = []
    if preferred is not None:
        candidates.append(Path(preferred))
    candidates.append(Path(__file__).resolve().parent / "cache")
    candidates.append(Path(tempfile.gettempdir()) / "governed_bi_cache")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def cleanup_stale_session_dbs(
    cache_dir: Path | str,
    keep_path: Path | str | None = None,
    max_age_seconds: int = 3600,
) -> int:
    """Remove stale per-session SQLite DBs and orphaned temp DB files."""
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        return 0
    keep_resolved = Path(keep_path).resolve() if keep_path else None
    now = time.time()
    removed = 0
    for pattern in ("app_bi_*.db", ".app_bi_*.tmp.db", ".*.tmp.db"):
        for item in cache_path.glob(pattern):
            try:
                if keep_resolved and item.resolve() == keep_resolved:
                    continue
                if (now - item.stat().st_mtime) >= max_age_seconds or ".tmp.db" in item.name:
                    item.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
    return removed


def quote_identifier(name: str) -> str:
    """Safely double-quote a SQLite identifier."""
    return '"' + str(name).replace('"', '""') + '"'


def sanitize_identifier(name: str) -> str:
    """Sanitize a table or column identifier to safe lowercase [a-z_][a-z0-9_]*."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid identifier: {name!r}")
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def sanitize_column_names(columns: list[Any]) -> list[str]:
    """Sanitize CSV column headers safely, handling empty/NaN headers and duplicates."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, raw_col in enumerate(columns):
        text = (
            ""
            if raw_col is None or (isinstance(raw_col, float) and pd.isna(raw_col))
            else str(raw_col).strip()
        )
        try:
            col = sanitize_identifier(text) if text else f"col_{idx}"
        except ValueError:
            col = f"col_{idx}"
        if col in seen:
            seen[col] += 1
            result.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            result.append(col)
    return result


def strip_markdown_fences(sql: str) -> str:
    """Remove Markdown code fences around SQL if present."""
    text = sql.strip()
    fence_match = re.match(r"^```(?:sql|sqlite)?\s*\n?(.*?)\n?```$", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _strip_sql_strings_and_comments(sql: str) -> str:
    """Replace string literals and comments with spaces for safe keyword/semicolon scanning."""
    # Remove -- line comments and /* */ block comments
    no_comments = re.sub(r"--[^\n]*", " ", sql)
    no_comments = re.sub(r"/\*.*?\*/", " ", no_comments, flags=re.DOTALL)
    # Replace single-quoted and double-quoted literals
    no_strings = re.sub(r"'(?:''|[^'])*'", " '' ", no_comments)
    no_strings = re.sub(r'"(?:""|[^"])*"', ' "" ', no_strings)
    return no_strings


def _get_approved_schema_map(db_path: Path) -> dict[str, set[str]]:
    """Return lowercase {table_name: {col_name, ...}} from the SQLite database."""
    schema = get_database_schema(db_path, sample_rows=0)
    return {
        tbl.lower(): {c["name"].lower() for c in info.get("columns", [])}
        for tbl, info in schema.get("tables", {}).items()
    }


def _validate_ast_against_schema(
    tree: exp.Expression,
    approved_schema: dict[str, set[str]],
) -> str | None:
    """Validate referenced tables and columns against approved_schema using SQLGlot AST."""
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}
    alias_to_table: dict[str, str] = {}
    referenced_base_tables: set[str] = set()

    for tbl in tree.find_all(exp.Table):
        tbl_name = (tbl.name or "").strip().lower()
        if not tbl_name:
            continue
        if tbl_name in cte_names:
            alias_to_table[(tbl.alias_or_name or tbl_name).lower()] = tbl_name
            continue
        if tbl_name not in approved_schema:
            return f"Unapproved or unknown table referenced: '{tbl.name}'."
        referenced_base_tables.add(tbl_name)
        alias_to_table[(tbl.alias_or_name or tbl_name).lower()] = tbl_name

    # Collect output aliases so ORDER BY / GROUP BY alias isn't flagged as unknown column
    select_aliases = {alias.alias.lower() for alias in tree.find_all(exp.Alias) if alias.alias}

    for col in tree.find_all(exp.Column):
        col_name = (col.name or "").strip().lower()
        if not col_name or col_name == "*":
            continue
        tbl_ref = (col.table or "").strip().lower()
        if tbl_ref:
            real_tbl = alias_to_table.get(tbl_ref, tbl_ref)
            if real_tbl in cte_names:
                continue
            if real_tbl not in approved_schema:
                return f"Unknown table alias or table '{col.table}' in column '{col.table}.{col.name}'."
            if col_name not in approved_schema[real_tbl]:
                return f"Unknown column '{col.name}' on table '{real_tbl}'."
        else:
            if cte_names or not referenced_base_tables:
                continue
            if col_name in select_aliases:
                continue
            if not any(col_name in approved_schema[t] for t in referenced_base_tables):
                return f"Unknown column '{col.name}'."
    return None


_ALLOWED_AST_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)
_FORBIDDEN_AST_TYPES = tuple(
    t
    for t in (
        getattr(exp, name, None)
        for name in (
            "Insert",
            "Update",
            "Delete",
            "Drop",
            "Create",
            "Alter",
            "Pragma",
            "Command",
            "Transaction",
            "Commit",
            "Rollback",
            "Set",
            "Merge",
            "TruncateTable",
            "Attach",
            "Detach",
        )
    )
    if t is not None
)


def validate_sql_safety(
    sql: str,
    approved_schema: dict[str, set[str]] | None = None,
) -> tuple[bool, str, str]:
    """Deterministically validate via SQLGlot AST + keyword scan that SQL is a single read-only SELECT/WITH.

    Returns (is_valid, sanitized_sql_or_original, error_message).
    """
    if not sql or not sql.strip():
        return False, "", "SQL query is empty."

    cleaned = strip_markdown_fences(sql)
    cleaned = re.sub(r";\s*$", "", cleaned).strip()
    if not cleaned:
        return False, "", "SQL query is empty."

    scanned = _strip_sql_strings_and_comments(cleaned)

    # Reject multiple statements
    if ";" in scanned:
        return False, cleaned, "Multiple SQL statements are not allowed."

    # Reject forbidden write/DDL/admin keywords (defense in depth)
    tokens = set(re.findall(r"\b[A-Za-z_]+\b", scanned.upper()))
    found_forbidden = sorted(tokens & FORBIDDEN_SQL_KEYWORDS)
    if found_forbidden:
        return False, cleaned, f"Forbidden SQL keyword(s) detected: {', '.join(found_forbidden)}."

    # Parse with SQLGlot (dialect="sqlite")
    try:
        statements = [s for s in sqlglot.parse(cleaned, read="sqlite") if s is not None]
    except ParseError as exc:
        return False, cleaned, f"Malformed SQL syntax: {exc}"

    if len(statements) != 1:
        return False, cleaned, "Only a single SELECT or WITH (CTE) statement is allowed."

    tree = statements[0]
    if not isinstance(tree, _ALLOWED_AST_ROOTS):
        return False, cleaned, "Only single SELECT or WITH (CTE) statements are allowed."

    for node in tree.walk():
        if _FORBIDDEN_AST_TYPES and isinstance(node, _FORBIDDEN_AST_TYPES):
            return False, cleaned, f"Forbidden SQL operation detected: {type(node).__name__}."

    if approved_schema is not None:
        schema_err = _validate_ast_against_schema(tree, approved_schema)
        if schema_err:
            return False, cleaned, schema_err

    return True, cleaned, ""


def ensure_limit(sql: str, default_limit: int = DEFAULT_ROW_LIMIT) -> str:
    """Add LIMIT <default_limit> via SQLGlot AST if the outer query has no LIMIT clause."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        if tree.args.get("limit") is None:
            tree = tree.limit(int(default_limit))
            return tree.sql(dialect="sqlite")
        return sql
    except ParseError:
        scanned = _strip_sql_strings_and_comments(sql).upper()
        if re.search(r"\bLIMIT\b", scanned):
            return sql
        return f"{sql}\nLIMIT {int(default_limit)}"


def load_csvs_to_sqlite(
    csv_sources: dict[str, bytes | Path],
    db_path: Path | str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> dict[str, Any]:
    """Load CSV files/bytes into SQLite atomically with sanitized table & column names.

    Builds the database in a temporary file and atomically swaps it into ``db_path``
    so concurrent sessions or reruns never collide on ``CREATE TABLE``.
    Returns metadata dict including dataset_hash and per-table row counts.
    """
    if not csv_sources:
        raise ValueError("No CSV sources provided.")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    tables_info: dict[str, Any] = {}

    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=db_path.parent,
        prefix=f".{db_path.stem}_",
        suffix=".tmp.db",
    )
    os.close(tmp_fd)
    tmp_db_path = Path(tmp_name)

    try:
        conn = sqlite3.connect(tmp_db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA journal_mode = DELETE")
            with conn:
                for raw_name, source in sorted(csv_sources.items()):
                    table_name = sanitize_identifier(Path(raw_name).stem)
                    if table_name in tables_info:
                        raise ValueError(
                            f"Duplicate sanitized table name '{table_name}' from CSV {raw_name!r}."
                        )
                    raw_bytes = source.read_bytes() if isinstance(source, Path) else source

                    if len(raw_bytes) > max_bytes:
                        raise ValueError(
                            f"File {raw_name!r} exceeds max upload size of {max_bytes // (1024 * 1024)} MB."
                        )
                    if not raw_bytes.strip():
                        raise ValueError(f"CSV {raw_name!r} is empty.")

                    try:
                        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
                    except UnicodeDecodeError:
                        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
                    except pd.errors.EmptyDataError as exc:
                        raise ValueError(f"CSV {raw_name!r} has no readable columns or rows.") from exc

                    if len(df.columns) == 0:
                        raise ValueError(f"CSV {raw_name!r} has no columns.")

                    df.columns = sanitize_column_names(list(df.columns))

                    try:
                        df.to_sql(table_name, conn, if_exists="replace", index=False)
                    except sqlite3.OperationalError as exc:
                        logger.error(
                            "SQLite OperationalError during ingestion: table=%s cols=%d err=%s",
                            table_name,
                            len(df.columns),
                            exc,
                        )
                        raise

                    hasher.update(table_name.encode("utf-8"))
                    hasher.update(raw_bytes)
                    tables_info[table_name] = {
                        "rows": int(len(df)),
                        "column_count": int(len(df.columns)),
                        "columns": list(df.columns),
                        "null_counts": {str(c): int(df[c].isna().sum()) for c in df.columns},
                        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
                    }
        finally:
            conn.close()

        for attempt in range(5):
            try:
                os.replace(tmp_db_path, db_path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        if tmp_db_path.exists():
            try:
                tmp_db_path.unlink()
            except OSError:
                pass

    return {
        "dataset_hash": hasher.hexdigest()[:16],
        "tables": tables_info,
    }


def get_database_schema(db_path: Path | str, sample_rows: int = 2, max_str_len: int = 40) -> dict[str, Any]:
    """Inspect SQLite schema and return compact schema + truncated untrusted sample rows."""
    db_path = Path(db_path)
    if not db_path.exists():
        return {"tables": {}}

    schema: dict[str, Any] = {"tables": {}}
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        for tbl in tables:
            q_tbl = quote_identifier(tbl)
            cols_info = conn.execute(f"PRAGMA table_info({q_tbl})").fetchall()
            columns = [{"name": r[1], "type": r[2] or "TEXT"} for r in cols_info]
            row_count = conn.execute(f"SELECT COUNT(*) FROM {q_tbl}").fetchone()[0]
            raw_samples = conn.execute(f"SELECT * FROM {q_tbl} LIMIT ?", (sample_rows,)).fetchall()
            col_names = [c["name"] for c in columns]
            samples = []
            for row in raw_samples:
                sample_dict: dict[str, Any] = {}
                for k, v in zip(col_names, row):
                    if isinstance(v, str) and len(v) > max_str_len:
                        sample_dict[k] = v[:max_str_len] + "..."
                    else:
                        sample_dict[k] = v
                samples.append(sample_dict)

            one_liner = f"{tbl}(" + ", ".join(f"{c['name']} {c['type']}" for c in columns) + ")"
            schema["tables"][tbl] = {
                "columns": columns,
                "row_count": int(row_count),
                "sample_rows": samples,
                "one_liner": one_liner,
            }
    finally:
        conn.close()
    return schema


def load_and_validate_semantic_yaml(
    yaml_text: str,
    available_tables: set[str] | None = None,
    available_schema: dict[str, set[str]] | None = None,
) -> tuple[SemanticConfig, str]:
    """Parse and validate metrics.yaml schema, sql_templates, and dimension mappings."""
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError("Semantic YAML must be a mapping at top level.")

    try:
        config = SemanticConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Semantic schema validation failed: {exc}") from exc

    if available_schema is not None and available_tables is None:
        available_tables = set(available_schema.keys())

    for metric_name, metric in config.metrics.items():
        ok, _, err = validate_sql_safety(metric.sql_template, approved_schema=available_schema)
        if not ok:
            raise ValueError(f"Metric '{metric_name}' sql_template invalid: {err}")

        expr_scanned = _strip_sql_strings_and_comments(metric.sql_expression)
        if ";" in expr_scanned:
            raise ValueError(f"Metric '{metric_name}' sql_expression must not contain ';'.")
        expr_tokens = set(re.findall(r"\b[A-Za-z_]+\b", expr_scanned.upper()))
        bad_expr = sorted(expr_tokens & FORBIDDEN_SQL_KEYWORDS)
        if bad_expr:
            raise ValueError(
                f"Metric '{metric_name}' sql_expression contains forbidden keyword(s): {', '.join(bad_expr)}"
            )

        if available_tables is not None:
            for tbl in metric.tables:
                if tbl not in available_tables:
                    raise ValueError(f"Metric '{metric_name}' references unknown table '{tbl}'.")

    if available_tables is not None:
        for join in config.joins:
            if join.left_table not in available_tables or join.right_table not in available_tables:
                raise ValueError(f"Join {join.left_table}->{join.right_table} references unknown table.")

    for dim_name, dim in config.dimensions.items():
        if available_tables is not None and dim.table not in available_tables:
            raise ValueError(f"Dimension '{dim_name}' references unknown table '{dim.table}'.")
        if available_schema is not None and dim.table in available_schema:
            if dim.column not in available_schema[dim.table]:
                raise ValueError(
                    f"Dimension '{dim_name}' references unknown column '{dim.table}.{dim.column}'."
                )

    config_hash = hashlib.sha256(yaml_text.encode("utf-8")).hexdigest()[:16]
    return config, config_hash


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


_GROUPING_OR_FILTER_HINTS = (
    " by ",
    " per ",
    " each ",
    " over time",
    " monthly",
    " weekly",
    " daily",
    " trend",
    " breakdown",
    " top ",
    " bottom ",
    " compare",
    " vs ",
    " versus ",
    " city",
    " category",
    " segment",
    " month",
    " customer ",
    " where ",
    " only ",
    " for ",
    " in ",
)


def match_tier0_metric(
    question: str,
    config: SemanticConfig,
) -> tuple[str, MetricDefinition] | None:
    """Match a simple metric question to a Tier 0 sql_template using synonyms."""
    norm_q = _normalize_text(question)
    if not norm_q:
        return None

    padded_q = f" {norm_q} "
    # Do not route to ungrouped Tier 0 template if user asks for grouping/filtering/time breakdown
    if any(hint in padded_q for hint in _GROUPING_OR_FILTER_HINTS):
        return None

    best_match: tuple[int, str, MetricDefinition] | None = None
    for name, metric in config.metrics.items():
        candidates = [name.replace("_", " ")] + list(metric.synonyms)
        for syn in candidates:
            norm_syn = _normalize_text(syn)
            if not norm_syn:
                continue
            if norm_q == norm_syn or f" {norm_syn} " in padded_q:
                score = len(norm_syn)
                if best_match is None or score > best_match[0]:
                    best_match = (score, name, metric)

    if best_match is None:
        return None
    return best_match[1], best_match[2]


_STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "who",
    "how",
    "many",
    "much",
    "show",
    "me",
    "give",
    "get",
    "by",
    "per",
    "for",
    "of",
    "in",
    "on",
    "to",
    "from",
    "with",
    "at",
    "our",
    "my",
    "all",
    "and",
    "or",
}


def select_relevant_metrics(
    question: str,
    config: SemanticConfig,
) -> dict[str, MetricDefinition]:
    """Select only metric definitions relevant to the question for compact prompting."""
    norm_q = _normalize_text(question)
    q_words = set(norm_q.split()) - _STOP_WORDS
    relevant: dict[str, MetricDefinition] = {}

    for name, metric in config.metrics.items():
        haystack = _normalize_text(" ".join([name.replace("_", " ")] + metric.synonyms))
        h_words = set(haystack.split()) - _STOP_WORDS
        if any(syn and _normalize_text(syn) in norm_q for syn in metric.synonyms):
            relevant[name] = metric
        elif q_words & h_words:
            relevant[name] = metric

    # Also include net_revenue/order_count if AOV is relevant (dependency clarity)
    if "aov" in relevant:
        for dep in ("net_revenue", "order_count"):
            if dep in config.metrics and dep not in relevant:
                relevant[dep] = config.metrics[dep]

    return relevant or dict(config.metrics)


def _heuristic_sql_checks(sql: str, config: SemanticConfig | None) -> list[str]:
    """Run non-blocking heuristic checks (clearly labeled heuristic, not formal proof)."""
    warnings: list[str] = []
    upper = _strip_sql_strings_and_comments(sql).upper()

    # HEURISTIC: join double-counting check
    if " JOIN " in upper and "SUM(" in upper and "DISTINCT" not in upper:
        warnings.append(
            "HEURISTIC: Query joins tables with SUM() without DISTINCT; verify no 1-to-many double-counting."
        )

    # HEURISTIC: metric-definition compliance check (cancelled orders & NULLs)
    if config and ("AMOUNT" in upper or "REVENUE" in upper) and "STATUS" not in upper:
        warnings.append(
            "HEURISTIC: Query references amount/revenue without filtering or checking order status (cancelled orders rule)."
        )

    return warnings


def _check_declared_joins(sql: str, config: SemanticConfig | None) -> str | None:
    """Deterministically verify that any JOIN ON clause uses declared join relationships."""
    if not config or not config.joins:
        return None
    scanned = _strip_sql_strings_and_comments(sql)
    if not re.search(r"\bJOIN\b", scanned, re.IGNORECASE):
        return None

    # Allow if at least one declared join key pair appears in ON clause
    on_clauses = re.findall(
        r"\bJOIN\b\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+(?:AS\s+)?[A-Za-z_][A-Za-z0-9_]*)?\s+ON\s+(.+?)(?=\bWHERE\b|\bGROUP\b|\bORDER\b|\bLIMIT\b|\bJOIN\b|$)",
        scanned,
        re.IGNORECASE | re.DOTALL,
    )
    if not on_clauses:
        return None

    declared_pairs = {(j.left_key.lower(), j.right_key.lower()) for j in config.joins} | {
        (j.right_key.lower(), j.left_key.lower()) for j in config.joins
    }
    for _, on_expr in on_clauses:
        eq_matches = re.findall(
            r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)",
            on_expr,
        )
        if eq_matches:
            for _, col1, _, col2 in eq_matches:
                if (col1.lower(), col2.lower()) not in declared_pairs:
                    return f"Undeclared join condition on ({col1} = {col2})."
    return None


def execute_readonly_sql(
    db_path: Path | str,
    sql: str,
    semantic_config: SemanticConfig | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    row_limit: int = DEFAULT_ROW_LIMIT,
) -> ExecutionResult:
    """Validate, EXPLAIN, and execute a read-only SQL query against SQLite."""
    t0 = time.perf_counter()
    db_path = Path(db_path)
    if not db_path.exists():
        return ExecutionResult(ok=False, sql=sql, error="Database file not found.")

    approved_schema = _get_approved_schema_map(db_path)
    ok, cleaned_sql, err = validate_sql_safety(sql, approved_schema=approved_schema)
    if not ok:
        return ExecutionResult(
            ok=False,
            sql=cleaned_sql or sql,
            error=err,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    final_sql = ensure_limit(cleaned_sql, default_limit=row_limit)

    join_err = _check_declared_joins(final_sql, semantic_config)
    if join_err:
        return ExecutionResult(
            ok=False,
            sql=final_sql,
            error=join_err,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    warnings = _heuristic_sql_checks(final_sql, semantic_config)

    def _authorizer(action: int, arg1: Any, arg2: Any, db_name: Any, trigger: Any) -> int:
        if action in ALLOWED_SQLITE_ACTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    except sqlite3.Error as exc:
        return ExecutionResult(
            ok=False,
            sql=final_sql,
            error=f"Database connection error: {exc}",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    try:
        start_exec = time.monotonic()

        def _progress_handler() -> int:
            if (time.monotonic() - start_exec) > timeout_seconds:
                return 1
            return 0

        conn.set_progress_handler(_progress_handler, 5000)
        conn.set_authorizer(_authorizer)

        # Deterministic EXPLAIN check (validates tables, columns, syntax)
        conn.execute(f"EXPLAIN {final_sql}")

        cursor = conn.execute(final_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(row_limit)
        rows = [dict(zip(columns, r)) for r in fetched]

        null_counts = {col: sum(1 for row in rows if row.get(col) is None) for col in columns}
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return ExecutionResult(
            ok=True,
            sql=final_sql,
            rows=rows,
            columns=columns,
            row_count=len(rows),
            null_counts=null_counts,
            latency_ms=latency_ms,
            warnings=warnings,
        )
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            msg = f"Query exceeded timeout of {timeout_seconds}s."
        return ExecutionResult(
            ok=False,
            sql=final_sql,
            error=msg,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            warnings=warnings,
        )
    except sqlite3.Error as exc:
        return ExecutionResult(
            ok=False,
            sql=final_sql,
            error=str(exc),
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            warnings=warnings,
        )
    finally:
        conn.close()


def _is_date_column(series: pd.Series, col_name: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    name_lower = col_name.lower()
    if any(k in name_lower for k in ("date", "month", "week", "day", "year")):
        sample = series.dropna().astype(str).head(5)
        if not sample.empty and sample.str.match(r"^\d{4}-\d{2}").all():
            return True
    return False


def choose_chart_spec(df: pd.DataFrame) -> dict[str, Any]:
    """Deterministically choose chart type and columns from a result DataFrame."""
    if df is None or df.empty or len(df) < 2:
        return {"type": "table"}

    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not df[c].dropna().empty
    ]
    date_cols = [c for c in df.columns if _is_date_column(df[c], str(c))]
    cat_cols = [
        c for c in df.columns if c not in numeric_cols and c not in date_cols and not df[c].dropna().empty
    ]

    if date_cols and numeric_cols:
        return {"type": "line", "x": date_cols[0], "y": numeric_cols[0]}
    if cat_cols and numeric_cols:
        return {"type": "bar", "x": cat_cols[0], "y": numeric_cols[0]}
    if len(numeric_cols) >= 2:
        return {"type": "scatter", "x": numeric_cols[0], "y": numeric_cols[1]}
    return {"type": "table"}


_PALETTE = ["#0F766E", "#0284C7", "#14B8A6", "#38BDF8"]


def humanize_label(name: str) -> str:
    """Convert snake_case identifiers into readable display labels."""
    if name.lower() == "aov":
        return "AOV"
    return " ".join(part.capitalize() for part in str(name).replace("-", "_").split("_") if part)


def check_metric_schema_compatibility(
    semantic_cfg: SemanticConfig | None,
    dataset_meta: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically check which governed metrics are supported by loaded tables/columns."""
    if semantic_cfg is None:
        return {"available": [], "unavailable": {}}

    tables = dataset_meta.get("tables", {})
    available: list[str] = []
    unavailable: dict[str, str] = {}

    for m_name, m_def in semantic_cfg.metrics.items():
        missing_tables = [t for t in m_def.tables if t not in tables]
        if missing_tables:
            unavailable[m_name] = f"missing table(s): {', '.join(missing_tables)}"
            continue

        # Check explicit table.column references in sql_expression / sql_template
        refs = re.findall(
            r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b",
            f"{m_def.sql_expression} {m_def.sql_template}",
        )
        missing_cols: list[str] = []
        for tbl, col in refs:
            if tbl in tables:
                tbl_cols = set(tables[tbl].get("columns", []))
                if col not in tbl_cols and f"{tbl}.{col}" not in missing_cols:
                    missing_cols.append(f"{tbl}.{col}")
        if missing_cols:
            unavailable[m_name] = f"missing column(s): {', '.join(missing_cols)}"
        else:
            available.append(m_name)

    return {"available": available, "unavailable": unavailable}


def generate_example_questions(
    semantic_cfg: SemanticConfig | None,
    dataset_meta: dict[str, Any],
    max_questions: int = 6,
) -> list[str]:
    """Generate schema-aware clickable example questions without any LLM calls."""
    tables = dataset_meta.get("tables", {})
    compat = check_metric_schema_compatibility(semantic_cfg, dataset_meta)
    avail_metrics = compat["available"]
    questions: list[str] = []

    if semantic_cfg is not None and avail_metrics:
        for m_name in avail_metrics:
            m_def = semantic_cfg.metrics[m_name]
            phrase = m_def.synonyms[0] if m_def.synonyms else humanize_label(m_name).lower()
            q = f"What is our {phrase}?" if "count" not in m_name else f"How many {phrase} do we have?"
            if q not in questions:
                questions.append(q)
            if len(questions) >= 3:
                break

        # Add grouped / trend questions using actual categorical/date columns in schema
        primary_metric = avail_metrics[0]
        primary_label = humanize_label(primary_metric).lower()
        for tbl_name, info in tables.items():
            cols = info.get("columns", [])
            dtypes = info.get("dtypes", {})
            for col in cols:
                col_l = col.lower()
                if any(k in col_l for k in ("date", "month")) and len(questions) < max_questions:
                    q = f"Show monthly {primary_label} trend"
                    if q not in questions:
                        questions.append(q)
                elif (
                    col_l not in ("id", "name", "status")
                    and not col_l.endswith("_id")
                    and "object" in str(dtypes.get(col, "object")).lower()
                    or "str" in str(dtypes.get(col, "")).lower()
                ):
                    if (
                        col_l in ("category", "city", "segment", "region", "country", "department")
                        and len(questions) < max_questions
                    ):
                        q = f"Show {primary_label} by {col.replace('_', ' ')}"
                        if q not in questions:
                            questions.append(q)

    # Fallback for custom uploaded schemas where governed metrics do not apply
    if not questions and tables:
        for tbl_name, info in tables.items():
            cols = info.get("columns", [])
            dtypes = info.get("dtypes", {})
            questions.append(f"How many rows are in {tbl_name}?")
            num_cols = [c for c in cols if any(t in str(dtypes.get(c, "")).lower() for t in ("int", "float"))]
            cat_cols = [c for c in cols if c not in num_cols and not c.endswith("_id")]
            if num_cols and cat_cols and len(questions) < max_questions:
                questions.append(f"Show total {num_cols[0]} by {cat_cols[0]}")
            if len(questions) >= max_questions:
                break

    return questions[:max_questions]


def build_plotly_figure(df: pd.DataFrame, chart_spec: dict[str, Any]) -> go.Figure | None:
    """Build a Plotly figure if chart_spec is valid for df, else return None."""
    chart_type = chart_spec.get("type", "table")
    if chart_type == "table" or df is None or df.empty:
        return None

    x_col = chart_spec.get("x")
    y_col = chart_spec.get("y")
    if not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
        return None

    plot_df = df.dropna(subset=[x_col, y_col])
    if plot_df.empty:
        return None

    x_label = humanize_label(str(x_col))
    y_label = humanize_label(str(y_col))
    labels = {x_col: x_label, y_col: y_label}

    if chart_type == "line":
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            markers=True,
            title=f"{y_label} over {x_label}",
            labels=labels,
            template="plotly_white",
            color_discrete_sequence=_PALETTE,
        )
    elif chart_type == "bar":
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            title=f"{y_label} by {x_label}",
            labels=labels,
            template="plotly_white",
            color_discrete_sequence=_PALETTE,
        )
    elif chart_type == "scatter":
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            title=f"{y_label} vs {x_label}",
            labels=labels,
            template="plotly_white",
            color_discrete_sequence=_PALETTE,
        )
    else:
        return None

    fig.update_layout(margin=dict(l=24, r=24, t=48, b=24))
    return fig


def generate_grounded_insight(df: pd.DataFrame, metric_used: str | None = None) -> str:
    """Generate a deterministic insight stating only facts present in the returned rows."""
    if df is None or df.empty:
        return "Query returned 0 rows. No matching records were found for this filter."

    prefix = f"[{metric_used}] " if metric_used else ""
    if len(df) == 1 and len(df.columns) == 1:
        col = df.columns[0]
        val = df.iloc[0, 0]
        if pd.isna(val):
            return f"{prefix}{col} is NULL (no non-null values or division by zero)."
        return f"{prefix}{col} is {val}."

    if len(df) == 1:
        parts = [f"{col}={df.iloc[0][col]}" for col in df.columns[:5]]
        return f"{prefix}Returned 1 row: {', '.join(parts)}."

    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not df[c].dropna().empty
    ]
    label_cols = [c for c in df.columns if c not in numeric_cols]

    if numeric_cols:
        num_col = numeric_cols[0]
        valid = df.dropna(subset=[num_col])
        max_idx = valid[num_col].idxmax()
        min_idx = valid[num_col].idxmin()
        max_val = valid.loc[max_idx, num_col]
        min_val = valid.loc[min_idx, num_col]
        total_val = round(float(valid[num_col].sum()), 2)
        if label_cols:
            lbl = label_cols[0]
            max_lbl = valid.loc[max_idx, lbl]
            min_lbl = valid.loc[min_idx, lbl]
            return (
                f"{prefix}Returned {len(df)} rows. "
                f"Highest {num_col}: {max_lbl} ({max_val}); lowest: {min_lbl} ({min_val}); sum: {total_val}."
            )
        return f"{prefix}Returned {len(df)} rows. {num_col} ranges from {min_val} to {max_val} (sum: {total_val})."

    return f"{prefix}Returned {len(df)} rows across {len(df.columns)} column(s)."


def build_dataset_overview(
    db_path: Path | str,
    semantic_cfg: SemanticConfig | None = None,
) -> dict[str, Any]:
    """Build a deterministic dataset overview from SQLite schema, stats, and semantic layer (0 LLM calls)."""
    db_path = Path(db_path)
    if not db_path.exists():
        return {
            "rows": [],
            "columns": [],
            "summary": "No dataset is currently loaded.",
            "available_metrics": [],
            "unavailable_metrics": {},
            "example_questions": [],
        }

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    table_rows: list[dict[str, Any]] = []
    meta_tables: dict[str, Any] = {}
    detail_parts: list[str] = []

    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        for tbl in tables:
            q_tbl = quote_identifier(tbl)
            cols_info = conn.execute(f"PRAGMA table_info({q_tbl})").fetchall()
            col_names = [r[1] for r in cols_info]
            col_types = {r[1]: (r[2] or "TEXT") for r in cols_info}
            row_count = int(conn.execute(f"SELECT COUNT(*) FROM {q_tbl}").fetchone()[0])

            date_ranges: list[str] = []
            distinct_summaries: list[str] = []

            for col in col_names:
                q_col = quote_identifier(col)
                col_l = col.lower()
                ctype = col_types[col].upper()

                if any(k in col_l for k in ("date", "month", "year")):
                    min_v, max_v = conn.execute(
                        f"SELECT MIN({q_col}), MAX({q_col}) FROM {q_tbl} WHERE {q_col} IS NOT NULL"
                    ).fetchone()
                    if min_v is not None and max_v is not None:
                        date_ranges.append(f"{col}: {min_v} to {max_v}")
                elif (
                    ("TEXT" in ctype or "CHAR" in ctype or ctype == "")
                    and col_l != "name"
                    and not col_l.endswith("_id")
                ):
                    cnt_row = conn.execute(
                        f"SELECT COUNT(DISTINCT {q_col}) FROM {q_tbl} WHERE {q_col} IS NOT NULL"
                    ).fetchone()
                    n_dist = int(cnt_row[0]) if cnt_row else 0
                    if 0 < n_dist <= 10 or col_l in ("category", "city", "segment", "status"):
                        vals = [
                            str(r[0])
                            for r in conn.execute(
                                f"SELECT DISTINCT {q_col} FROM {q_tbl} WHERE {q_col} IS NOT NULL ORDER BY {q_col} LIMIT 10"
                            ).fetchall()
                        ]
                        if vals:
                            distinct_summaries.append(f"{col} ({', '.join(vals)})")

            meta_tables[tbl] = {
                "rows": row_count,
                "column_count": len(col_names),
                "columns": col_names,
                "dtypes": {
                    c: (
                        "int64"
                        if "INT" in col_types[c].upper()
                        else "float64"
                        if "REAL" in col_types[c].upper() or "FLOAT" in col_types[c].upper()
                        else "object"
                    )
                    for c in col_names
                },
            }
            cols_typed = ", ".join(f"{c} ({col_types[c]})" for c in col_names)
            table_rows.append(
                {
                    "table": tbl,
                    "rows": row_count,
                    "columns": cols_typed,
                    "date_range": "; ".join(date_ranges) or "N/A",
                    "distinct_values": "; ".join(distinct_summaries) or "N/A",
                }
            )
            tbl_desc = f"**{tbl}** ({row_count:,} rows): {cols_typed}"
            if date_ranges:
                tbl_desc += f" | Dates: {'; '.join(date_ranges)}"
            if distinct_summaries:
                tbl_desc += f" | Values: {'; '.join(distinct_summaries)}"
            detail_parts.append(tbl_desc)
    finally:
        conn.close()

    dataset_meta = {"tables": meta_tables}
    compat = check_metric_schema_compatibility(semantic_cfg, dataset_meta)
    avail = compat["available"]
    unavail = compat["unavailable"]
    examples = generate_example_questions(semantic_cfg, dataset_meta, max_questions=6)

    summary_lines = [
        f"Loaded {len(table_rows)} table(s): " + " ; ".join(detail_parts) + ".",
        "Available governed metrics: " + (", ".join(avail) if avail else "None") + ".",
    ]
    if unavail:
        unavail_str = "; ".join(f"{m} ({why})" for m, why in unavail.items())
        summary_lines.append(f"Unavailable metrics (missing columns/tables): {unavail_str}.")
    if examples:
        summary_lines.append("Try asking: " + " | ".join(examples[:6]))

    return {
        "rows": table_rows,
        "columns": list(table_rows[0].keys()) if table_rows else [],
        "summary": " ".join(summary_lines),
        "available_metrics": avail,
        "unavailable_metrics": unavail,
        "example_questions": examples,
    }
