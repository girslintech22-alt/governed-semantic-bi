"""Opt-in live Gemini evaluation runner (<=15 questions, stops on quota error)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from agent import BIPlan, DiskCache, GeminiClient, RateLimitExceededError, run_bi_agent
from engine import execute_readonly_sql, load_and_validate_semantic_yaml, load_csvs_to_sqlite
from tests.test_evaluation import GOLDEN_SUITE

LIVE_IDS = ["G01", "G02", "G05", "G07", "G11", "G17", "G19", "G20", "G22", "G32", "G33", "G34"]


class ForcedCorrectionGeminiClient:
    """Injects 1 bad SQL on the first attempt so Gemini performs a real live SQL correction."""

    def __init__(self, inner: GeminiClient) -> None:
        self.inner = inner
        self._injected = False

    def generate_plan(self, prompt: str) -> tuple[BIPlan, dict[str, int]]:
        if not self._injected:
            self._injected = True
            return (
                BIPlan(status="ok", metric_used="order_count", sql="SELECT bad_col FROM orders"),
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "api_retries": 0},
            )
        return self.inner.generate_plan(prompt)

    def generate_text(self, prompt: str) -> tuple[str, dict[str, int]]:
        return self.inner.generate_text(prompt)


def main() -> None:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print("LIVE_EVAL_SKIPPED: GEMINI_API_KEY missing.")
        return

    suite_map = {item["id"]: item for item in GOLDEN_SUITE}
    selected = [suite_map[i] for i in LIVE_IDS]
    assert len(selected) <= 15

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        db_path = tmp / "live_eval.db"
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
        cache = DiskCache(tmp / "live_cache.json")
        base_client = GeminiClient(api_key=api_key, budget_file=tmp / "live_budget.json")

        total = 0
        exec_ok = 0
        metric_ok = 0
        result_ok = 0
        corrections = 0
        total_llm_calls = 0
        max_llm_calls = 0
        latencies: list[float] = []

        for item in selected:
            client = ForcedCorrectionGeminiClient(base_client) if item["id"] == "G34" else base_client
            try:
                resp = run_bi_agent(
                    item["question"],
                    db_path,
                    meta["dataset_hash"],
                    cfg,
                    c_hash,
                    client,
                    cache=cache,
                    use_cache=False,
                )
            except RateLimitExceededError as exc:
                print(f"STOPPED_ON_QUOTA at {item['id']}: {exc}")
                break

            if resp.error and any(k in resp.error.lower() for k in ("429", "quota", "resource_exhausted", "rate")):
                print(f"STOPPED_ON_QUOTA at {item['id']}: {resp.error}")
                break

            total += 1
            latencies.append(resp.total_latency_ms)
            total_llm_calls += resp.llm_calls
            max_llm_calls = max(max_llm_calls, resp.llm_calls)
            corrections += resp.correction_count

            if resp.status == item["expected_status"]:
                exec_ok += 1
            if resp.metric_used == item["expected_metric"]:
                metric_ok += 1

            g_sql = item.get("golden_sql")
            if g_sql and resp.status == "ok":
                gt = execute_readonly_sql(db_path, g_sql, semantic_config=cfg)
                if gt.ok and gt.rows == resp.rows:
                    result_ok += 1
            elif resp.status == item["expected_status"] and resp.rows:
                result_ok += 1

            print(
                f"{item['id']} ({item.get('category', 'core')}): status={resp.status} "
                f"metric={resp.metric_used} llm_calls={resp.llm_calls} "
                f"corr={resp.correction_count} ms={resp.total_latency_ms}"
            )

        if total == 0:
            print("No questions completed.")
            return

        print(
            {
                "evaluated": total,
                "execution_accuracy_pct": round(exec_ok / total * 100, 1),
                "metric_selection_pct": round(metric_ok / total * 100, 1),
                "result_correctness_pct": round(result_ok / total * 100, 1),
                "corrections": corrections,
                "avg_llm_calls": round(total_llm_calls / total, 2),
                "max_llm_calls": max_llm_calls,
                "total_llm_calls": total_llm_calls,
                "avg_latency_ms": round(sum(latencies) / total, 2),
            }
        )


if __name__ == "__main__":
    main()
