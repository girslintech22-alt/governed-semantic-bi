"""Optional Langfuse observability with strict redaction of sample rows and result values."""

from __future__ import annotations

import os
import re
from typing import Any


def redact_prompt_samples(prompt: str) -> str:
    """Strip <untrusted_data> sample rows from prompts before sending to Langfuse."""
    return re.sub(
        r"<untrusted_data>.*?</untrusted_data>",
        "<untrusted_data>[REDACTED]</untrusted_data>",
        prompt,
        flags=re.DOTALL,
    )


class LangfuseTracer:
    """No-op-safe Langfuse wrapper. Never sends row values or sample rows; never raises."""

    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
    ) -> None:
        self.public_key = (public_key or os.getenv("LANGFUSE_PUBLIC_KEY", "")).strip()
        self.secret_key = (secret_key or os.getenv("LANGFUSE_SECRET_KEY", "")).strip()
        self.host = (host or os.getenv("LANGFUSE_HOST", "") or os.getenv("LANGFUSE_BASE_URL", "")).strip()
        self._client: Any = None
        self.enabled = bool(self.public_key and self.secret_key)

        if self.enabled:
            try:
                from langfuse import Langfuse

                kwargs: dict[str, Any] = {
                    "public_key": self.public_key,
                    "secret_key": self.secret_key,
                }
                if self.host:
                    kwargs["host"] = self.host
                self._client = Langfuse(**kwargs)
            except Exception:
                self._client = None
                self.enabled = False

    def record_query_trace(
        self,
        *,
        question: str,
        status: str,
        metric_used: str | None,
        dimensions_used: list[str] | None = None,
        llm_calls: int = 0,
        tokens_used: int = 0,
        correction_count: int = 0,
        total_latency_ms: float = 0.0,
        steps: list[dict[str, Any]] | None = None,
        error: str | None = None,
        estimated_cost_usd: float | None = None,
    ) -> None:
        """Emit a redacted trace containing only schema/metric metadata, latency, tokens, and step statuses."""
        if not self.enabled or self._client is None:
            return
        try:
            safe_steps = [
                {
                    "attempt": s.get("attempt"),
                    "tier": s.get("tier"),
                    "status": s.get("status"),
                    "latency_ms": s.get("latency_ms"),
                    "llm_calls": s.get("llm_calls"),
                    "sql": s.get("sql"),
                }
                for s in (steps or [])
            ]
            metadata: dict[str, Any] = {
                "status": status,
                "metric_used": metric_used,
                "dimensions_used": dimensions_used or [],
                "llm_calls": llm_calls,
                "tokens_used": tokens_used,
                "correction_count": correction_count,
                "total_latency_ms": total_latency_ms,
                "steps": safe_steps,
            }
            if error:
                metadata["error"] = error[:300]
            if estimated_cost_usd is not None:
                metadata["estimated_cost_usd"] = estimated_cost_usd

            if hasattr(self._client, "trace"):
                t = self._client.trace(
                    name="governed_bi_query",
                    input={"question": question},
                    output={"status": status, "metric_used": metric_used},
                    metadata=metadata,
                )
                if hasattr(t, "end"):
                    t.end()
            elif hasattr(self._client, "start_span"):
                with self._client.start_span(
                    name="governed_bi_query",
                    input={"question": question},
                    metadata=metadata,
                ):
                    pass
        except Exception:
            pass

    def flush(self) -> None:
        if not self.enabled or self._client is None:
            return
        try:
            self._client.flush()
        except Exception:
            pass
