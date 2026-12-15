"""Run-level scorecard collector producing run_summary.json with exact accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import time
from typing import Any

from lingagent.core.io import atomic_write_bytes
from lingagent.core.types import AgentEvent, LLMResponse, Usage

_SUMMARY_FILE = "run_summary.json"
_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")


@dataclass(frozen=True)
class RunSummary:
    """Fourteen-field scorecard persisted at run_end and manual compaction."""

    profile: str
    provider: str
    model: str | None
    os: str
    status: str | None
    turns: int
    tool_calls: int
    tool_errors: int
    transcript_edits: int
    compactions: int
    tokens: dict[str, int]
    cache_hit_ratio: float
    cost_usd: float | None
    elapsed_s: float


class RunSummaryCollector:
    """Accumulate session-level counters across runs and atomically persist the scorecard."""

    def __init__(
        self,
        trace_dir: Path,
        *,
        profile: str,
        provider: str,
        model: str | None = None,
    ) -> None:
        self._dir = trace_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._profile = profile
        self._provider = provider
        self._model = model
        self._status: str | None = None
        self._turns = 0
        self._tool_calls = 0
        self._tool_errors = 0
        self._transcript_edits = 0
        self._compactions = 0
        self._tokens = {key: 0 for key in _TOKEN_FIELDS}
        self._cost_usd: float | None = None
        self._elapsed_s = 0.0
        self._run_started_at: float | None = None

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
        """Wire bodies are CallTrace's concern; the scorecard ignores them."""

    def on_response(self, response: LLMResponse) -> None:
        self._add_usage(response.usage)
        if response.model:
            self._model = response.model

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        if kind == "external_edit":
            self._transcript_edits += 1

    def on_event(self, event: AgentEvent) -> None:
        data = event.data
        if event.type == "run_start":
            self._run_started_at = time.monotonic()
        elif event.type == "run_end":
            self._turns += int(data.get("turns") or 0)
            self._status = data.get("status")
            if self._run_started_at is not None:
                self._elapsed_s += time.monotonic() - self._run_started_at
                self._run_started_at = None
            self._write()
        elif event.type == "tool_start":
            self._tool_calls += 1
        elif event.type == "tool_end":
            if data.get("is_error") is True:
                self._tool_errors += 1
        elif event.type == "context_compacted":
            self._compactions += 1
            self._add_usage(data.get("usage"))
            self._write()
        elif event.type == "compaction_superseded":
            # Real spend from a superseded compaction: account once, never count as a compaction.
            self._add_usage(data.get("usage"))

    def _add_usage(self, usage: Usage | dict[str, Any] | None) -> None:
        if usage is None:
            return
        values = asdict(usage) if isinstance(usage, Usage) else usage
        for key in _TOKEN_FIELDS:
            self._tokens[key] += int(values.get(key) or 0)
        cost = values.get("cost_usd")
        if cost is not None:
            self._cost_usd = (self._cost_usd or 0.0) + float(cost)

    def snapshot(self) -> RunSummary:
        """Return the current scorecard without writing it to disk."""
        prompt = self._tokens["prompt_tokens"]
        return RunSummary(
            profile=self._profile,
            provider=self._provider,
            model=self._model,
            os=platform.system(),
            status=self._status,
            turns=self._turns,
            tool_calls=self._tool_calls,
            tool_errors=self._tool_errors,
            transcript_edits=self._transcript_edits,
            compactions=self._compactions,
            tokens=dict(self._tokens),
            cache_hit_ratio=self._tokens["cached_tokens"] / prompt if prompt > 0 else 0.0,
            cost_usd=self._cost_usd,
            elapsed_s=round(self._elapsed_s, 6),
        )

    def _write(self) -> None:
        payload = (json.dumps(asdict(self.snapshot()), ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        atomic_write_bytes(self._dir / _SUMMARY_FILE, payload)
