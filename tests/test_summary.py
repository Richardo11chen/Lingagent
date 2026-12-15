"""Offline tests for trace/summary.py: exact accounting rules and AgentLoop integration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import json
from pathlib import Path
import threading
from typing import Any

from lingagent.core.agent import AgentLoop
from lingagent.core.io import PathPolicy
from lingagent.core.protocols import TraceSink
from lingagent.core.types import (
    AgentEvent,
    LLMResponse,
    Message,
    Profile,
    ToolCall,
    ToolResult,
    Usage,
)
from lingagent.tools.registry import ToolContext
from lingagent.trace.calltrace import CallTrace, CompositeTraceSink, reconstruct_request
from lingagent.trace.summary import RunSummaryCollector

_SUMMARY_FIELDS = {
    "profile",
    "provider",
    "model",
    "os",
    "status",
    "turns",
    "tool_calls",
    "tool_errors",
    "transcript_edits",
    "compactions",
    "tokens",
    "cache_hit_ratio",
    "cost_usd",
    "elapsed_s",
}


def _collector(tmp_path: Path, **kwargs: Any) -> RunSummaryCollector:
    defaults: dict[str, Any] = {"profile": "assisted", "provider": "fake", "model": "cfg-model"}
    defaults.update(kwargs)
    return RunSummaryCollector(tmp_path / "trace", **defaults)


def _summary_path(tmp_path: Path) -> Path:
    return tmp_path / "trace" / "run_summary.json"


def _read_summary(tmp_path: Path) -> dict[str, Any]:
    return json.loads(_summary_path(tmp_path).read_text(encoding="utf-8"))


def _usage_dict(
    prompt: int, completion: int, *, cached: int = 0, cost: float | None = None
) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "cached_tokens": cached,
        "cost_usd": cost,
    }


def _run(collector: RunSummaryCollector, *, turns: int, status: str = "completed") -> None:
    collector.on_event(AgentEvent(type="run_start", data={"user_input": "hi"}))
    collector.on_event(AgentEvent(type="run_end", data={"status": status, "turns": turns}))


def test_summary_has_exactly_fourteen_fields(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    _run(collector, turns=1)
    assert set(_read_summary(tmp_path)) == _SUMMARY_FIELDS


def test_counters_cumulate_across_runs_and_status_is_latest(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    _run(collector, turns=2)
    _run(collector, turns=3, status="max_turns")
    summary = _read_summary(tmp_path)
    assert summary["turns"] == 5
    assert summary["status"] == "max_turns"


def test_tool_errors_count_only_is_error_true(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    collector.on_event(AgentEvent(type="tool_start", data={"name": "bash"}))
    collector.on_event(AgentEvent(type="tool_end", data={"is_error": False}))
    collector.on_event(AgentEvent(type="tool_start", data={"name": "bash"}))
    collector.on_event(AgentEvent(type="tool_end", data={"is_error": True, "cancelled": True}))
    collector.on_event(AgentEvent(type="tool_start", data={"name": "bash"}))
    collector.on_event(AgentEvent(type="tool_end", data={"is_error": True}))
    _run(collector, turns=1)
    summary = _read_summary(tmp_path)
    assert summary["tool_calls"] == 3
    assert summary["tool_errors"] == 2


def test_transcript_edits_count_only_external_edit(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    for kind in ("external_edit", "compaction", "repair_orphans", "rollback", "external_edit"):
        collector.on_edit(kind, [], [])
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["transcript_edits"] == 2


def test_compactions_count_single_event_source(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    collector.on_event(AgentEvent(type="context_compacted", data={"kind": "summary"}))
    collector.on_edit("compaction", [], [], {"kind": "summary"})
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["compactions"] == 1


def test_usage_aggregates_three_sources_without_double_counting(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    response_usage = Usage(
        prompt_tokens=100, completion_tokens=10, total_tokens=110, cached_tokens=40
    )
    collector.on_response(
        LLMResponse(message=Message(role="assistant", content="x"), usage=response_usage)
    )
    # llm_response and run_end also carry usage objects; aggregating them would double count.
    collector.on_event(AgentEvent(type="llm_response", data={"usage": response_usage}))
    collector.on_event(
        AgentEvent(
            type="context_compacted",
            data={"kind": "summary", "usage": _usage_dict(200, 20, cached=50)},
        )
    )
    collector.on_event(
        AgentEvent(
            type="compaction_superseded", data={"kind": "micro", "usage": _usage_dict(300, 30)}
        )
    )
    collector.on_event(AgentEvent(type="run_start"))
    collector.on_event(
        AgentEvent(
            type="run_end", data={"status": "completed", "turns": 1, "usage": response_usage}
        )
    )
    summary = _read_summary(tmp_path)
    assert summary["tokens"] == {
        "prompt_tokens": 600,
        "completion_tokens": 60,
        "total_tokens": 660,
        "cached_tokens": 90,
    }
    assert summary["compactions"] == 1


def test_cost_none_when_all_usages_lack_cost(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    collector.on_response(LLMResponse(message=Message(role="assistant", content="x")))
    collector.on_event(AgentEvent(type="context_compacted", data={"usage": _usage_dict(10, 1)}))
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["cost_usd"] is None


def test_cost_sums_only_non_none_values(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    collector.on_response(
        LLMResponse(message=Message(role="assistant", content="x"), usage=Usage(cost_usd=0.002))
    )
    collector.on_event(AgentEvent(type="context_compacted", data={"usage": _usage_dict(10, 1)}))
    collector.on_event(
        AgentEvent(type="compaction_superseded", data={"usage": _usage_dict(10, 1, cost=0.003)})
    )
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["cost_usd"] == 0.005


def test_cache_hit_ratio_zero_when_no_prompt_tokens(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["cache_hit_ratio"] == 0.0


def test_model_prefers_latest_response_over_config(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["model"] == "cfg-model"
    collector.on_response(
        LLMResponse(message=Message(role="assistant", content="x"), model="served-model")
    )
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["model"] == "served-model"
    # Empty or missing served model must not clobber the last known value.
    collector.on_response(LLMResponse(message=Message(role="assistant", content="x"), model=""))
    collector.on_response(LLMResponse(message=Message(role="assistant", content="x")))
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["model"] == "served-model"


def test_elapsed_accumulates_monotonic_run_windows(tmp_path: Path, monkeypatch: Any) -> None:
    ticks = iter([100.0, 102.5, 200.0, 201.0])
    monkeypatch.setattr("lingagent.trace.summary.time.monotonic", lambda: next(ticks))
    collector = _collector(tmp_path)
    _run(collector, turns=1)
    _run(collector, turns=1)
    assert _read_summary(tmp_path)["elapsed_s"] == 3.5


def test_summary_written_on_run_end_and_manual_compaction(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    collector.on_event(AgentEvent(type="run_start"))
    assert not _summary_path(tmp_path).exists()
    collector.on_event(AgentEvent(type="run_end", data={"status": "completed", "turns": 1}))
    assert _summary_path(tmp_path).exists()
    # Manual /compact outside a run must refresh the scorecard too.
    collector.on_event(
        AgentEvent(type="context_compacted", data={"kind": "manual", "usage": _usage_dict(5, 1)})
    )
    assert _read_summary(tmp_path)["compactions"] == 1


def test_snapshot_matches_written_summary_without_writing(tmp_path: Path) -> None:
    collector = _collector(tmp_path)
    _run(collector, turns=2)
    assert asdict(collector.snapshot()) == _read_summary(tmp_path)
    fresh = _collector(tmp_path / "unused")
    fresh.snapshot()
    assert not (tmp_path / "unused" / "trace" / "run_summary.json").exists()


def test_collector_satisfies_tracesink_protocol(tmp_path: Path) -> None:
    assert isinstance(_collector(tmp_path), TraceSink)


class WireProvider:
    """Scripted provider recording the exact body handed to on_wire_request."""

    name = "wire-fake"

    def __init__(self, outcomes: list[LLMResponse]) -> None:
        self._outcomes = list(outcomes)
        self.sent: list[dict[str, Any]] = []

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        cancel: threading.Event | None = None,
        on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": "fake-model",
            "messages": [{"role": "system", "content": system}]
            + [msg.to_dict() for msg in messages],
        }
        if tools:
            body["tools"] = tools
        self.sent.append(body)
        if on_wire_request is not None:
            on_wire_request(body, "messages")
        return self._outcomes.pop(0)


class EchoDispatcher:
    def specs(self, enabled: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "Echo text back.",
                    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
                },
            }
        ]

    def dispatch(self, name: str, args: dict[str, Any], ctx: Any) -> ToolResult:
        return ToolResult(content=str(args.get("text", "")))


def test_agentloop_integration_trace_and_summary(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    session_dir = tmp_path / "session"
    output_dir = session_dir / "log" / "outputs"
    trace_dir = tmp_path / "trace"
    policy = PathPolicy.from_dirs(workdir, output_dir=output_dir, session_dir=session_dir)
    tool_ctx = ToolContext(
        workdir=workdir,
        policy=policy,
        output_dir=output_dir,
        api_key_env="FAKE_API_KEY",
        tool_output_max_chars=40_000,
    )
    provider = WireProvider(
        [
            LLMResponse(
                message=Message(
                    role="assistant",
                    tool_calls=[ToolCall(id="t1", name="echo", arguments={"text": "hi"})],
                ),
                usage=Usage(
                    prompt_tokens=100,
                    completion_tokens=10,
                    total_tokens=110,
                    cached_tokens=40,
                    cost_usd=0.002,
                ),
                finish_reason="tool_calls",
                model="fake-model-v2",
            ),
            LLMResponse(
                message=Message(role="assistant", content="done"),
                usage=Usage(
                    prompt_tokens=150,
                    completion_tokens=5,
                    total_tokens=155,
                    cached_tokens=100,
                    cost_usd=0.003,
                ),
                finish_reason="stop",
                model="fake-model-v2",
            ),
        ]
    )
    sink = CompositeTraceSink(
        [
            CallTrace(trace_dir),
            RunSummaryCollector(
                trace_dir, profile="assisted", provider="wire-fake", model="cfg-model"
            ),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=EchoDispatcher(),
        tool_ctx=tool_ctx,
        profile=Profile(name="assisted", prompt_name="assisted.md", enabled_tools=["echo"]),
        system_prompt="sys",
        trace=sink,
    )
    result = agent.run("say hi")
    assert result.status == "completed"
    assert result.turns == 2

    for seq, body in enumerate(provider.sent):
        assert reconstruct_request(trace_dir, seq) == body

    # The transient status line moves each turn; request 2 must still be incremental.
    entries = [
        json.loads(line)
        for line in (trace_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert entries[1]["prev_seq"] == 0
    assert entries[1]["shared_prefix_len"] == 1
    assert len(entries[1]["appended_hashes"]) == 3
    assert "message_hashes" not in entries[1]

    summary = json.loads((trace_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["turns"] == 2
    assert summary["tool_calls"] == 1
    assert summary["tool_errors"] == 0
    assert summary["compactions"] == 0
    assert summary["transcript_edits"] == 0
    assert summary["status"] == "completed"
    assert summary["model"] == "fake-model-v2"
    assert summary["tokens"]["prompt_tokens"] == 250
    assert summary["tokens"]["cached_tokens"] == 140
    assert summary["cost_usd"] == 0.005
    assert summary["cache_hit_ratio"] == 140 / 250
