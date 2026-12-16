"""Offline tests for trace/calltrace.py: content addressing, incremental recording, fan-out."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lingagent.core.protocols import TraceSink
from lingagent.core.types import AgentEvent, LLMResponse, Message, ToolCall, Usage
from lingagent.trace.calltrace import CallTrace, CompositeTraceSink, reconstruct_request


def _msg(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "content": content}


def _body(messages: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {"model": "test-model", "messages": messages, **extra}


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_reconstruct_roundtrip_single_request(tmp_path: Path) -> None:
    trace = CallTrace(tmp_path / "trace")
    assistant = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        ],
    }
    body = _body(
        [
            _msg("system", "你是助手"),
            _msg("user", "run ls"),
            assistant,
            {"role": "tool", "tool_call_id": "t1", "content": "ok"},
        ],
        tools=[{"type": "function", "function": {"name": "bash"}}],
        temperature=0.7,
    )
    trace.on_wire_request(body, "messages")
    assert reconstruct_request(tmp_path / "trace", 0) == body


def test_blob_dedup_across_requests(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    system = _msg("system", "stable system prompt")
    trace.on_wire_request(_body([system, _msg("user", "one")]), "messages")
    trace.on_wire_request(
        _body([system, _msg("user", "one"), _msg("assistant", "two")]), "messages"
    )
    blobs = _read_lines(trace_dir / "blobs.jsonl")
    hashes = [blob["hash"] for blob in blobs]
    assert len(hashes) == len(set(hashes)), "identical values must be stored once"
    # system + user one + assistant two + model string = 4 unique blobs
    assert len(blobs) == 4


def test_prefix_incremental_entries_and_reconstruction(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    m1, m2, m3 = _msg("system", "s"), _msg("user", "u1"), _msg("assistant", "a1")
    bodies = [_body([m1]), _body([m1, m2]), _body([m1, m2, m3])]
    for body in bodies:
        trace.on_wire_request(body, "messages")
    entries = _read_lines(trace_dir / "requests.jsonl")
    assert "message_hashes" in entries[0]
    for idx in (1, 2):
        assert entries[idx]["prev_seq"] == idx - 1
        assert entries[idx]["shared_prefix_len"] == idx
        assert len(entries[idx]["appended_hashes"]) == 1
        assert "message_hashes" not in entries[idx]
    for seq, body in enumerate(bodies):
        assert reconstruct_request(trace_dir, seq) == body


def test_prefix_change_degrades_to_full(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    m1, m2 = _msg("system", "s"), _msg("user", "u1")
    rewritten = _msg("system", "edited system")
    bodies = [_body([m1, m2]), _body([rewritten, m2]), _body([m1])]
    for body in bodies:
        trace.on_wire_request(body, "messages")
    entries = _read_lines(trace_dir / "requests.jsonl")
    assert "message_hashes" in entries[1], "head rewrite must record a full sequence"
    assert "message_hashes" in entries[2], "truncation must record a full sequence"
    for seq, body in enumerate(bodies):
        assert reconstruct_request(trace_dir, seq) == body


def test_top_fields_are_content_addressed_and_ordered(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    tools = [{"type": "function", "function": {"name": "bash"}}]
    trace.on_wire_request(_body([_msg("user", "a")], tools=tools, temperature=0.2), "messages")
    trace.on_wire_request(_body([_msg("user", "b")], tools=tools, temperature=0.2), "messages")
    entries = _read_lines(trace_dir / "requests.jsonl")
    assert entries[0]["top_fields"] == entries[1]["top_fields"]
    assert [pair[0] for pair in entries[0]["top_fields"]] == ["model", "tools", "temperature"]
    # model + tools + temperature + two distinct user messages = 5 blobs
    assert len(_read_lines(trace_dir / "blobs.jsonl")) == 5


def test_restart_continues_seq_dedup_and_prefix(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    first = CallTrace(trace_dir)
    m1, m2 = _msg("system", "s"), _msg("user", "u1")
    first.on_wire_request(_body([m1]), "messages")
    first.on_wire_request(_body([m1, m2]), "messages")
    blob_count = len(_read_lines(trace_dir / "blobs.jsonl"))

    resumed = CallTrace(trace_dir)
    m3 = _msg("assistant", "a1")
    resumed.on_wire_request(_body([m1, m2, m3]), "messages")
    entries = _read_lines(trace_dir / "requests.jsonl")
    assert entries[2]["seq"] == 2
    assert entries[2]["prev_seq"] == 1
    assert entries[2]["shared_prefix_len"] == 2
    assert len(_read_lines(trace_dir / "blobs.jsonl")) == blob_count + 1
    assert reconstruct_request(trace_dir, 2) == _body([m1, m2, m3])


def test_responses_edits_events_serialize_non_json_objects(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    response = LLMResponse(
        message=Message(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="t1", name="bash", arguments={"command": "ls"})],
        ),
        usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        finish_reason="tool_calls",
        model="test-model",
    )
    trace.on_response(response)
    trace.on_edit(
        "compaction",
        [_msg("user", "old")],
        [_msg("user", "new")],
        {"archived_path": tmp_path / "archive.json", "usage": {"total_tokens": 5}},
    )
    trace.on_event(
        AgentEvent(
            type="run_end",
            data={"status": "completed", "usage": Usage(prompt_tokens=10), "path": tmp_path},
            turn=2,
        )
    )
    responses = _read_lines(trace_dir / "responses.jsonl")
    assert responses[0]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "cached_tokens": 0,
    }
    assert responses[0]["message"]["tool_calls"][0]["id"] == "t1"
    edits = _read_lines(trace_dir / "edits.jsonl")
    assert edits[0]["meta"]["archived_path"] == (tmp_path / "archive.json").as_posix()
    events = _read_lines(trace_dir / "events.jsonl")
    assert events[0]["data"]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
    }
    assert events[0]["data"]["path"] == tmp_path.as_posix()
    assert events[0]["turn"] == 2


def test_reconstruct_unknown_seq_raises(tmp_path: Path) -> None:
    trace = CallTrace(tmp_path / "trace")
    trace.on_wire_request(_body([_msg("user", "a")]), "messages")
    with pytest.raises(ValueError, match="seq 7 not found"):
        reconstruct_request(tmp_path / "trace", 7)


class RecordingSink:
    def __init__(self, log: list[str], name: str) -> None:
        self._log = log
        self._name = name

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
        self._log.append(f"{self._name}:wire")

    def on_response(self, response: LLMResponse) -> None:
        self._log.append(f"{self._name}:response")

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        self._log.append(f"{self._name}:edit")

    def on_event(self, event: AgentEvent) -> None:
        self._log.append(f"{self._name}:event")


class FailingSink(RecordingSink):
    def __init__(self, log: list[str], name: str, exc: Exception) -> None:
        super().__init__(log, name)
        self._exc = exc

    def on_event(self, event: AgentEvent) -> None:
        raise self._exc


def test_composite_forwards_all_methods_in_order() -> None:
    log: list[str] = []
    composite = CompositeTraceSink([RecordingSink(log, "a"), RecordingSink(log, "b")])
    composite.on_wire_request({}, "messages")
    composite.on_response(LLMResponse(message=Message(role="assistant", content="x")))
    composite.on_edit("external_edit", [], [])
    composite.on_event(AgentEvent(type="run_start"))
    assert log == [
        "a:wire",
        "b:wire",
        "a:response",
        "b:response",
        "a:edit",
        "b:edit",
        "a:event",
        "b:event",
    ]


def test_composite_isolates_oserror_and_warns() -> None:
    log: list[str] = []
    warnings: list[str] = []
    composite = CompositeTraceSink(
        [
            FailingSink(log, "bad", OSError("disk read-only")),
            RecordingSink(log, "good"),
        ],
        on_warning=warnings.append,
    )
    composite.on_event(AgentEvent(type="run_start"))
    assert log == ["good:event"]
    assert len(warnings) == 1
    assert "FailingSink.on_event" in warnings[0]
    assert "disk read-only" in warnings[0]


def test_composite_default_warning_goes_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    composite = CompositeTraceSink([FailingSink([], "bad", OSError("boom"))])
    composite.on_event(AgentEvent(type="run_start"))
    assert "[trace]" in capsys.readouterr().err


def test_composite_does_not_swallow_programming_errors() -> None:
    composite = CompositeTraceSink([FailingSink([], "bad", ValueError("bug"))])
    with pytest.raises(ValueError, match="bug"):
        composite.on_event(AgentEvent(type="run_start"))


def test_calltrace_satisfies_tracesink_protocol(tmp_path: Path) -> None:
    assert isinstance(CallTrace(tmp_path / "trace"), TraceSink)
    assert isinstance(CompositeTraceSink([]), TraceSink)


def test_status_line_churn_stays_incremental(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    m1 = _msg("system", "s")
    m2_stamped = _msg("user", "u1\n[status: turn=1]")
    m2_plain = _msg("user", "u1")
    m3_stamped = _msg("tool", "ok\n[status: turn=2]")
    # The transient status line moves to the new tail each turn: the previous tail
    # message reverts to its original content while the prefix stays shared.
    trace.on_wire_request(_body([m1, m2_stamped]), "messages")
    trace.on_wire_request(_body([m1, m2_plain, m3_stamped]), "messages")
    entries = _read_lines(trace_dir / "requests.jsonl")
    assert entries[1]["prev_seq"] == 0
    assert entries[1]["shared_prefix_len"] == 1
    assert len(entries[1]["appended_hashes"]) == 2
    assert "message_hashes" not in entries[1]
    assert reconstruct_request(trace_dir, 1) == _body([m1, m2_plain, m3_stamped])


def test_logs_are_pure_lf(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    trace.on_wire_request(_body([_msg("user", "a")]), "messages")
    trace.on_response(LLMResponse(message=Message(role="assistant", content="x")))
    trace.on_edit("external_edit", [], [])
    trace.on_event(AgentEvent(type="run_start"))
    for name in ("blobs.jsonl", "requests.jsonl", "responses.jsonl", "edits.jsonl", "events.jsonl"):
        assert b"\r" not in (trace_dir / name).read_bytes(), f"{name} must stay pure LF"


def test_non_dict_tail_tolerated_and_repaired(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    trace.on_wire_request(_body([_msg("user", "a")]), "messages")
    requests = trace_dir / "requests.jsonl"
    requests.write_bytes(requests.read_bytes() + b"123\n")
    assert reconstruct_request(trace_dir, 0) == _body([_msg("user", "a")])
    resumed = CallTrace(trace_dir)  # init repairs the non-dict tail
    assert b"123" not in requests.read_bytes()
    resumed.on_wire_request(_body([_msg("user", "b")]), "messages")
    assert reconstruct_request(trace_dir, 1) == _body([_msg("user", "b")])


def test_non_dict_middle_line_raises(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    trace.on_wire_request(_body([_msg("user", "a")]), "messages")
    trace.on_wire_request(_body([_msg("user", "b")]), "messages")
    requests = trace_dir / "requests.jsonl"
    lines = requests.read_bytes().splitlines(keepends=True)
    requests.write_bytes(lines[0] + b"123\n" + lines[1])
    with pytest.raises(ValueError, match="corrupt record at line 2"):
        CallTrace(trace_dir)


def test_cyclic_prev_chain_raises(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    entries = [
        {
            "seq": 0,
            "messages_key": "messages",
            "top_fields": [],
            "prev_seq": 1,
            "shared_prefix_len": 0,
            "appended_hashes": [],
        },
        {
            "seq": 1,
            "messages_key": "messages",
            "top_fields": [],
            "prev_seq": 0,
            "shared_prefix_len": 0,
            "appended_hashes": [],
        },
    ]
    (trace_dir / "requests.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="cyclic prev_seq chain"):
        reconstruct_request(trace_dir, 0)


def test_optional_wire_fields_roundtrip(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    body = _body([_msg("user", "x")], stream=False, max_tokens=None, n=1)
    trace.on_wire_request(body, "messages")
    assert reconstruct_request(trace_dir, 0) == body


def test_torn_tail_tolerated_by_readonly_reconstruct(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    body = _body([_msg("user", "a")])
    trace.on_wire_request(body, "messages")
    requests = trace_dir / "requests.jsonl"
    # Simulate a crash mid-append: partial JSON without a trailing newline.
    requests.write_bytes(requests.read_bytes() + b'{"seq": 1, "messages_key": "mess')
    torn = requests.read_bytes()
    assert reconstruct_request(trace_dir, 0) == body
    assert requests.read_bytes() == torn, "pure reader must not modify the log"


def test_init_repairs_torn_tail_and_appends_stay_parseable(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    first = CallTrace(trace_dir)
    m1 = _msg("system", "s")
    first.on_wire_request(_body([m1]), "messages")
    for name in ("blobs.jsonl", "requests.jsonl", "responses.jsonl", "edits.jsonl", "events.jsonl"):
        path = trace_dir / name
        existing = path.read_bytes() if path.exists() else b""
        path.write_bytes(existing + b'{"torn": tru')
    resumed = CallTrace(trace_dir)
    m2 = _msg("user", "u1")
    resumed.on_wire_request(_body([m1, m2]), "messages")
    resumed.on_event(AgentEvent(type="run_start"))
    entries = _read_lines(trace_dir / "requests.jsonl")
    assert entries[1]["seq"] == 1
    assert entries[1]["prev_seq"] == 0
    assert reconstruct_request(trace_dir, 1) == _body([m1, m2])
    assert len(_read_lines(trace_dir / "events.jsonl")) == 1


def test_missing_trailing_newline_is_normalized_on_init(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    first = CallTrace(trace_dir)
    first.on_wire_request(_body([_msg("user", "a")]), "messages")
    requests = trace_dir / "requests.jsonl"
    # Crash after the JSON bytes but before the newline: record is complete yet unterminated.
    requests.write_bytes(requests.read_bytes().rstrip(b"\n"))
    resumed = CallTrace(trace_dir)
    assert requests.read_bytes().endswith(b"\n")
    resumed.on_wire_request(_body([_msg("user", "b")]), "messages")
    assert len(_read_lines(requests)) == 2
    assert reconstruct_request(trace_dir, 1) == _body([_msg("user", "b")])


def test_corrupt_middle_line_raises_instead_of_silent_drop(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    trace.on_wire_request(_body([_msg("user", "a")]), "messages")
    trace.on_wire_request(_body([_msg("user", "b")]), "messages")
    requests = trace_dir / "requests.jsonl"
    lines = requests.read_bytes().splitlines(keepends=True)
    requests.write_bytes(lines[0] + b"not json\n" + lines[1])
    with pytest.raises(ValueError, match="corrupt record at line 2"):
        CallTrace(trace_dir)


def test_long_incremental_chain_reconstructs_any_seq(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace = CallTrace(trace_dir)
    messages = [_msg("system", "s")]
    bodies = []
    for idx in range(100):
        messages = messages + [_msg("user", f"turn {idx}")]
        body = _body(messages)
        bodies.append(body)
        trace.on_wire_request(body, "messages")
    entries = _read_lines(trace_dir / "requests.jsonl")
    assert all("appended_hashes" in entry for entry in entries[1:])
    assert reconstruct_request(trace_dir, 99) == bodies[99]
    assert reconstruct_request(trace_dir, 49) == bodies[49]
    assert reconstruct_request(trace_dir, 0) == bodies[0]
