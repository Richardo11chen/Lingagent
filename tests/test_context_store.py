"""Offline unit and AgentLoop integration tests for lingagent.context.store."""

from __future__ import annotations

from collections.abc import Callable
import copy
from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Any, cast

import pytest

from lingagent.context import (
    FileTranscriptStore,
    clone_session,
    find_safe_turn_boundaries,
    fork_session,
    read_transcript_items,
    repair_orphan_tool_calls,
)
from lingagent.context import store as store_mod
from lingagent.core.agent import AgentLoop
from lingagent.core.io import PathPolicy, atomic_write_bytes
from lingagent.core.protocols import ToolContext as CoreToolContext
from lingagent.core.protocols import TranscriptStore
from lingagent.core.types import (
    AgentEvent,
    InvalidTranscriptError,
    LLMResponse,
    Message,
    Profile,
    StreamDelta,
    ToolCall,
    ToolResult,
    Usage,
)
from lingagent.tools.registry import ToolContext


def _tc(call_id: str, name: str = "read_file", args: str = "{}") -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def _asst_tc(*call_ids: str) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": [_tc(cid) for cid in call_ids]}


def _tool_msg(call_id: str, content: str = "ok") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _read_items(transcript_path: Path) -> list[dict[str, Any]]:
    data = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert isinstance(data["items"], list)
    return data["items"]


class _FakeProvider:
    def __init__(self, outcomes: list[LLMResponse | BaseException]) -> None:
        self.name = "fake"
        self._outcomes = list(outcomes)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        cancel: threading.Event | None = None,
        on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
        on_delta: Callable[[StreamDelta], None] | None = None,
    ) -> LLMResponse:
        wire = [m.to_dict(vendor=self.name) for m in messages]
        self.calls.append(wire)
        if not self._outcomes:
            raise AssertionError("No scripted outcomes left in _FakeProvider")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class _FakeTools:
    def __init__(
        self,
        handler: Callable[[str, dict[str, Any], CoreToolContext], ToolResult] | None = None,
    ) -> None:
        self._handler = handler

    def specs(self, enabled: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {"name": name, "description": name, "parameters": {"type": "object"}},
            }
            for name in enabled
        ]

    def dispatch(self, name: str, args: dict[str, Any], ctx: CoreToolContext) -> ToolResult:
        if self._handler is not None:
            return self._handler(name, args, ctx)
        return ToolResult(content=f"{name}:{args}")


class _RecordingTrace:
    def __init__(self) -> None:
        self.edits: list[
            tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]
        ] = []
        self.events: list[AgentEvent] = []

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
        return None

    def on_response(self, response: LLMResponse) -> None:
        return None

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.edits.append((kind, copy.deepcopy(before), copy.deepcopy(after), meta))

    def on_event(self, event: AgentEvent) -> None:
        self.events.append(event)


def _make_ctx(tmp_path: Path, session_dir: Path) -> ToolContext:
    workdir = tmp_path / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    return ToolContext(
        workdir=workdir,
        policy=PathPolicy.from_dirs(
            workdir,
            session_dir=session_dir,
            expose_transcript_path=True,
        ),
        output_dir=tmp_path / "outputs",
    )


def _make_profile() -> Profile:
    return Profile(
        name="freehand",
        prompt_name="freehand.md",
        enabled_tools=["read_file"],
        context_strategy="pass_through",
        expose_transcript_path=True,
        enable_status_line=False,
    )


def test_find_safe_turn_boundaries_cases_and_immutability() -> None:
    assert find_safe_turn_boundaries([]) == [0]

    items: list[dict[str, Any]] = [
        {"role": "user", "content": "q1"},
        _asst_tc("t1"),
        _tool_msg("t1"),
        _asst_tc("t2", "t3"),
        _tool_msg("t2"),
        _tool_msg("t3"),
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "q2"},
    ]
    snapshot = copy.deepcopy(items)
    assert find_safe_turn_boundaries(items) == [0, 1, 3, 6, 7, 8]
    assert items == snapshot

    # Unclosed trailing assistant(tool_calls) must not emit trailing boundary.
    unclosed = [{"role": "user", "content": "q1"}, _asst_tc("t1")]
    assert find_safe_turn_boundaries(unclosed) == [0, 1]

    # Partial tool responses must not emit trailing boundary.
    partial = [{"role": "user", "content": "q1"}, _asst_tc("t1", "t2"), _tool_msg("t1")]
    assert find_safe_turn_boundaries(partial) == [0, 1]

    # Stray orphan tool message never allows cutting directly before the tool message.
    stray_mid = [
        {"role": "user", "content": "u1"},
        _tool_msg("orphan"),
        {"role": "user", "content": "u2"},
    ]
    assert find_safe_turn_boundaries(stray_mid) == [0, 2, 3]

    # Leading stray tool messages group safely without cutting before adjacent tool msgs.
    stray_head = [_tool_msg("o1"), _tool_msg("o2"), {"role": "user", "content": "u1"}]
    assert find_safe_turn_boundaries(stray_head) == [0, 2, 3]

    # Defensive non-dict item does not crash.
    mixed = cast(list[dict[str, Any]], [{"role": "user", "content": "u1"}, "bad", _tool_msg("o1")])
    assert find_safe_turn_boundaries(mixed) == [0, 1, 3]


def test_repair_orphan_tool_calls_repairs_dedups_and_does_not_mutate_input() -> None:
    items: list[dict[str, Any]] = [
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tc("c1"), _tc("c2"), _tc("c2")],
        },
        _tool_msg("c1", "ok1"),
        {"role": "user", "content": "next"},
        _asst_tc("c3", "c4"),
    ]
    before = copy.deepcopy(items)

    repaired, count = repair_orphan_tool_calls(items)
    assert items == before
    assert count == 3
    assert [m.get("role") for m in repaired] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert repaired[3] == {
        "role": "tool",
        "tool_call_id": "c2",
        "content": "[Interrupted before tool finished]",
    }
    assert repaired[6]["tool_call_id"] == "c3"
    assert repaired[7]["tool_call_id"] == "c4"

    # Defensive non-dict entries do not crash and clean lists return isolated deep copy.
    clean = cast(list[dict[str, Any]], ["corrupt", {"role": "user", "content": "ok"}])
    clean_out, clean_count = repair_orphan_tool_calls(clean)
    assert clean_count == 0
    assert clean_out is not clean
    cast(dict[str, Any], clean_out[1])["content"] = "mutated"
    assert cast(dict[str, Any], clean[1])["content"] == "ok"


def test_file_store_protocol_init_load_and_append_isolation(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    store: TranscriptStore = FileTranscriptStore(session_dir)
    assert isinstance(store, FileTranscriptStore)
    assert isinstance(store, TranscriptStore)

    raw_bytes = store.transcript_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_bytes
    assert _read_items(store.transcript_path) == []
    assert not store.last_good_path.exists()
    assert not store.edited_pending
    assert not store.disk_corrupt

    # append() ignores empty lists and deep-copies input.
    store.append([])
    payload = [{"role": "user", "content": "hi"}]
    store.append(payload)
    payload[0]["content"] = "mutated_by_caller"
    assert store.load() == [{"role": "user", "content": "hi"}]

    # Mutating returned load() list does not leak into store.
    loaded = store.load()
    loaded[0]["content"] = "mutated_loaded"
    assert store.load() == [{"role": "user", "content": "hi"}]

    # load() returns memory copy without reading external disk change before sync_external_edits().
    atomic_write_bytes(
        store.transcript_path,
        b'{"items": [{"role": "user", "content": "edited_on_disk"}]}\n',
    )
    assert store.load() == [{"role": "user", "content": "hi"}]
    assert store.sync_external_edits() is True
    assert store.edited_pending is True
    assert store.load() == [{"role": "user", "content": "edited_on_disk"}]
    # Subsequent sync without disk change deduplicates via SHA256.
    assert store.sync_external_edits() is False

    # append() must not clear edited_pending.
    store.append([{"role": "assistant", "content": "ok"}])
    assert store.edited_pending is True
    store.commit_good()
    assert store.edited_pending is False
    assert _read_items(store.last_good_path) == [
        {"role": "user", "content": "edited_on_disk"},
        {"role": "assistant", "content": "ok"},
    ]


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"\xff\xfe\x00bad_utf8",
        b'\xef\xbb\xbf{"items": []}\n',
        b"{not json",
        b"[]",
        b'{"messages": []}',
        b'{"items": "not_a_list"}',
        b'{"items": ["not_a_dict"]}',
        b'{"items": [{"role": "hacker", "content": "x"}]}',
        b'{"items": [{"role": "user", "content": 123}]}',
    ],
)
def test_file_store_corrupt_disk_deferred_throw_and_guards(
    tmp_path: Path, bad_bytes: bytes
) -> None:
    session_dir = tmp_path / "sess"
    store = FileTranscriptStore(session_dir)
    store.append([{"role": "user", "content": "good"}])
    store.commit_good()

    store.transcript_path.write_bytes(bad_bytes)

    # sync_external_edits() must NOT raise, and deduplicates identical corrupt bytes.
    assert store.sync_external_edits() is True
    assert store.sync_external_edits() is False
    assert store.disk_corrupt is True
    assert store.edited_pending is True

    # repair_orphans() returns 0 and preserves corrupt file untouched.
    assert store.repair_orphans() == 0
    assert store.transcript_path.read_bytes() == bad_bytes

    # append() keeps memory tail without overwriting corrupt disk file.
    store.append([{"role": "user", "content": "unsaved_tail"}])
    assert store.transcript_path.read_bytes() == bad_bytes

    # commit_good() refuses while _disk_corrupt is True.
    with pytest.raises(InvalidTranscriptError):
        store.commit_good()
    assert store.disk_corrupt is True
    assert _read_items(store.last_good_path) == [{"role": "user", "content": "good"}]

    # load() raises InvalidTranscriptError.
    with pytest.raises(InvalidTranscriptError):
        store.load()

    # Rollback restores transcript.json from .state/transcript.last_good.json.
    assert store.rollback_to_last_good() is True
    assert store.disk_corrupt is False
    assert store.edited_pending is False
    assert store.load() == [{"role": "user", "content": "good"}]
    assert _read_items(store.transcript_path) == [{"role": "user", "content": "good"}]


def test_file_store_missing_file_self_repair_tail_merge_and_startup_corrupt(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "sess"
    store = FileTranscriptStore(session_dir)
    store.append([{"role": "user", "content": "v1"}])
    store.commit_good()

    # 1. External deletion flags corrupt once (deduped) and recovers via rollback.
    store.transcript_path.unlink()
    assert store.sync_external_edits() is True
    assert store.sync_external_edits() is False
    assert store.disk_corrupt is True
    with pytest.raises(InvalidTranscriptError):
        store.load()
    assert store.rollback_to_last_good() is True
    assert store.transcript_path.exists()
    assert store.load() == [{"role": "user", "content": "v1"}]

    # 2. Corrupt disk -> append tail in memory -> external self-repair merges tail cleanly.
    store.transcript_path.write_bytes(b"corrupt!")
    assert store.sync_external_edits() is True
    store.append([{"role": "user", "content": "tail_msg"}])
    atomic_write_bytes(
        store.transcript_path,
        b'{"items": [{"role": "user", "content": "repaired_base"}]}\n',
    )
    assert store.sync_external_edits() is True
    assert store.disk_corrupt is False
    assert store.edited_pending is True
    expected = [
        {"role": "user", "content": "repaired_base"},
        {"role": "user", "content": "tail_msg"},
    ]
    assert store.load() == expected
    assert _read_items(store.transcript_path) == expected

    # 3. apply_replacement clears _disk_corrupt while keeping _edited_pending until commit_good().
    store.transcript_path.write_bytes(b"{broken")
    assert store.sync_external_edits() is True
    store.apply_replacement([{"role": "assistant", "content": "replaced"}])
    assert store.disk_corrupt is False
    assert store.edited_pending is True
    assert store.load() == [{"role": "assistant", "content": "replaced"}]
    assert store.rollback_to_last_good() is True
    assert store.load() == [{"role": "user", "content": "v1"}]

    # 4. Rollback refuses when clean, when last_good is missing, or when last_good is corrupt.
    assert store.rollback_to_last_good() is False
    store.transcript_path.write_bytes(b"{broken")
    store.sync_external_edits()
    store.last_good_path.write_bytes(b"{corrupt_last_good")
    assert store.rollback_to_last_good() is False
    store.last_good_path.unlink()
    assert store.rollback_to_last_good() is False

    # 5. Startup on corrupt transcript.json defers error and recovers if last_good is valid.
    atomic_write_bytes(
        store.last_good_path,
        b'{"items": [{"role": "user", "content": "saved_good"}]}\n',
    )
    resumed = FileTranscriptStore(session_dir)
    assert resumed.disk_corrupt is True
    with pytest.raises(InvalidTranscriptError):
        resumed.load()
    assert resumed.rollback_to_last_good() is True
    assert resumed.load() == [{"role": "user", "content": "saved_good"}]


def test_file_store_write_failure_leaves_memory_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileTranscriptStore(tmp_path / "sess")
    store.append([{"role": "user", "content": "baseline"}])
    store.commit_good()

    def boom(target: Path, data: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store_mod, "atomic_write_bytes", boom)

    with pytest.raises(OSError, match="disk full"):
        store.apply_replacement([{"role": "user", "content": "lost"}])
    assert store.load() == [{"role": "user", "content": "baseline"}]
    assert not store.disk_corrupt

    with pytest.raises(OSError, match="disk full"):
        store.append([{"role": "user", "content": "extra"}])
    assert store.load() == [{"role": "user", "content": "baseline"}]


def test_clone_and_fork_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src_sess"
    store = FileTranscriptStore(src)
    items = [
        {"role": "user", "content": "turn1"},
        _asst_tc("t1"),
        _tool_msg("t1", "res1"),
        {"role": "user", "content": "turn2"},
        _asst_tc("t_orphan"),  # Unclosed orphan preserved verbatim by clone_session.
    ]
    store.append(items)
    store.commit_good()
    atomic_write_bytes(src / "log" / "outputs" / "out.txt", b"artifact")

    # clone_session copies transcript.json verbatim without repairing orphans or copying .state/log.
    cloned = clone_session(src, tmp_path / "cloned_sess")
    assert cloned == (tmp_path / "cloned_sess").resolve()
    assert _read_items(cloned / "transcript.json") == items
    assert not (cloned / ".state").exists()
    assert not (cloned / "log").exists()

    # fork_session on safe middle boundary (index 3) writes .state/meta.json and sliced transcript.
    forked = fork_session(src, tmp_path / "forked_sess", cut_index=3)
    assert forked == (tmp_path / "forked_sess").resolve()
    assert _read_items(forked / "transcript.json") == items[:3]
    meta = json.loads((forked / ".state" / "meta.json").read_text(encoding="utf-8"))
    assert meta["parent_session_id"] == src.name
    assert meta["fork_cut_index"] == 3
    datetime.fromisoformat(meta["created_at"])  # raises if invalid ISO timestamp

    # fork_session with relative Path(".") resolves parent_session_id cleanly (non-empty name).
    monkeypatch.chdir(src)
    forked_from_dot = fork_session(Path("."), tmp_path / "fork_dot", cut_index=0)
    dot_meta = json.loads((forked_from_dot / ".state" / "meta.json").read_text(encoding="utf-8"))
    assert dot_meta["parent_session_id"] == src.name
    assert _read_items(forked_from_dot / "transcript.json") == []

    # Invalid cut_index (inside tool_calls, bool, negative) fails before creating .state.
    bad_fork_dir = tmp_path / "bad_fork"
    with pytest.raises(ValueError, match="safe turn boundary"):
        fork_session(src, bad_fork_dir, cut_index=2)
    with pytest.raises(ValueError, match="safe turn boundary"):
        fork_session(src, bad_fork_dir, cut_index=5)
    with pytest.raises(ValueError, match="cut_index must be an int"):
        fork_session(src, bad_fork_dir, cut_index=cast(int, True))
    with pytest.raises(ValueError, match="cut_index must be >= 0"):
        fork_session(src, bad_fork_dir, cut_index=-1)
    assert not bad_fork_dir.exists()

    # Target collision checks (.state/meta.json alone and transcript.json).
    meta_only_dir = tmp_path / "meta_only"
    atomic_write_bytes(meta_only_dir / ".state" / "meta.json", b"{}")
    with pytest.raises(FileExistsError):
        fork_session(src, meta_only_dir, cut_index=1)
    with pytest.raises(FileExistsError):
        clone_session(src, cloned)

    # Overlapping / nested session directories rejected.
    with pytest.raises(ValueError, match="overlap"):
        clone_session(src, src)
    with pytest.raises(ValueError, match="overlap"):
        fork_session(src, src / "child", cut_index=1)
    with pytest.raises(ValueError, match="overlap"):
        clone_session(src, tmp_path)

    # Missing / corrupt source rejected cleanly.
    with pytest.raises(FileNotFoundError):
        clone_session(tmp_path / "missing", tmp_path / "out1")
    corrupt_src = tmp_path / "corrupt_src"
    atomic_write_bytes(corrupt_src / "transcript.json", b"{bad")
    with pytest.raises(InvalidTranscriptError):
        fork_session(corrupt_src, tmp_path / "out2", cut_index=0)


def test_agent_loop_hot_edit_and_rollback_with_file_store(tmp_path: Path) -> None:
    # 1. Hot-editing transcript.json during tool call keeps tool result and commits good.
    sess1 = tmp_path / "sess1"
    store1 = FileTranscriptStore(sess1)
    trace1 = _RecordingTrace()

    def edit_during_tool(name: str, args: dict[str, Any], ctx: CoreToolContext) -> ToolResult:
        current = _read_items(store1.transcript_path)
        # Reword the initial user message while keeping the pending assistant(tool_calls).
        current[0]["content"] = "hot-edited prompt"
        atomic_write_bytes(
            store1.transcript_path,
            (json.dumps({"items": current}, indent=2) + "\n").encode("utf-8"),
        )
        return ToolResult(content="tool output kept")

    agent1 = AgentLoop(
        provider=_FakeProvider(
            [
                LLMResponse(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="c1", name="read_file", arguments={})],
                    ),
                    usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                ),
                LLMResponse(
                    message=Message(role="assistant", content="all done"),
                    usage=Usage(prompt_tokens=12, completion_tokens=4, total_tokens=16),
                ),
            ]
        ),
        tools=_FakeTools(handler=edit_during_tool),
        tool_ctx=_make_ctx(tmp_path, sess1),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store1,
        trace=trace1,
    )
    res1 = agent1.run("original prompt")
    assert res1.status == "completed"
    assert res1.final_text == "all done"
    assert not store1.edited_pending
    ext_edits = [e for e in trace1.edits if e[0] == "external_edit"]
    assert len(ext_edits) == 1
    assert ext_edits[0][1] != ext_edits[0][2]
    items1 = store1.load()
    assert items1[0]["content"] == "hot-edited prompt"
    assert any(m.get("role") == "tool" and m.get("content") == "tool output kept" for m in items1)

    # 2. Tool corrupting transcript.json triggers rollback_to_last_good() + recovery notice.
    sess2 = tmp_path / "sess2"
    store2 = FileTranscriptStore(sess2)
    trace2 = _RecordingTrace()
    seen_corrupt = {"done": False}

    def corrupt_during_tool(name: str, args: dict[str, Any], ctx: CoreToolContext) -> ToolResult:
        if not seen_corrupt["done"]:
            seen_corrupt["done"] = True
            store2.transcript_path.write_bytes(b"{not valid json")
        return ToolResult(content="ignored")

    provider2 = _FakeProvider(
        [
            LLMResponse(
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[ToolCall(id="b1", name="read_file", arguments={})],
                )
            ),
            LLMResponse(message=Message(role="assistant", content="recovered")),
        ]
    )
    agent2 = AgentLoop(
        provider=provider2,
        tools=_FakeTools(handler=corrupt_during_tool),
        tool_ctx=_make_ctx(tmp_path, sess2),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store2,
        trace=trace2,
    )
    res2 = agent2.run("start task")
    assert res2.status == "completed"
    assert res2.final_text == "recovered"
    assert any(kind == "rollback" for kind, _, _, _ in trace2.edits)
    assert not store2.disk_corrupt
    assert "Transcript rolled back" in (provider2.calls[1][-1]["content"] or "")

    # 3. Tool deleting transcript.json also recovers cleanly via rollback_to_last_good().
    sess3 = tmp_path / "sess3"
    store3 = FileTranscriptStore(sess3)

    def delete_during_tool(name: str, args: dict[str, Any], ctx: CoreToolContext) -> ToolResult:
        store3.transcript_path.unlink()
        return ToolResult(content="deleted")

    agent3 = AgentLoop(
        provider=_FakeProvider(
            [
                LLMResponse(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="d1", name="read_file", arguments={})],
                    )
                ),
                LLMResponse(message=Message(role="assistant", content="restored")),
            ]
        ),
        tools=_FakeTools(handler=delete_during_tool),
        tool_ctx=_make_ctx(tmp_path, sess3),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store3,
    )
    res3 = agent3.run("delete test")
    assert res3.status == "completed"
    assert store3.transcript_path.exists()


def test_agent_loop_repl_idle_edit_corrupt_and_crash_orphan_resume(tmp_path: Path) -> None:
    # 1. REPL idle edit + idle disk corruption between run() calls.
    sess = tmp_path / "repl_sess"
    store = FileTranscriptStore(sess)
    trace = _RecordingTrace()
    provider = _FakeProvider(
        [
            LLMResponse(message=Message(role="assistant", content="reply 1")),
            LLMResponse(message=Message(role="assistant", content="reply 2")),
            LLMResponse(message=Message(role="assistant", content="reply 3")),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=_FakeTools(),
        tool_ctx=_make_ctx(tmp_path, sess),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store,
        trace=trace,
    )

    assert agent.run("turn 1").status == "completed"

    # Idle edit #1: valid rewrite between REPL runs.
    edited = _read_items(store.transcript_path)
    edited[0]["content"] = "turn 1 idle-edited"
    atomic_write_bytes(
        store.transcript_path,
        (json.dumps({"items": edited}, indent=2) + "\n").encode("utf-8"),
    )
    assert agent.run("turn 2").status == "completed"
    assert any(m["content"] == "turn 1 idle-edited" for m in provider.calls[1])
    assert any(kind == "external_edit" for kind, _, _, _ in trace.edits)

    # Idle edit #2: corrupt transcript.json before turn 3; entry sync catches and rolls back.
    store.transcript_path.write_bytes(b'{"items": ["broken"]}')
    assert agent.run("turn 3").status == "completed"
    assert any(kind == "rollback" for kind, _, _, _ in trace.edits)
    last_wire_msg = provider.calls[2][-1]["content"] or ""
    assert "Transcript rolled back" in last_wire_msg
    assert "turn 3" in last_wire_msg

    # 2. Simulated crash leaving orphan tool_call on disk is repaired on resume.
    crashed_sess = tmp_path / "crashed_sess"
    atomic_write_bytes(
        crashed_sess / "transcript.json",
        (
            json.dumps(
                {
                    "items": [
                        {"role": "user", "content": "before crash"},
                        _asst_tc("lost_call"),
                    ]
                },
                indent=2,
            )
            + "\n"
        ).encode("utf-8"),
    )
    resumed_store = FileTranscriptStore(crashed_sess)
    resumed_trace = _RecordingTrace()
    resumed_provider = _FakeProvider([LLMResponse(message=Message(role="assistant", content="ok"))])
    resumed_agent = AgentLoop(
        provider=resumed_provider,
        tools=_FakeTools(),
        tool_ctx=_make_ctx(tmp_path, crashed_sess),
        profile=_make_profile(),
        system_prompt="SYS",
        store=resumed_store,
        trace=resumed_trace,
    )
    res_resume = resumed_agent.run("continue")
    assert res_resume.status == "completed"
    assert any(
        m.get("role") == "tool"
        and m.get("tool_call_id") == "lost_call"
        and m.get("content") == "[Interrupted before tool finished]"
        for m in resumed_provider.calls[0]
    )
    assert any(kind == "repair_orphans" for kind, _, _, _ in resumed_trace.edits)


def test_read_transcript_items_readonly_and_strict_validation(tmp_path: Path) -> None:
    # Missing session directory / transcript.json raises FileNotFoundError without creating files.
    missing_dir = tmp_path / "missing_sess"
    with pytest.raises(FileNotFoundError):
        read_transcript_items(missing_dir)
    assert not missing_dir.exists()

    # Read-only helper must read updated disk contents without consuming FileTranscriptStore sync.
    sess_dir = tmp_path / "sess"
    store = FileTranscriptStore(sess_dir)
    store.append([{"role": "user", "content": "initial"}])
    store.commit_good()

    edited_items = [{"role": "user", "content": "externally edited"}]
    atomic_write_bytes(
        sess_dir / "transcript.json",
        (json.dumps({"items": edited_items}) + "\n").encode("utf-8"),
    )
    assert read_transcript_items(sess_dir) == edited_items
    assert store.sync_external_edits() is True
    assert store.load() == edited_items

    # Strict validation rejects corrupt JSON, UTF-8 BOM, non-dict items, and invalid Message roles.
    bad_dir = tmp_path / "bad_sess"
    for bad_bytes in (
        b"{not json",
        b'\xef\xbb\xbf{"items": []}\n',
        b'{"items": ["not-a-dict"]}\n',
        b'{"items": [{"role": "unknown_role", "content": "x"}]}\n',
    ):
        atomic_write_bytes(bad_dir / "transcript.json", bad_bytes)
        with pytest.raises(InvalidTranscriptError):
            read_transcript_items(bad_dir)

    # Directory named transcript.json raises OSError instead of succeeding silently.
    dir_tx = tmp_path / "dir_tx_sess"
    (dir_tx / "transcript.json").mkdir(parents=True)
    with pytest.raises(OSError):
        read_transcript_items(dir_tx)
