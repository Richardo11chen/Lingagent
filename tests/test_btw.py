"""Offline tests for multi-turn read-only /btw side sessions."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import threading
from typing import Any

import httpx
import pytest

from lingagent.context import FileTranscriptStore
from lingagent.core.io import PathAccessError, atomic_write_bytes
from lingagent.core.types import AgentEvent, InvalidTranscriptError, ShellRunResult
from lingagent.providers import OpenAIChatProvider, ProviderRegistry
from lingagent.runtime import BtwSession, RuntimeConfig, create_runtime
from lingagent.trace import reconstruct_request


class _FakeShellBackend:
    os_name = "posix"

    def run(
        self,
        command: str,
        *,
        cwd: Path,
        output_file: Path,
        timeout_s: int,
        cancel: threading.Event | None = None,
        redact_env_keys: set[str] | None = None,
    ) -> ShellRunResult:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("ok\n", encoding="utf-8")
        return ShellRunResult(exit_code=0, output_file=output_file, output_preview="ok\n")


def _make_runtime_cfg(
    tmp_path: Path, *, allow_outside_workdir: bool = False
) -> tuple[Path, Path, RuntimeConfig]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    workdir = tmp_path / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    cfg = RuntimeConfig(
        profile="assisted",
        provider="openai",
        model="gpt-btw",
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        vendor=None,
        timeout_s=30.0,
        max_turns=10,
        context_window=8000,
        tool_output_max_chars=40_000,
        bash_max_timeout_s=600,
        allow_outside_workdir=allow_outside_workdir,
        workdir=workdir,
        session_dir=tmp_path / "session",
        trace_dir=tmp_path / "trace",
        stream=True,
    )
    return home, workdir, cfg


def _sse_response(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
) -> httpx.Response:
    delta: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = [
            {
                "index": idx,
                "id": tc["id"],
                "type": "function",
                "function": tc["function"],
            }
            for idx, tc in enumerate(tool_calls)
        ]
    finish = "tool_calls" if tool_calls else "stop"
    chunks: list[str] = [
        f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': finish}]})}\n\n",
    ]
    if usage is not None:
        chunks.append(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n")
    chunks.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content="".join(chunks).encode("utf-8"),
    )


def _mock_registry(
    handler: Any,
    created: list[OpenAIChatProvider] | None = None,
) -> ProviderRegistry:
    transport = httpx.MockTransport(handler)
    registry = ProviderRegistry()

    def build_openai(**kwargs: Any) -> OpenAIChatProvider:
        provider = OpenAIChatProvider(transport=transport, **kwargs)
        if created is not None:
            created.append(provider)
        return provider

    registry.register("openai", build_openai)
    return registry


def test_btw_multiturn_memory_isolates_main_store_trace_and_usage(tmp_path: Path) -> None:
    home, _, cfg = _make_runtime_cfg(tmp_path)
    seen_bodies: list[dict[str, Any]] = []
    call_idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(req.content)
        seen_bodies.append(body)
        if call_idx == 1:
            return _sse_response(
                content="Main answer",
                usage={"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            )
        if call_idx == 2:
            return _sse_response(
                content="Side answer 1",
                usage={"prompt_tokens": 70, "completion_tokens": 15, "total_tokens": 85},
            )
        return _sse_response(
            content="Side answer 2",
            usage={"prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110},
        )

    created: list[OpenAIChatProvider] = []
    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(handler, created),
        shell_backend_factory=_FakeShellBackend,
    ) as rt:
        main_res = rt.agent.run("Main task")
        assert main_res.status == "completed"
        before_transcript = (rt.session_dir / "transcript.json").read_bytes()
        before_summary = (rt.trace_dir / "run_summary.json").read_text(encoding="utf-8")
        before_events = (rt.trace_dir / "events.jsonl").read_text(encoding="utf-8")
        before_reqs = (rt.trace_dir / "requests.jsonl").read_text(encoding="utf-8")

        btw_events: list[AgentEvent] = []
        with rt.open_btw(on_event=btw_events.append) as btw:
            assert isinstance(btw, BtwSession)
            assert btw.snapshot_length == 2
            temp_out = btw.output_dir
            assert temp_out.exists()

            r1 = btw.ask("First side question?")
            assert r1.status == "completed"
            assert r1.final_text == "Side answer 1"

            r2 = btw.ask("Follow-up side question?")
            assert r2.status == "completed"
            assert r2.final_text == "Side answer 2"
            assert btw.question_count == 2
            assert btw.total_usage.prompt_tokens == 160
            assert btw.total_usage.completion_tokens == 35
            assert btw.total_usage.total_tokens == 195
            assert [m["role"] for m in btw.history()] == [
                "user",
                "assistant",
                "user",
                "assistant",
                "user",
                "assistant",
            ]

        assert btw.is_closed
        assert not temp_out.exists()
        with pytest.raises(RuntimeError, match="closed"):
            btw.ask("After close")

        # Shared provider client remains open for the main session.
        assert len(created) == 1
        assert not created[0]._client.is_closed

        # No [status: ...] injected into btw user messages (enable_status_line=False).
        assert seen_bodies[1]["messages"][-1] == {
            "role": "user",
            "content": "First side question?",
        }
        assert "[status:" not in seen_bodies[2]["messages"][-1]["content"]
        # Turn 2 of btw sees Turn 1 of btw.
        assert [m["content"] for m in seen_bodies[2]["messages"][1:]] == [
            "Main task",
            "Main answer",
            "First side question?",
            "Side answer 1",
            "Follow-up side question?",
        ]
        # Side session emits live deltas to its own callback.
        assert any(ev.type == "llm_delta" for ev in btw_events)

        # Main session transcript, usage, CallTrace, and RunSummary are completely untouched.
        assert (rt.session_dir / "transcript.json").read_bytes() == before_transcript
        assert rt.agent.total_usage.total_tokens == 60
        assert (rt.trace_dir / "run_summary.json").read_text(encoding="utf-8") == before_summary
        assert (rt.trace_dir / "events.jsonl").read_text(encoding="utf-8") == before_events
        assert (rt.trace_dir / "requests.jsonl").read_text(encoding="utf-8") == before_reqs


def test_btw_snapshot_trims_unclosed_tail_repairs_orphans_and_preserves_sync_state(
    tmp_path: Path,
) -> None:
    home, _, cfg = _make_runtime_cfg(tmp_path)
    captured_messages: list[list[dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        captured_messages.append(body["messages"])
        return _sse_response(
            content="ok",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=_FakeShellBackend,
    ) as rt:
        # Simulate external hot edit on disk with both a mid-history orphan and an
        # unclosed trailing assistant(tool_calls), while NOT calling sync_external_edits().
        disk_items = [
            {"role": "user", "content": "u1"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_mid",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    }
                ],
            },
            {"role": "user", "content": "u2 edited externally"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_trailing_unclosed",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "b.py"}'},
                    }
                ],
            },
        ]
        atomic_write_bytes(
            rt.session_dir / "transcript.json",
            (json.dumps({"items": disk_items}, indent=2) + "\n").encode("utf-8"),
        )

        with rt.open_btw() as btw:
            # Trailing unclosed tool_call truncated at boundary 3; mid orphan repaired (+1).
            assert btw.snapshot_length == 4
            res = btw.ask("What happened?")
            assert res.status == "completed"

        sent = captured_messages[0][1:]
        assert sent == [
            {"role": "user", "content": "u1"},
            disk_items[1],
            {
                "role": "tool",
                "tool_call_id": "call_mid",
                "content": "[Interrupted before tool finished]",
            },
            {"role": "user", "content": "u2 edited externally"},
            {"role": "user", "content": "What happened?"},
        ]

        # open_btw() did NOT consume FileTranscriptStore.sync_external_edits()!
        assert isinstance(rt.agent.store, FileTranscriptStore)
        assert rt.agent.store.sync_external_edits() is True


def test_btw_corrupt_transcript_fails_fast_instead_of_empty_start(tmp_path: Path) -> None:
    home, _, cfg = _make_runtime_cfg(tmp_path)

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(lambda req: _sse_response(content="unused")),
        shell_backend_factory=_FakeShellBackend,
    ) as rt:
        atomic_write_bytes(rt.session_dir / "transcript.json", b"{corrupt json")
        with pytest.raises(InvalidTranscriptError):
            rt.open_btw()


def test_btw_dual_readonly_policy_guards_and_output_dir_read_access(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    home, workdir, cfg = _make_runtime_cfg(tmp_path, allow_outside_workdir=True)
    main_file = workdir / "code.py"
    main_file.write_text("x = 1\n", encoding="utf-8")

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(lambda req: _sse_response(content="ok")),
        shell_backend_factory=_FakeShellBackend,
    ) as rt:
        spilled_main = rt.output_dir / "output-0001.log"
        spilled_main.parent.mkdir(parents=True, exist_ok=True)
        spilled_main.write_text("main output log\n", encoding="utf-8")

        # Main session had allow_outside_workdir=True; btw MUST stay strictly read-only.
        with rt.open_btw() as btw:
            assert btw.policy.allow_outside_workdir is False
            assert btw.policy.allowed_write_roots == ()
            assert btw.policy.allowed_write_files == frozenset()
            assert [spec["function"]["name"] for spec in btw.agent._tool_specs] == ["read_file"]
            assert btw.agent._strategy is None
            assert btw.agent._trace is None

            spilled_btw = btw.output_dir / "output-0001.log"
            spilled_btw.write_text("btw log\n", encoding="utf-8")

            assert btw.policy.check_read("code.py") == main_file.resolve(strict=False)
            assert btw.policy.check_read(spilled_main) == spilled_main.resolve(strict=False)
            assert btw.policy.check_read(spilled_btw) == spilled_btw.resolve(strict=False)

            with pytest.raises(PathAccessError):
                btw.policy.check_read(outside)
            with pytest.raises(PathAccessError):
                btw.policy.check_write("code.py")
            with pytest.raises(PathAccessError):
                btw.policy.check_write(outside)

        with rt.open_btw(allow_read_file=False, max_turns=2) as btw_no_tools:
            assert btw_no_tools.agent._tool_specs == []
            assert btw_no_tools.agent._profile.max_turns == 2

        with pytest.raises(ValueError, match="max_turns"):
            rt.open_btw(max_turns=0)
        with pytest.raises(ValueError, match="max_turns"):
            rt.open_btw(max_turns=True)
        with pytest.raises(ValueError, match="allow_read_file"):
            rt.open_btw(allow_read_file="yes")  # type: ignore[arg-type]

        with rt.open_btw() as btw_bad_q:
            with pytest.raises(ValueError, match="Question must be a non-empty"):
                btw_bad_q.ask("   ")


def test_seam_btw_streaming_read_file_main_output_and_cancel(tmp_path: Path) -> None:
    home, workdir, cfg = _make_runtime_cfg(tmp_path)
    (workdir / "app.py").write_text("VALUE = 99\n", encoding="utf-8")
    wire_bodies: list[dict[str, Any]] = []
    phase = "main"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if phase == "main":
            wire_bodies.append(body)
            return _sse_response(
                content="Main checked.",
                usage={"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            )
        if len(body["messages"]) == 4:  # system(1) + snapshot(2) + side question(1) = 4
            return _sse_response(
                tool_calls=[
                    {
                        "id": "call_btw_read_app",
                        "function": {"name": "read_file", "arguments": '{"path": "app.py"}'},
                    },
                    {
                        "id": "call_btw_read_log",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps(
                                {
                                    "path": (
                                        tmp_path / "session" / "log" / "outputs" / "output-0001.log"
                                    ).as_posix()
                                }
                            ),
                        },
                    },
                ],
                usage={"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            )
        tool_msgs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        assert any("VALUE = 99" in msg for msg in tool_msgs)
        assert any("spilled detail line" in msg for msg in tool_msgs)
        return _sse_response(
            content="Verified VALUE = 99 and spilled log.",
            usage={"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
        )

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=_FakeShellBackend,
    ) as rt:
        rt.agent.run("Run main step")
        spilled = rt.output_dir / "output-0001.log"
        spilled.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(spilled, b"spilled detail line\n")

        phase = "btw"
        deltas: list[AgentEvent] = []
        with rt.open_btw(on_event=deltas.append) as btw:
            res = btw.ask("Verify app.py and the spilled log")
            assert res.status == "completed"
            assert res.final_text == "Verified VALUE = 99 and spilled log."
            assert any(ev.type == "llm_delta" for ev in deltas)
            assert any(ev.type == "tool_end" and not ev.data["is_error"] for ev in deltas)

        # Trace reconstructs main request losslessly with zero btw pollution.
        assert reconstruct_request(rt.trace_dir, 0) == wire_bodies[0]
        summary = json.loads((rt.trace_dir / "run_summary.json").read_text(encoding="utf-8"))
        assert summary["turns"] == 1
        assert summary["tool_calls"] == 0
        assert summary["tokens"]["total_tokens"] == 25

    # Mid-stream cancellation during /btw stops immediately without touching main session.
    cancel_evt = threading.Event()

    class CancelBtwStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            p1 = {"choices": [{"delta": {"role": "assistant", "content": "partial btw"}}]}
            p2 = {"choices": [{"delta": {"content": " unreachable"}}]}
            yield f"data: {json.dumps(p1)}\n\n".encode()
            cancel_evt.set()
            yield f"data: {json.dumps(p2)}\n\n".encode()
            yield b"data: [DONE]\n\n"

    home2, _, cfg2 = _make_runtime_cfg(tmp_path / "cancel_case")

    def cancel_handler(req: httpx.Request) -> httpx.Response:
        if phase == "main_cancel":
            return _sse_response(
                content="Main ok",
                usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=CancelBtwStream(),
        )

    phase = "main_cancel"
    with create_runtime(
        cfg2,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home2,
        provider_registry=_mock_registry(cancel_handler),
        shell_backend_factory=_FakeShellBackend,
    ) as rt2:
        rt2.agent.run("Main before cancel test")
        phase = "btw_cancel"
        with rt2.open_btw() as btw2:
            res_cancel = btw2.ask("Interrupted question", cancel=cancel_evt)
            assert res_cancel.status == "cancelled"
        assert rt2.agent.total_usage.total_tokens == 12
