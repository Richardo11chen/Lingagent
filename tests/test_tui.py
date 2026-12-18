"""Headless TUI tests: asyncio.run(app.run_test()) + MockTransport, no pytest-asyncio."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time
from typing import Any, Literal

import httpx
import pytest
from textual import events
from textual.widgets import Button, Input, OptionList, RadioButton, RadioSet, Static

from lingagent.core.types import ShellRunResult
from lingagent.providers import OpenAIChatProvider, ProviderRegistry
from lingagent.runtime import RuntimeConfig, create_runtime, resolve_runtime_config
from lingagent.tui.app import LingAgentTUIApp, _EventBridge
from lingagent.tui.panels import BtwComposer, BtwDrawer, ForkModal, RewindModal, SlashCompleter
from lingagent.tui.widgets import (
    AssistantMarkdown,
    Composer,
    FooterStatus,
    HeaderBar,
    ThinkingBlock,
    ToolCard,
    TranscriptView,
)


class _StubBackend:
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
        raise AssertionError("shell must not run in TUI unit tests")


def _make_config(tmp_path: Path, **overrides: Any) -> tuple[RuntimeConfig, Path, Path]:
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir(parents=True)
    work.mkdir(parents=True)
    merged = {"model": "gpt-test", "stream": False, **overrides}
    cfg = resolve_runtime_config(workdir=work, env={}, home=home, cwd=work, overrides=merged)
    return cfg, home, work


def _registry(handler: Any) -> ProviderRegistry:
    transport = httpx.MockTransport(handler)
    registry = ProviderRegistry()
    registry.register("openai", lambda **kw: OpenAIChatProvider(transport=transport, **kw))
    return registry


def _ok(message: dict[str, Any], usage: dict[str, Any] | None = None) -> httpx.Response:
    body: dict[str, Any] = {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "model": "gpt-test",
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _sse(chunks: list[str], usage: dict[str, Any] | None = None) -> httpx.Response:
    parts = [
        f"data: {json.dumps({'model': 'gpt-test', 'choices': [{'delta': {'content': c}}]})}\n\n"
        for c in chunks
    ]
    parts.append(
        "data: "
        + json.dumps(
            {
                "model": "gpt-test",
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                **({"usage": usage} if usage else {}),
            }
        )
        + "\n\n"
    )
    parts.append("data: [DONE]\n\n")
    return httpx.Response(200, text="".join(parts), headers={"content-type": "text/event-stream"})


class _Harness:
    """Assemble runtime + app exactly like run_tui_app, but headless-testable."""

    def __init__(self, cfg: RuntimeConfig, home: Path, handler: Any) -> None:
        self.bridge = _EventBridge()
        self.runtime = create_runtime(
            cfg,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            on_event=self.bridge.on_event,
            on_trace_warning=self.bridge.on_trace_warning,
            provider_registry=_registry(handler),
            shell_backend_factory=_StubBackend,
        )
        self.app = LingAgentTUIApp(self.runtime, self.bridge, cfg, home=home)
        self.bridge.attach(self.app)

    def close(self) -> None:
        self.bridge.detach()
        self.runtime.close()

    def __enter__(self) -> _Harness:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def test_streaming_markdown_and_footer_snapshot(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path, stream=True, context_window=1000)
    usage = {"prompt_tokens": 200, "completion_tokens": 5, "total_tokens": 205}

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _sse(["Hel", "lo ", "world"], usage)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("hi there")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                md = h.app.query_one(AssistantMarkdown)
                assert md.current_text == "Hello world"
                footer = h.app.query_one(FooterStatus)
                # Snapshot reads from AgentLoop, never UI-side accumulation.
                assert "200/1000 (20%)" in str(footer.content)
                assert "in 200 / out 5" in str(footer.content)
                assert "[IDLE]" in str(h.app.query_one(HeaderBar).content)
                assert h.app._main_busy is False

    asyncio.run(scenario())


def test_non_streamed_content_backfill(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)  # stream=False: no llm_delta at all

    async def scenario() -> None:
        with _Harness(
            cfg, home, lambda req: _ok({"role": "assistant", "content": "backfilled"})
        ) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("question")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                md = h.app.query_one(AssistantMarkdown)
                assert md.current_text == "backfilled"

    asyncio.run(scenario())


def test_toolcard_cross_turn_same_id_not_overwritten(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("file body", encoding="utf-8")
    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return _ok(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": "note.txt"}),
                            },
                        }
                    ],
                }
            )
        if turn == 2:
            # Compatible model reuses the same tool_call id in a later turn.
            return _ok(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": "note.txt"}),
                            },
                        }
                    ],
                }
            )
        return _ok({"role": "assistant", "content": "done reading"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("read it twice")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                cards = list(h.app.query(ToolCard))
                assert len(cards) == 2
                assert all("ok" in str(c.content) for c in cards)
                assert len(h.app._toolcards) == 2
                assert h.app.query_one(AssistantMarkdown).current_text == "done reading"

    asyncio.run(scenario())


def _blocking_handler(release: threading.Event, reached: dict[str, Any] | None = None) -> Any:
    def handler(req: httpx.Request) -> httpx.Response:
        if reached is not None:
            reached["main"] = True
        release.wait(timeout=10)
        return _ok({"role": "assistant", "content": "released"})

    return handler


def test_main_busy_rejects_second_submit(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _blocking_handler(release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("first")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._main_busy is True
                composer.load_text("second")
                await pilot.press("enter")
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                user_lines = [c for c in view.children if "user-line" in c.classes]
                assert len(user_lines) == 1  # second submit rejected, no second worker
                assert len(list(h.app.workers)) == 1
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert h.app._main_busy is False

    asyncio.run(scenario())


def test_esc_interrupts_running_task(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")
    release = threading.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        release.wait(timeout=10)
        # A tool-call response routes through the pre-dispatch cancel check,
        # so the pending cancellation deterministically yields status=cancelled.
        return _ok(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "note.txt"}),
                        },
                    }
                ],
            }
        )

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("slow task")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._main_busy is True
                await pilot.press("escape")
                await pilot.pause()
                assert h.app._main_cancel is not None and h.app._main_cancel.is_set()
                assert "[CANCELLING]" in str(h.app.query_one(HeaderBar).content)
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                assert any("[cancelled]" in str(getattr(c, "content", "")) for c in view.children)
                assert h.app._main_busy is False
                assert "[IDLE]" in str(h.app.query_one(HeaderBar).content)

    asyncio.run(scenario())


def test_ctrl_c_tri_state(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()
    reached: dict[str, Any] = {}

    async def scenario() -> None:
        with _Harness(cfg, home, _blocking_handler(release, reached)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                # 1. Selection present: copy wins over everything else.
                composer.load_text("hello world")
                composer.select_all()
                await pilot.pause()
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.clipboard == "hello world"
                assert h.app._main_busy is False
                # 2. Running without selection: cancel the run.
                composer.clear()
                composer.load_text("slow")
                await pilot.press("enter")
                # Wait until the worker is actually inside the provider call:
                # cancelling before that lets agent.run short-circuit at the
                # pre-request check and reset _main_cancel to None (platform /
                # load-dependent thread timing).
                deadline = time.monotonic() + 10
                while not reached.get("main") and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                assert reached.get("main")
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app._main_cancel is not None and h.app._main_cancel.is_set()
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                # 3. Idle: first press warns, second within 2s quits.
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.return_code is None
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.return_code == 0

    asyncio.run(scenario())


def test_composer_newline_and_history_keys(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("line one")
                await pilot.press("ctrl+j")
                await pilot.pause()
                # load_text leaves the cursor at the start; the newline lands
                # at the cursor, so assert the line count, not the exact text.
                assert composer.document.line_count == 2
                await pilot.press("shift+enter")
                await pilot.pause()
                assert composer.document.line_count == 3
                composer.clear()
                composer.load_text("first question")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                composer.load_text("second question")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                # Up at the first row recalls history backwards.
                await pilot.press("up")
                await pilot.pause()
                assert composer.text == "second question"
                await pilot.press("up")
                await pilot.pause()
                assert composer.text == "first question"
                await pilot.press("down")
                await pilot.pause()
                assert composer.text == "second question"

    asyncio.run(scenario())


def test_thinking_block_and_ctrl_t_toggle(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app._on_llm_delta({"kind": "thinking", "text": "pondering"})
                # The mount is async and the text lands on the next flush tick;
                # pause until the block is in the DOM with its buffered text.
                block = None
                for _ in range(40):
                    await pilot.pause()
                    blocks = h.app.query(ThinkingBlock)
                    if blocks and blocks.first().current_text == "pondering":
                        block = blocks.first()
                        break
                assert block is not None
                assert block.current_text == "pondering"
                assert block.expanded is False
                assert "Ctrl+T" in str(block.content)
                await pilot.press("ctrl+t")
                await pilot.pause()
                assert block.expanded is True
                assert "pondering" in str(block.content)
                await pilot.press("ctrl+t")
                await pilot.pause()
                assert block.expanded is False

    asyncio.run(scenario())


def test_quit_waits_for_workers(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _blocking_handler(release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("slow")
                await pilot.press("enter")
                await pilot.pause()
                # Drive quit as a task: pilot.press would block until the action
                # finishes, hiding the very wait invariant under test.
                quit_task = asyncio.create_task(h.app.action_quit())
                await asyncio.sleep(0.2)
                assert not quit_task.done()  # blocked worker holds the exit
                assert h.app.return_code is None
                assert h.app._main_cancel is not None and h.app._main_cancel.is_set()
                release.set()
                await quit_task
                assert h.app.return_code == 0
                assert h.bridge._app is None  # detached before provider release

    asyncio.run(scenario())


def test_footer_warning_and_header_truncation(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path, context_window=1000)
    usage = {"prompt_tokens": 800, "completion_tokens": 10, "total_tokens": 810}

    async def scenario() -> None:
        with _Harness(
            cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"}, usage)
        ) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("fill context")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                footer = h.app.query_one(FooterStatus)
                assert "800/1000 (80%)" in str(footer.content)
                assert "warning" in footer.classes
                header = h.app.query_one(HeaderBar)
                workdir_str = work.as_posix()
                if len(workdir_str) > 40:
                    assert "…" in str(header.content)
                    assert workdir_str[-20:] in str(header.content)

    asyncio.run(scenario())


def _system_texts(view: TranscriptView) -> list[str]:
    return [str(getattr(c, "content", "")) for c in view.children]


def test_commands_help_status_unknown_and_write_blocked(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _blocking_handler(release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("/help")
                await pilot.press("enter")
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                assert any("/compact" in t and "/rewind" in t for t in _system_texts(view))
                composer.load_text("/status")
                await pilot.press("enter")
                await pilot.pause()
                assert any("session:" in t for t in _system_texts(view))
                composer.load_text("/bogus")
                await pilot.press("enter")
                await pilot.pause()
                assert any("Unknown command: /bogus" in t for t in _system_texts(view))
                # While the main task runs, write commands are blocked.
                composer.load_text("slow main")
                await pilot.press("enter")
                await pilot.pause()
                composer.load_text("/compact")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._compact_busy is False
                assert not any("Compacted" in t for t in _system_texts(view))
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()

    asyncio.run(scenario())


def test_compact_command_pass_through_profile(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path, context_strategy="pass_through")

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/compact keep facts")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                assert any("not available or not needed" in t for t in _system_texts(view))
                assert "[IDLE]" in str(h.app.query_one(HeaderBar).content)

    asyncio.run(scenario())


def test_clone_and_fork_commands(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("seed question")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                clone_target = tmp_path / "cloned"
                composer.load_text(f"/clone {clone_target.as_posix()}")
                await pilot.press("enter")
                await pilot.pause()
                assert (clone_target / "transcript.json").exists()
                assert any("Cloned session to" in t for t in _system_texts(view))
                composer.load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                # No-arg /fork now opens the interactive picker; Esc dismisses it.
                assert isinstance(h.app.screen, ForkModal)
                await pilot.press("escape")
                await pilot.pause()
                assert not isinstance(h.app.screen, ForkModal)
                fork_target = tmp_path / "forked"
                composer.load_text(f"/fork 0 {fork_target.as_posix()}")
                await pilot.press("enter")
                await pilot.pause()
                assert (fork_target / "transcript.json").exists()
                assert any("Forked session at #0" in t for t in _system_texts(view))
                composer.load_text("/fork 999")
                await pilot.press("enter")
                await pilot.pause()
                assert any("not a safe fork boundary" in t for t in _system_texts(view))

    asyncio.run(scenario())


def test_rewind_listing_and_chat_rewind(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("before rewind")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                composer.load_text("/rewind list")
                await pilot.press("enter")
                await pilot.pause()
                # /rewind list opens the interactive picker (issue #55); Esc dismisses.
                assert isinstance(h.app.screen, RewindModal)
                await pilot.press("escape")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                cp_id = h.runtime.list_checkpoints()[0].id
                composer.load_text(f"/rewind {cp_id} --chat")
                await pilot.press("enter")
                await pilot.pause()
                texts = _system_texts(view)
                assert any(f"Rewound to {cp_id} (chat=yes, code=no" in t for t in texts)
                # One-shot runtime (#55): pre_rewind_checkpoint is always None, so
                # the TUI prints no undo line even though its source is unchanged.
                assert not any("Undo with" in t for t in texts)
                # Chat reverted to the pre-run snapshot: the seeded turn is gone.
                assert not any("before rewind" in t for t in texts)
                # Footer refreshed from the agent snapshot after rewind.
                footer = str(h.app.query_one(FooterStatus).content)
                assert str(h.runtime.agent.last_prompt_tokens) in footer

    asyncio.run(scenario())


def _resume_config(
    tmp_path: Path, items: list[dict[str, Any]] | None, *, raw: bytes | None = None
) -> tuple[Any, Path, Path]:
    home = tmp_path / "home"
    work = tmp_path / "work"
    sess = tmp_path / "sess"
    home.mkdir(parents=True)
    work.mkdir(parents=True)
    sess.mkdir(parents=True)
    if items is not None:
        (sess / "transcript.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    if raw is not None:
        (sess / "transcript.json").write_bytes(raw)
    cfg = resolve_runtime_config(
        workdir=work,
        env={},
        home=home,
        cwd=work,
        overrides={"model": "gpt-test", "stream": False},
        resume=str(sess),
    )
    return cfg, home, sess


def test_resume_replay_pairing_orphan_and_cap(tmp_path: Path) -> None:
    items: list[dict[str, Any]] = [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": "using a tool",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                },
                {
                    "id": "call_orphan",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "true"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
        {"role": "assistant", "content": "final answer"},
    ]
    cfg, home, _sess = _resume_config(tmp_path, items)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                texts = _system_texts(view)
                assert any("You: hello" in t for t in texts)
                cards = list(h.app.query(ToolCard))
                assert len(cards) == 2
                assert any("ok" in str(c.content) for c in cards)
                assert any("interrupted" in str(c.content) for c in cards)
                mds = list(h.app.query(AssistantMarkdown))
                assert [m.current_text for m in mds] == ["using a tool", "final answer"]

    asyncio.run(scenario())

    # Over-long history: only the last 100 items render, with an omission banner.
    many = [{"role": "user", "content": f"q{i}"} for i in range(150)]
    cfg2, home2, _sess2 = _resume_config(tmp_path / "cap", many)

    async def cap_scenario() -> None:
        with _Harness(cfg2, home2, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                texts = _system_texts(view)
                assert any("50 earlier messages omitted" in t for t in texts)
                assert not any("You: q0" in t for t in texts)
                assert any("You: q149" in t for t in texts)

    asyncio.run(cap_scenario())


def test_resume_corrupt_transcript_banner(tmp_path: Path) -> None:
    cfg, home, sess = _resume_config(tmp_path, None, raw=b"{corrupt")
    # Realistic bad disk: a prior good run left a last_good backup to roll back to.
    state = sess / ".state"
    state.mkdir()
    (state / "transcript.last_good.json").write_text(
        json.dumps({"items": [{"role": "user", "content": "earlier good turn"}]}),
        encoding="utf-8",
    )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                assert any("transcript unreadable" in t for t in _system_texts(view))
                # The app stays usable; the first run self-heals the store.
                h.app.query_one(Composer).load_text("fresh start")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert h.app.query_one(AssistantMarkdown).current_text == "ok"

    asyncio.run(scenario())


def test_checkpoint_per_run_and_bad_disk_warning(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("checkpoint label")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                records = h.runtime.list_checkpoints()
                assert len(records) == 1
                assert records[0].label == "checkpoint label"

    asyncio.run(scenario())

    cfg2, home2, _work2 = _make_config(tmp_path / "bad")

    async def bad_scenario() -> None:
        with _Harness(cfg2, home2, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:

            def broken_checkpoint(*, label: str) -> Any:
                raise OSError("disk on fire")

            h.runtime.create_checkpoint = broken_checkpoint  # type: ignore[method-assign]
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("still runs")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                # Checkpoint failure is a non-blocking warning, never a crash.
                assert h.app.query_one(AssistantMarkdown).current_text == "ok"
                assert h.app._main_busy is False

    asyncio.run(bad_scenario())


def test_autoscroll_follow_pause_and_resume(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 20)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                for i in range(60):
                    view.add_system(f"line {i}")
                # Let the deferred follow-scrolls settle before scrolling up.
                for _ in range(20):
                    await pilot.pause()
                    if view.max_scroll_y > 0 and view.scroll_offset.y >= view.max_scroll_y - 1:
                        break
                assert view._follow is True
                assert view.scroll_offset.y >= view.max_scroll_y - 1
                # Scrolling up pauses the follow (no animation: apply synchronously).
                view.scroll_home(animate=False, immediate=True)
                await pilot.pause()
                assert view._follow is False
                # New content while paused must not re-enable the follow.
                view.add_system("while reading history")
                await pilot.pause()
                assert view._follow is False
                # Submitting a new message resumes the follow.
                view.resume_follow()
                await pilot.pause()
                assert view._follow is True
                assert view.scroll_offset.y >= view.max_scroll_y - 1

    asyncio.run(scenario())


def test_tcss_resource_is_packaged() -> None:
    from importlib.resources import files

    assert files("lingagent.tui").joinpath("app.tcss").is_file()


def test_event_mapping_retry_compaction_and_error(tmp_path: Path) -> None:
    from lingagent.core.types import AgentEvent

    cfg, home, _work = _make_config(tmp_path, context_window=1000)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                h.bridge.on_event(
                    AgentEvent(
                        type="retry",
                        data={"attempt": 1, "max_retries": 3, "delay_s": 0.5, "error": "boom"},
                    )
                )
                h.bridge.on_event(
                    AgentEvent(
                        type="context_compacted",
                        data={"kind": "manual", "before_tokens": 900, "after_tokens": 300},
                    )
                )
                h.bridge.on_event(AgentEvent(type="compaction_superseded", data={"kind": "micro"}))
                h.bridge.on_event(AgentEvent(type="error", data={"error": "provider down"}))
                await pilot.pause()
                texts = _system_texts(view)
                assert any("[retry 1/3] boom" in t for t in texts)
                assert any("[compacted manual] 900 -> 300" in t for t in texts)
                assert any("superseded" in t for t in texts)
                assert any("[error] provider down" in t for t in texts)

    asyncio.run(scenario())


def test_delta_throttle_batching_and_reentrancy(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                # Many deltas inside one tick merge into a single update.
                for piece in ("a", "b", "c", "d"):
                    h.app._on_llm_delta({"kind": "text", "text": piece})
                await h.app._flush_buffers(force=True)
                md = h.app.query_one(AssistantMarkdown)
                assert md.current_text == "abcd"
                # Reentrancy: while a flush holds the lock, a non-forced tick is
                # skipped (merged into the next round); once free it lands.
                h.app._on_llm_delta({"kind": "text", "text": "e"})
                await h.app._flush_lock.acquire()
                try:
                    await h.app._flush_buffers()
                    assert md.current_text == "abcd"
                finally:
                    h.app._flush_lock.release()
                await h.app._flush_buffers()
                assert md.current_text == "abcde"
                # A forced flush serializes behind the lock (waits), unlike a
                # non-forced tick which skips. Drive it as a task (not a message
                # handler) so holding the lock does not deadlock pilot.pause.
                h.app._on_llm_delta({"kind": "text", "text": "f"})
                await h.app._flush_lock.acquire()
                task = asyncio.create_task(h.app._flush_buffers(force=True))
                await asyncio.sleep(0.05)
                assert not task.done()  # force waits on the held lock
                h.app._flush_lock.release()
                await task
                assert md.current_text == "abcdef"

    asyncio.run(scenario())


def test_slash_exit_quits(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/exit")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app.return_code == 0

    asyncio.run(scenario())


def test_header_workdir_left_truncation(tmp_path: Path) -> None:
    deep = tmp_path / ("nested-" * 8) / "work"
    deep.mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()
    cfg = resolve_runtime_config(
        workdir=deep, env={}, home=home, cwd=deep, overrides={"model": "gpt-test"}
    )
    assert len(cfg.workdir.as_posix()) > 40

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                header_text = str(h.app.query_one(HeaderBar).content)
                assert "…" in header_text
                assert cfg.workdir.as_posix()[-20:] in header_text
                assert cfg.workdir.as_posix()[:20] not in header_text

    asyncio.run(scenario())


def test_run_tui_signature_takes_runtime_config() -> None:
    import inspect

    from lingagent.tui import run_tui

    sig = inspect.signature(run_tui)
    assert list(sig.parameters) == [
        "config",
        "show_thinking",
        "env",
        "home",
        "provider_registry",
        "shell_backend_factory",
    ]
    assert sig.parameters["config"].annotation in ("RuntimeConfig", RuntimeConfig)
    assert sig.return_annotation in ("int", int)


def test_run_tui_full_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.tui import run_tui

    cfg, home, _work = _make_config(tmp_path)
    captured: dict[str, Any] = {}

    def headless_run(self: LingAgentTUIApp) -> None:
        captured["runtime"] = self.runtime
        captured["bridge"] = self.bridge
        captured["provider"] = self.runtime._provider

        async def drive() -> None:
            async with self.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                self.bridge.on_trace_warning("disk hiccup")
                await pilot.pause()
                texts = _system_texts(self.query_one(TranscriptView))
                assert any("[trace] disk hiccup" in t for t in texts)
                self.exit()

        asyncio.run(drive())

    monkeypatch.setattr(LingAgentTUIApp, "run", headless_run)
    code = run_tui(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_registry(lambda req: _ok({"role": "assistant", "content": "ok"})),
        shell_backend_factory=_StubBackend,
    )
    assert code == 0
    # Provider pool released and bridge detached after the app loop ends.
    assert captured["provider"]._client.is_closed
    assert captured["bridge"]._app is None


def test_command_error_paths(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                view = h.app.query_one(TranscriptView)
                # /rewind with no checkpoints yet.
                composer.load_text("/rewind")
                await pilot.press("enter")
                await pilot.pause()
                assert any("No checkpoints recorded yet." in t for t in _system_texts(view))
                # /clone onto the workdir itself: overlap rejected.
                composer.load_text(f"/clone {work.as_posix()}")
                await pilot.press("enter")
                await pilot.pause()
                assert any("[clone error]" in t for t in _system_texts(view))
                # /fork with a non-numeric index: usage line.
                composer.load_text("/fork abc")
                await pilot.press("enter")
                await pilot.pause()
                assert any("Usage: /fork" in t for t in _system_texts(view))
                # /rewind with an unknown id: error line, app stays usable.
                composer.load_text("/rewind cp-9999")
                await pilot.press("enter")
                await pilot.pause()
                assert any("[rewind error]" in t for t in _system_texts(view))
                assert h.app._main_busy is False

    asyncio.run(scenario())


def test_toolcard_click_expands_args(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")
    turn = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return _ok(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": "note.txt"}),
                            },
                        }
                    ],
                }
            )
        return _ok({"role": "assistant", "content": "done"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("read")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                card = h.app.query_one(ToolCard)
                collapsed_text = str(card.content)
                assert "note.txt" in collapsed_text
                await pilot.click(ToolCard)
                await pilot.pause()
                expanded_text = str(card.content)
                assert '"path": "note.txt"' in expanded_text
                assert "output_file" in expanded_text or len(expanded_text) > len(collapsed_text)

    asyncio.run(scenario())


def test_run_error_and_compact_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.core.types import CompactionResult

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                composer = h.app.query_one(Composer)

                # Worker exception escapes as an error line, never a crash.
                def boom(*args: Any, **kwargs: Any) -> Any:
                    raise RuntimeError("provider exploded")

                monkeypatch.setattr(h.runtime.agent, "run", boom)
                composer.load_text("trigger error")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert any(
                    "[run error] RuntimeError: provider exploded" in t for t in _system_texts(view)
                )
                assert "[ERROR]" in str(h.app.query_one(HeaderBar).content)
                assert h.app._main_busy is False
                monkeypatch.undo()

                # /compact success summary from a real CompactionResult shape.
                monkeypatch.setattr(
                    h.runtime.agent,
                    "compact",
                    lambda focus=None: CompactionResult(
                        new_items=[], kind="manual", before_tokens=900, after_tokens=300
                    ),
                )
                composer.load_text("/compact")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert any("Compacted (manual): 900 -> 300" in t for t in _system_texts(view))
                monkeypatch.undo()

                # /compact failure surfaces as error text.
                def compact_boom(focus: str | None = None) -> Any:
                    raise RuntimeError("compact failed")

                monkeypatch.setattr(h.runtime.agent, "compact", compact_boom)
                composer.load_text("/compact")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert any(
                    "[compact error] RuntimeError: compact failed" in t for t in _system_texts(view)
                )
                assert "[IDLE]" in str(h.app.query_one(HeaderBar).content)

    asyncio.run(scenario())


def test_fork_error_paths_and_toolcard_edges(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                view = h.app.query_one(TranscriptView)
                # Corrupt the transcript on disk: /fork must report, not crash.
                (h.runtime.session_dir / "transcript.json").write_bytes(b"{bad")
                composer.load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                assert any("[fork error] transcript unreadable" in t for t in _system_texts(view))
                # Restore a valid transcript for the remaining checks.
                (h.runtime.session_dir / "transcript.json").write_text(
                    json.dumps({"items": [{"role": "user", "content": "seed"}]}),
                    encoding="utf-8",
                )
                # Fork target equal to the source session: overlap rejected.
                composer.load_text(f"/fork 0 {h.runtime.session_dir.as_posix()}")
                await pilot.press("enter")
                await pilot.pause()
                assert any("[fork error]" in t for t in _system_texts(view))

    asyncio.run(scenario())

    # White-box widget edges: long args truncation, non-JSON args, output_file line.
    from lingagent.tui.widgets import ToolCard

    long_args = json.dumps({"command": "x" * 120})
    card = ToolCard("id1", "bash", long_args)
    assert "..." in str(card.content)
    raw_card = ToolCard("id2", "bash", "not-json{{{")
    raw_card.mark_done(
        is_error=False, cancelled=False, elapsed_s=0.1, content_len=5, output_file="/tmp/out.log"
    )
    raw_card.toggle()
    text = str(raw_card.content)
    assert "not-json{{{" in text
    assert "output_file: /tmp/out.log" in text


def test_composer_empty_submit_and_history_edges(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                view = h.app.query_one(TranscriptView)
                # Empty submit is a no-op.
                await pilot.press("enter")
                await pilot.pause()
                assert not any("You:" in t for t in _system_texts(view))
                # Up with empty history just moves the cursor.
                await pilot.press("up")
                await pilot.pause()
                composer.load_text("one\ntwo")
                composer.move_cursor((1, 0))
                await pilot.pause()
                # Up mid-document moves the cursor, not the history.
                await pilot.press("up")
                await pilot.pause()
                assert composer.cursor_location[0] == 0
                assert composer.text == "one\ntwo"
                # Down at the last row with no history ahead clears nothing yet.
                composer.move_cursor((1, 3))
                await pilot.press("down")
                await pilot.pause()
                assert composer.text == "one\ntwo"
                # Submit, recall the entry, then down past the end clears back to empty.
                composer.clear()
                composer.load_text("submitted line")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                await pilot.press("up")
                await pilot.pause()
                assert composer.text == "submitted line"
                await pilot.press("down")
                await pilot.pause()
                assert composer.text == ""

    asyncio.run(scenario())


def test_follow_scroll_aborts_after_user_scrolls_up(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 20)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                # Directly exercise the position-mark guard (no scroll timing):
                # a mark far below the current position means the user scrolled up
                # while the follow scroll was pending, so it must abort even if the
                # reactive watch has not cleared the stale _follow flag yet.
                view._follow = True
                view._scroll_mark = view.scroll_offset.y + 50
                view._do_follow_scroll()
                assert view._follow is False
                # With the mark at the current position (still at the bottom), the
                # follow scroll proceeds and keeps following.
                view._follow = True
                view._scroll_mark = view.scroll_offset.y
                view._do_follow_scroll()
                assert view._follow is True

    asyncio.run(scenario())


def test_replay_skips_invalid_toolcall_entries(tmp_path: Path) -> None:
    # Strict transcript validation rejects malformed tool_calls upstream; the
    # renderer's skip branch is defense-in-depth, exercised directly here.
    items: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                "bogus-entry",
                {"id": "c1", "function": {"name": "bash", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(TranscriptView).render_history(items)
                await pilot.pause()
                cards = list(h.app.query(ToolCard))
                assert len(cards) == 1  # the non-dict entry is skipped, not fatal

    asyncio.run(scenario())


def test_compact_running_blocks_normal_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:

            def slow_compact(focus: str | None = None) -> Any:
                release.wait(timeout=10)
                return None

            monkeypatch.setattr(h.runtime.agent, "compact", slow_compact)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                view = h.app.query_one(TranscriptView)
                composer.load_text("/compact")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._compact_busy is True
                # A normal message during compaction must be rejected: no second
                # worker may touch the shared AgentLoop/store concurrently.
                composer.load_text("sneaky message")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._main_busy is False
                assert not any("You: sneaky message" in t for t in _system_texts(view))
                assert len(list(h.app.workers)) == 1
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert h.app._compact_busy is False

    asyncio.run(scenario())


def test_rewind_corrupt_index_error_line(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                state = h.runtime.session_dir / ".state" / "checkpoints"
                state.mkdir(parents=True, exist_ok=True)
                (state / "index.json").write_bytes(b"{corrupt index")
                h.app.query_one(Composer).load_text("/rewind")
                await pilot.press("enter")
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                assert any("[rewind error]" in t for t in _system_texts(view))
                assert h.app.return_code is None  # app survived, no fatal exit

    asyncio.run(scenario())


def test_resume_malformed_function_shape(tmp_path: Path) -> None:
    # The validator tolerates a truthy non-dict `function`; replay must not crash.
    items = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": "oops"}],
        },
    ]
    cfg, home, _sess = _resume_config(tmp_path, items)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                assert h.app.return_code is None  # no fatal AttributeError exit
                cards = list(h.app.query(ToolCard))
                assert len(cards) == 1
                assert "?" in str(cards[0].content)  # name fell back safely

    asyncio.run(scenario())


def test_resume_follow_with_pending_scroll(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 20)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                for i in range(60):
                    view.add_system(f"line {i}")
                for _ in range(20):
                    await pilot.pause()
                    if view.max_scroll_y > 0 and view.scroll_offset.y >= view.max_scroll_y - 1:
                        break
                # A follow scroll is pending; user scrolls up; a new message must
                # still resume the follow (the stale pending mark must not abort it).
                view._after_content()
                assert view._scroll_pending is True
                view.scroll_home(animate=False, immediate=True)
                view.resume_follow()
                for _ in range(20):
                    await pilot.pause()
                    if view.max_scroll_y > 0 and view.scroll_offset.y >= view.max_scroll_y - 1:
                        break
                assert view._follow is True
                assert view.scroll_offset.y >= view.max_scroll_y - 1

    asyncio.run(scenario())


def test_rewind_note_and_one_shot_no_undo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.context.checkpoint import CheckpointRecord
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    rec = CheckpointRecord(id="cp-0001", created_at="2026-12-17", label="seed", message_count=1)
    pre = CheckpointRecord(id="cp-0002", created_at="2026-12-17", label="pre", message_count=2)
    result = RewindResult(
        checkpoint=rec,
        mode="both",
        chat_reverted=True,
        code_reverted=False,
        # Deprecated compat field (#55): even if a caller sets it, the TUI must
        # not surface an undo line — rewind is one-shot.
        pre_rewind_checkpoint=pre,
        restored_paths=(),
        deleted_paths=(),
        skipped_gitlinks=(),
        note="workspace is not a Git repo; chat only",
    )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "rewind", lambda *a, **k: result)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/rewind cp-0001")
                await pilot.press("enter")
                await pilot.pause()
                texts = _system_texts(h.app.query_one(TranscriptView))
                assert any("chat=yes, code=no" in t for t in texts)
                assert any("Note: workspace is not a Git repo" in t for t in texts)
                # One-shot (#55): no undo line even with the deprecated field set.
                assert not any("Undo with" in t for t in texts)

    asyncio.run(scenario())


def test_fork_target_with_spaces(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("seed")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                spaced = tmp_path / "fork target with spaces"
                composer.load_text(f"/fork 0 {spaced.as_posix()}")
                await pilot.press("enter")
                await pilot.pause()
                assert (spaced / "transcript.json").exists()
                assert any(
                    "Forked session at #0" in t
                    for t in _system_texts(h.app.query_one(TranscriptView))
                )

    asyncio.run(scenario())


def test_shutdown_workers_sync_cancels_and_joins(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()
    started = threading.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        started.set()
        release.wait(timeout=10)
        return _ok({"role": "assistant", "content": "ok"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("slow")
                await pilot.press("enter")
                for _ in range(100):
                    await pilot.pause()
                    if started.is_set():
                        break
                assert started.is_set()
                assert h.app._worker_events  # the live worker is tracked
                done = threading.Event()

                def shutdown() -> None:
                    h.app._shutdown_workers_sync(timeout=10)
                    done.set()

                t = threading.Thread(target=shutdown)
                t.start()
                for _ in range(40):
                    await asyncio.sleep(0.05)
                    if h.app._main_cancel is not None and h.app._main_cancel.is_set():
                        break
                assert h.app._main_cancel is not None and h.app._main_cancel.is_set()
                assert not done.is_set()  # still joining the blocked worker
                release.set()
                for _ in range(100):
                    await asyncio.sleep(0.05)
                    if done.is_set():
                        break
                assert done.is_set()  # joined once the worker finished
                assert not h.app._worker_events

    asyncio.run(scenario())


def test_run_tui_app_fatal_path_joins_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.tui import run_tui

    cfg, home, _work = _make_config(tmp_path)
    captured: dict[str, Any] = {}
    holder: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        # Block until the cancel event is set: only run_tui_app's cleanup sets it.
        cancel = holder.get("cancel")
        if cancel is not None:
            cancel.wait(timeout=10)
        return _ok({"role": "assistant", "content": "ok"})

    def fake_run(self: LingAgentTUIApp) -> None:
        # Mimic a fatal exit that returns while a worker is still blocked. A plain
        # thread (not @work/run_test, whose headless shutdown would itself wait for
        # workers and mask the finally guarantee) registers the same completion
        # event contract as _run_main_worker.
        captured["provider"] = self.runtime._provider
        captured["app"] = self
        self._main_cancel = threading.Event()
        holder["cancel"] = self._main_cancel
        done = threading.Event()
        captured["done"] = done
        self._worker_events.add(done)

        def work() -> None:
            try:
                self.runtime.agent.run("slow", cancel=self._main_cancel)
            finally:
                done.set()
                self._worker_events.discard(done)

        threading.Thread(target=work, daemon=True).start()
        time.sleep(0.1)  # let the worker start, then return without waiting

    monkeypatch.setattr(LingAgentTUIApp, "run", fake_run)
    run_tui(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_registry(handler),
        shell_backend_factory=_StubBackend,
    )
    # The finally canceled+waited for the worker before the Provider pool closed.
    # Assert worker completion (not a handler-side flag: cancel may land before the
    # worker reaches the handler, so agent.run can short-circuit pre-request).
    assert captured["done"].is_set()
    assert captured["provider"]._client.is_closed
    assert not captured["app"]._worker_events


def test_busy_blocks_rewind_allows_readonly(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _blocking_handler(release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                view = h.app.query_one(TranscriptView)
                composer.load_text("slow main")
                await pilot.press("enter")
                await pilot.pause()
                composer.load_text("/rewind")
                await pilot.press("enter")
                await pilot.pause()
                assert not any("Checkpoints:" in t for t in _system_texts(view))
                composer.load_text("/status")
                await pilot.press("enter")
                await pilot.pause()
                assert any("session:" in t for t in _system_texts(view))
                composer.load_text("/help")
                await pilot.press("enter")
                await pilot.pause()
                assert any("/compact" in t for t in _system_texts(view))
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()

    asyncio.run(scenario())


def test_footer_snapshot_not_accumulated(tmp_path: Path) -> None:
    from lingagent.core.types import AgentEvent

    cfg, home, _work = _make_config(tmp_path, context_window=1000)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                # Pin the agent snapshot; the footer must read it verbatim after
                # compaction events, never a UI-side accumulated value.
                h.runtime.agent._last_prompt_tokens = 500
                h.bridge.on_event(
                    AgentEvent(
                        type="context_compacted",
                        data={"kind": "manual", "before_tokens": 900, "after_tokens": 500},
                    )
                )
                await pilot.pause()
                assert "500/1000 (50%)" in str(h.app.query_one(FooterStatus).content)
                # Change the snapshot, then fire superseded ALONE: its own
                # _refresh_footer must be what updates the footer to 600.
                h.runtime.agent._last_prompt_tokens = 600
                h.bridge.on_event(AgentEvent(type="compaction_superseded", data={"kind": "micro"}))
                await pilot.pause()
                footer = str(h.app.query_one(FooterStatus).content)
                assert "600/1000 (60%)" in footer

    asyncio.run(scenario())


def test_force_flush_and_event_triggered_flush(tmp_path: Path) -> None:
    from lingagent.core.types import AgentEvent

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app._on_llm_delta({"kind": "text", "text": "buf"})
                # A forced flush lands the buffered text immediately.
                await h.app._flush_buffers(force=True)
                md1 = h.app.query_one(AssistantMarkdown)
                assert md1.current_text == "buf"
                # turn_start force-flushes the pending buffer into the current
                # turn's markdown, then resets for the next turn.
                h.app._on_llm_delta({"kind": "text", "text": "X"})
                h.bridge.on_event(AgentEvent(type="turn_start", data={}, turn=2))
                await pilot.pause()
                assert md1.current_text == "bufX"
                # A new-turn delta plus run_end force-flushes a fresh markdown.
                h.app._on_llm_delta({"kind": "text", "text": "more"})
                h.bridge.on_event(
                    AgentEvent(
                        type="run_end",
                        data={"status": "completed", "turns": 2, "usage": None, "error": None},
                    )
                )
                await pilot.pause()
                mds = list(h.app.query(AssistantMarkdown))
                assert mds[-1].current_text == "more"

    asyncio.run(scenario())


def test_idle_esc_noop_and_quit_alias_and_unknown_command(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("escape")  # idle: no-op, no crash
                await pilot.pause()
                assert "[IDLE]" in str(h.app.query_one(HeaderBar).content)
                composer = h.app.query_one(Composer)
                composer.load_text("/nope")
                await pilot.press("enter")
                await pilot.pause()
                assert any(
                    "Unknown command: /nope" in t
                    for t in _system_texts(h.app.query_one(TranscriptView))
                )
                composer.load_text("/quit")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app.return_code == 0

    asyncio.run(scenario())


def test_footer_75_boundary(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path, context_window=1000)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                footer = h.app.query_one(FooterStatus)
                h.runtime.agent._last_prompt_tokens = 750
                h.app._refresh_footer()
                assert "warning" not in footer.classes  # exactly 75%: no warning
                h.runtime.agent._last_prompt_tokens = 760
                h.app._refresh_footer()
                assert "warning" in footer.classes  # 76% (>75%): warning

    asyncio.run(scenario())


def test_ctrl_c_double_press_timeout(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.return_code is None
                # Simulate the first press being >2s ago (no global clock patch:
                # Textual's own timers rely on time.monotonic).
                h.app._last_ctrl_c = time.monotonic() - 3.0
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.return_code is None  # timed out: warns again, no quit
                # A fresh first press, then a quick second within 2s quits.
                h.app._last_ctrl_c = time.monotonic()
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.return_code == 0

    asyncio.run(scenario())


def test_render_history_orphan_tool_and_unknown_role(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    items = [
        {"role": "tool", "tool_call_id": "no-card", "content": "orphan result"},
        {"role": "mystery", "content": "unknown role"},
        {"role": "user", "content": "real"},
    ]

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(TranscriptView).render_history(items)
                await pilot.pause()
                texts = _system_texts(h.app.query_one(TranscriptView))
                assert any("You: real" in t for t in texts)
                assert not any("orphan result" in t for t in texts)  # no card: skipped
                assert h.app.return_code is None

    asyncio.run(scenario())


def test_thinking_multi_delta_append(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app._on_llm_delta({"kind": "thinking", "text": "first "})
                h.app._on_llm_delta({"kind": "thinking", "text": "second"})
                await h.app._flush_buffers(force=True)
                block = h.app.query_one(ThinkingBlock)
                assert block.current_text == "first second"  # appended, not replaced
                assert len(list(h.app.query(ThinkingBlock))) == 1  # one block reused

    asyncio.run(scenario())


def test_tool_start_forces_flush(tmp_path: Path) -> None:
    from lingagent.core.types import AgentEvent

    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app._on_llm_delta({"kind": "text", "text": "pending body"})
                # tool_start force-flushes the pending buffer and switches the badge.
                h.bridge.on_event(
                    AgentEvent(
                        type="tool_start",
                        data={"id": "c1", "name": "read_file", "args": {"path": "note.txt"}},
                        turn=1,
                    )
                )
                await pilot.pause()
                assert h.app.query_one(AssistantMarkdown).current_text == "pending body"
                assert "[TOOL: read_file]" in str(h.app.query_one(HeaderBar).content)

    asyncio.run(scenario())


def test_rewind_no_pre_rewind_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.context.checkpoint import CheckpointRecord
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    rec = CheckpointRecord(id="cp-0001", created_at="2026-12-17", label="seed", message_count=1)
    result = RewindResult(
        checkpoint=rec,
        mode="chat",
        chat_reverted=True,
        code_reverted=False,
        pre_rewind_checkpoint=None,
        restored_paths=(),
        deleted_paths=(),
        skipped_gitlinks=(),
        note=None,
    )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "rewind", lambda *a, **k: result)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/rewind cp-0001 --chat")
                await pilot.press("enter")
                await pilot.pause()
                texts = _system_texts(h.app.query_one(TranscriptView))
                assert any("Rewound to cp-0001" in t for t in texts)
                assert not any("Undo with" in t for t in texts)  # no backup: no undo line

    asyncio.run(scenario())


def test_fork_target_with_consecutive_spaces(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                composer.load_text("seed")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                spaced = tmp_path / "fork  target"  # two consecutive spaces
                composer.load_text(f"/fork 0 {spaced.as_posix()}")
                await pilot.press("enter")
                await pilot.pause()
                assert (spaced / "transcript.json").exists()  # path not collapsed
                assert any(
                    "Forked session at #0" in t
                    for t in _system_texts(h.app.query_one(TranscriptView))
                )

    asyncio.run(scenario())


def test_real_run_fatal_path_cancels_before_executor_shutdown(tmp_path: Path) -> None:
    # Exercises the REAL App.run() (asyncio.run + shutdown_default_executor), not
    # a fake: on Python 3.12 the executor shutdown blocks before run() returns, so
    # cancel must be set in _shutdown (loop alive) or the blocked worker hangs.
    cfg, home, _work = _make_config(tmp_path)
    holder: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        cancel = holder.get("cancel")
        if cancel is not None:
            cancel.wait(timeout=30)
        return _ok({"role": "assistant", "content": "ok"})

    bridge = _EventBridge()
    runtime = create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        on_event=bridge.on_event,
        on_trace_warning=bridge.on_trace_warning,
        provider_registry=_registry(handler),
        shell_backend_factory=_StubBackend,
    )
    app = LingAgentTUIApp(runtime, bridge, cfg, home=home)
    bridge.attach(app)

    async def pilot_driver(pilot: Any) -> None:
        await pilot.pause()
        app._start_main("slow")
        holder["cancel"] = app._main_cancel
        await asyncio.sleep(0.1)
        # Raise inside an except block: Textual's fatal renderer (rich Traceback)
        # needs an active exception, exactly as the real message pump does.
        try:
            raise RuntimeError("boom")
        except RuntimeError as exc:
            app._handle_exception(exc)  # fatal path, no ExitApp

    t0 = time.monotonic()
    try:
        app.run(headless=True, size=(120, 40), auto_pilot=pilot_driver)
    except RuntimeError:
        pass  # the fatal exception is re-raised after shutdown
    elapsed = time.monotonic() - t0
    runtime.close()
    # Worker completed (cancel may land pre-request, so assert completion via the
    # tracked events, not a handler-side flag); early cancel avoids the 300s hang.
    assert not app._worker_events
    assert elapsed < 15  # not the 300s executor-shutdown hang
    assert bridge._app is None  # detached during _shutdown


def test_markup_disabled_no_crash_or_swallow(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                view = h.app.query_one(TranscriptView)
                # Uncontrolled text with Rich markup syntax must render literally,
                # neither swallowed ([red]) nor crashing on a stray close tag ([/]).
                composer = h.app.query_one(Composer)
                composer.load_text("hi [/] [red]raw[/] a[/b]")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app.return_code is None  # no MarkupError fatal exit
                user_lines = [
                    str(getattr(c, "content", ""))
                    for c in view.children
                    if "user-line" in c.classes
                ]
                assert any("[/]" in t and "[red]raw[/]" in t for t in user_lines)
                # Thinking and tool args likewise render bracket text literally.
                h.app._on_llm_delta({"kind": "thinking", "text": "ponder [/bold] [x]"})
                await h.app._flush_buffers(force=True)
                block = h.app.query_one(ThinkingBlock)
                assert block.current_text == "ponder [/bold] [x]"
                block.set_expanded(True)  # collapsed view shows only a summary
                await pilot.pause()
                assert "[/bold]" in str(block.content)
                card = view.new_toolcard("c1", "bash", {"command": "echo [/] [red]x[/]"})
                await pilot.pause()
                assert "[/]" in str(card.content)
                assert h.app.return_code is None

    asyncio.run(scenario())


def test_rewind_strict_flag_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.context.checkpoint import CheckpointRecord
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    rec = CheckpointRecord(id="cp-0001", created_at="2026-12-17", label="seed", message_count=1)
    result = RewindResult(
        checkpoint=rec,
        mode="chat",
        chat_reverted=True,
        code_reverted=False,
        pre_rewind_checkpoint=None,
        restored_paths=(),
        deleted_paths=(),
        skipped_gitlinks=(),
        note=None,
    )
    calls: list[tuple[str, str]] = []

    def fake_rewind(cp_id: str, *, mode: Literal["both", "chat", "code"] = "both") -> RewindResult:
        calls.append((cp_id, mode))
        return result

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "rewind", fake_rewind)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one(Composer)
                view = h.app.query_one(TranscriptView)

                async def run_cmd(text: str) -> None:
                    composer.load_text(text)
                    await pilot.press("enter")
                    await pilot.pause()

                # Typo flag must NOT silently fall back to mode="both".
                await run_cmd("/rewind cp-0001 --chat-only")
                assert any("Unknown flag" in t for t in _system_texts(view))
                assert calls == []
                # Conflicting flags rejected.
                await run_cmd("/rewind cp-0001 --chat --code")
                assert any("at most one" in t for t in _system_texts(view))
                assert calls == []
                # Extra argument rejected.
                await run_cmd("/rewind cp-0001 extra")
                assert any("Unexpected extra argument" in t for t in _system_texts(view))
                assert calls == []
                # No id defaults to the latest checkpoint (#55); with none recorded
                # it reports the empty message rather than a missing-id error.
                await run_cmd("/rewind --chat")
                assert any("No checkpoints recorded yet." in t for t in _system_texts(view))
                assert calls == []
                # Arbitrary order accepted: flag before id.
                await run_cmd("/rewind --chat cp-0001")
                assert calls == [("cp-0001", "chat")]

    asyncio.run(scenario())


def test_max_turns_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.core.types import AgentRunResult

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(
                h.runtime.agent,
                "run",
                lambda *a, **k: AgentRunResult(status="max_turns", turns=5),
            )
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("loop forever")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                texts = _system_texts(h.app.query_one(TranscriptView))
                assert any("[stopped: reached max_turns (5)]" in t for t in texts)
                assert "[IDLE]" in str(h.app.query_one(HeaderBar).content)

    asyncio.run(scenario())


def test_status_shows_trace_dir(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/status")
                await pilot.press("enter")
                await pilot.pause()
                texts = _system_texts(h.app.query_one(TranscriptView))
                assert any("session:" in t for t in texts)
                assert any("trace:" in t for t in texts)

    asyncio.run(scenario())


def test_render_history_duplicate_orphan_interrupted(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    items = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "dup", "function": {"name": "bash", "arguments": "{}"}}],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "dup", "function": {"name": "bash", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "dup", "content": "result"},
    ]

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(TranscriptView).render_history(items)
                await pilot.pause()
                cards = list(h.app.query(ToolCard))
                assert len(cards) == 2
                # The first (orphaned by the repeat) is retired, not left running.
                assert "interrupted" in str(cards[0].content)
                assert "ok" in str(cards[1].content)

    asyncio.run(scenario())


def _btw_routing_handler(
    main_release: threading.Event | None = None,
    btw_release: threading.Event | None = None,
    *,
    btw_tool_call: bool = False,
    reached: dict[str, Any] | None = None,
) -> Any:
    """Route by the last user message: BTW-prefixed prompts are side-session turns."""

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        last_user = ""
        for m in reversed(payload.get("messages", [])):
            if m.get("role") == "user":
                last_user = m.get("content") or ""
                break
        if isinstance(last_user, str) and last_user.startswith("BTW"):
            if reached is not None:
                reached["btw"] = True
            if btw_release is not None:
                btw_release.wait(timeout=30)
            if btw_tool_call:
                # A tool-call response routes through the pre-dispatch cancel
                # check, so a pending cancellation deterministically yields
                # status=cancelled (same trick as the main Esc test).
                return _ok(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": "note.txt"}),
                                },
                            }
                        ],
                    }
                )
            return _ok({"role": "assistant", "content": "btw-answer"})
        if main_release is not None:
            main_release.wait(timeout=30)
        return _ok({"role": "assistant", "content": "main-answer"})

    return handler


async def _wait_btw_idle(pilot: Any, app: LingAgentTUIApp, *, timeout_s: float = 10.0) -> None:
    """Poll until the side session is open and no ask is running (main may still run)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        await pilot.pause()
        if app._btw_session is not None and not app._btw_busy:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("btw session did not become idle in time")


def test_btw_command_opens_drawer_and_backfills(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW what is this?")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                view = drawer.query_one(TranscriptView)
                mds = list(view.query(AssistantMarkdown))
                assert mds and mds[-1].current_text == "btw-answer"
                # The side answer never lands in the main transcript.
                assert not list(h.app.query_one(TranscriptView).children)
                status = str(drawer.query_one("#btw-status", Static).content)
                assert "questions 1" in status
                assert "snapshot" in status
                assert "in " in status and "out " in status
                assert h.app._btw_session is not None

    asyncio.run(scenario())


def test_ctrl_b_opens_drawer_and_input_submits(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+b")
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                assert isinstance(h.app.focused, BtwComposer)
                drawer.query_one(BtwComposer).load_text("BTW hi")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                mds = list(drawer.query(AssistantMarkdown))
                assert mds and mds[-1].current_text == "btw-answer"
                assert not list(h.app.query_one(TranscriptView).children)

    asyncio.run(scenario())


def test_btw_concurrent_with_main_run(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    main_release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler(main_release=main_release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("MAIN go")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._main_busy is True
                # Open the drawer and complete two side turns while main is blocked.
                h.app.query_one("#composer", Composer).load_text("/btw BTW q1")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                drawer = h.app.query_one(BtwDrawer)
                drawer.query_one(BtwComposer).load_text("BTW q2")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                assert h.app._btw_session is not None
                assert h.app._btw_session.question_count == 2
                # The main task was never cancelled or unblocked by the side session.
                assert h.app._main_busy is True
                assert h.app._main_cancel is not None and not h.app._main_cancel.is_set()
                main_release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                main_mds = list(h.app.query_one(TranscriptView).query(AssistantMarkdown))
                assert main_mds and main_mds[-1].current_text == "main-answer"
                assert len(list(drawer.query(AssistantMarkdown))) == 2

    asyncio.run(scenario())


def test_open_btw_runs_off_ui_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, home, _work = _make_config(tmp_path)
    seen: dict[str, str] = {}

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            orig = h.runtime.open_btw

            def spy(**kwargs: Any) -> Any:
                seen["thread"] = threading.current_thread().name
                return orig(**kwargs)

            monkeypatch.setattr(h.runtime, "open_btw", spy)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert seen["thread"] != threading.main_thread().name

    asyncio.run(scenario())


def test_btw_corrupt_transcript_closes_drawer(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            (h.runtime.session_dir / "transcript.json").write_bytes(b"{corrupt")
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert any(
                    "[btw error]" in t for t in _system_texts(h.app.query_one(TranscriptView))
                )
                assert not h.app.query(BtwDrawer)
                assert h.app._btw_session is None

    asyncio.run(scenario())


def test_btw_esc_cancels_only_btw_while_main_runs(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")
    main_release = threading.Event()
    btw_release = threading.Event()

    async def scenario() -> None:
        with _Harness(
            cfg,
            home,
            _btw_routing_handler(
                main_release=main_release, btw_release=btw_release, btw_tool_call=True
            ),
        ) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("MAIN go")
                await pilot.press("enter")
                await pilot.pause()
                h.app.query_one("#composer", Composer).load_text("/btw BTW slow")
                await pilot.press("enter")
                deadline = time.monotonic() + 10
                while not h.app._btw_busy and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                assert h.app._btw_busy is True
                btw_cancel = h.app._btw_cancel
                main_cancel = h.app._main_cancel
                assert btw_cancel is not None and main_cancel is not None
                await pilot.press("escape")
                await pilot.pause()
                # Esc cancelled the side answer only; the main cancel is untouched.
                assert btw_cancel.is_set()
                assert not main_cancel.is_set()
                btw_release.set()
                deadline = time.monotonic() + 10
                drawer = h.app.query_one(BtwDrawer)
                while time.monotonic() < deadline:
                    await pilot.pause()
                    if any(
                        "[cancelled]" in t for t in _system_texts(drawer.query_one(TranscriptView))
                    ):
                        break
                    await asyncio.sleep(0.02)
                assert any(
                    "[cancelled]" in t for t in _system_texts(drawer.query_one(TranscriptView))
                )
                assert h.app._main_busy is True
                main_release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()

    asyncio.run(scenario())


def test_btw_close_paths_back_esc_button(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                provider: Any = h.runtime._provider
                for close_mode in ("back", "esc", "button"):
                    composer.focus()
                    await pilot.pause()
                    composer.load_text("/btw")
                    await pilot.press("enter")
                    await _wait_btw_idle(pilot, h.app)
                    session = h.app._btw_session
                    assert session is not None
                    if close_mode == "back":
                        # Focus moved to the drawer input on open; bring it back
                        # so Enter submits the main command, not a side question.
                        composer.focus()
                        await pilot.pause()
                        composer.load_text("/back")
                        await pilot.press("enter")
                    elif close_mode == "esc":
                        await pilot.press("escape")
                    else:
                        await pilot.click("#btw-close")
                    # Close is async (message handler -> drawer remove -> closer
                    # worker); poll for the end state instead of fixed pauses.
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        await pilot.pause()
                        if not h.app.query(BtwDrawer) and session.is_closed:
                            break
                        await asyncio.sleep(0.02)
                    await h.app.workers.wait_for_complete()
                    await pilot.pause()
                    assert not h.app.query(BtwDrawer)
                    assert session.is_closed  # closed after the worker wait
                    assert h.app._btw_session is None
                    # The shared Provider stays alive; focus returns to the main input.
                    assert not provider._client.is_closed
                    assert h.app.focused is composer
                # /back with no drawer is a gentle hint, not an error.
                composer.load_text("/back")
                await pilot.press("enter")
                await pilot.pause()
                assert any(
                    "No /btw drawer is open." in t
                    for t in _system_texts(h.app.query_one(TranscriptView))
                )

    asyncio.run(scenario())


def test_btw_close_waits_ask_worker_before_session_close(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    btw_release = threading.Event()
    reached: dict[str, Any] = {}

    async def scenario() -> None:
        with _Harness(
            cfg, home, _btw_routing_handler(btw_release=btw_release, reached=reached)
        ) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW slow")
                await pilot.press("enter")
                # Wait for the handler to be reached: closing before the worker
                # runs would let agent.run short-circuit pre-request and the
                # session would close immediately (platform thread timing).
                deadline = time.monotonic() + 10
                while not reached.get("btw") and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                assert reached.get("btw")
                session = h.app._btw_session
                assert session is not None
                main_composer = h.app.query_one("#composer", Composer)
                # Focus is on the drawer input; bring it back for the main command.
                main_composer.focus()
                await pilot.pause()
                main_composer.load_text("/back")
                await pilot.press("enter")
                # Wait until the drawer is hidden (close handler ran), but the
                # blocked ask worker has not been released yet: the session must
                # NOT be closed before that worker finishes.
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    await pilot.pause()
                    if not h.app.query(BtwDrawer):
                        break
                    await asyncio.sleep(0.02)
                assert not h.app.query(BtwDrawer)
                assert not session.is_closed
                btw_release.set()
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    await pilot.pause()
                    if session.is_closed:
                        break
                    await asyncio.sleep(0.02)
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert session.is_closed
                provider: Any = h.runtime._provider
                assert not provider._client.is_closed

    asyncio.run(scenario())


def test_exit_closes_open_btw(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    holder: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        # Block until the app's btw cancel event is set: quit must signal it
        # before the executor shutdown, or this worker would hang the exit.
        # Read it live from the app: the event is created when the ask starts.
        holder["reached"] = True
        app = holder.get("app")
        cancel = getattr(app, "_btw_cancel", None)
        if cancel is not None:
            holder["seen_cancel"] = cancel
            cancel.wait(timeout=30)
        return _ok({"role": "assistant", "content": "btw-answer"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            holder["app"] = h.app
            session = None
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW slow")
                await pilot.press("enter")
                # Wait until the handler is actually reached: busy is set on the
                # UI thread before the worker runs, and quitting too early lets
                # agent.run short-circuit at the pre-request cancel check (the
                # handler would never run — platform-dependent thread timing).
                deadline = time.monotonic() + 10
                while not holder.get("reached") and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                assert holder.get("reached")
                session = h.app._btw_session
                assert session is not None
                await h.app.action_quit()
                # Quit signalled the side worker and waited for it before exiting.
                assert holder["seen_cancel"].is_set()
                assert not h.app._worker_events
            # _shutdown runs as the app task finishes (context exit): the still-open
            # side session is closed there, without touching the shared Provider.
            assert session is not None and session.is_closed

    asyncio.run(scenario())


def test_btw_zero_main_pollution(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("MAIN seed")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                transcript = h.runtime.session_dir / "transcript.json"
                before = transcript.read_bytes()
                history_len = len(h.runtime.agent.store.load())
                usage_before = h.runtime.agent.total_usage
                trace_before = {
                    p: p.read_bytes() for p in h.runtime.trace_dir.rglob("*") if p.is_file()
                }
                h.app.query_one("#composer", Composer).load_text("/btw BTW q")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert transcript.read_bytes() == before
                assert len(h.runtime.agent.store.load()) == history_len
                # Zero pollution extends to token accounting and trace files.
                assert h.runtime.agent.total_usage == usage_before
                trace_after = {
                    p: p.read_bytes() for p in h.runtime.trace_dir.rglob("*") if p.is_file()
                }
                assert trace_after == trace_before

    asyncio.run(scenario())


def test_btw_flush_and_events_survive_drawer_pruning(tmp_path: Path) -> None:
    from lingagent.core.types import AgentEvent
    from lingagent.tui.messages import BtwEventMessage

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                drawer = h.app.query_one(BtwDrawer)
                dview = drawer.query_one(TranscriptView)
                md = dview.new_assistant()
                think = dview.new_thinking(expanded=False)
                await pilot.pause()
                # Simulate mid-removal pruning: the drawer stays in the DOM but
                # its children are gone. Prune detaches asynchronously (no sync
                # flag flips at the await boundary), so wait for the detach
                # FIRST, then arm dirty buffers — interval ticks in between see
                # _btw_turn_md=None and no-op, keeping the test deterministic.
                await drawer.remove_children()
                deadline = time.monotonic() + 5
                while md.parent is not None and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert md.parent is None
                h.app._btw_turn_md = md
                h.app._btw_turn_text = "dirty body"
                h.app._btw_turn_think = think
                h.app._btw_think_text = "dirty think"
                await h.app._flush_buffers(force=True)  # must not raise or update
                assert md.current_text == ""  # detached widget was skipped
                assert think.current_text == ""
                h.app.post_message(
                    BtwEventMessage(AgentEvent(type="run_end", data={}), h.app._btw_generation)
                )
                h.app._refresh_btw_status()
                await pilot.pause()
                assert h.app.return_code is None  # no fatal crash

    asyncio.run(scenario())


def test_btw_busy_rejects_second_question(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    btw_release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler(btw_release=btw_release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW slow")
                await pilot.press("enter")
                deadline = time.monotonic() + 10
                while not h.app._btw_busy and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                drawer = h.app.query_one(BtwDrawer)
                drawer.query_one(BtwComposer).load_text("BTW second")
                await pilot.press("enter")
                await pilot.pause()
                # The second question is rejected while the first is running.
                assert h.app._btw_session is not None
                assert h.app._btw_session.question_count == 0
                user_lines = [
                    c for c in drawer.query_one(TranscriptView).children if "user-line" in c.classes
                ]
                assert len(user_lines) == 1
                btw_release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()

    asyncio.run(scenario())


def _btw_sse(chunks: list[tuple[str, str]], usage: dict[str, Any] | None = None) -> httpx.Response:
    """SSE with text and thinking (reasoning_content) deltas for /btw streaming tests."""
    parts = []
    for kind, text in chunks:
        delta = {"content": text} if kind == "text" else {"reasoning_content": text}
        parts.append(
            f"data: {json.dumps({'model': 'gpt-test', 'choices': [{'delta': delta}]})}\n\n"
        )
    parts.append(
        "data: "
        + json.dumps(
            {
                "model": "gpt-test",
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                **({"usage": usage} if usage else {}),
            }
        )
        + "\n\n"
    )
    parts.append("data: [DONE]\n\n")
    return httpx.Response(200, text="".join(parts), headers={"content-type": "text/event-stream"})


async def _wait_btw_busy(pilot: Any, app: LingAgentTUIApp, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        await pilot.pause()
        if app._btw_session is not None and app._btw_busy:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("btw ask did not start in time")


async def _wait_drawer_gone(pilot: Any, app: LingAgentTUIApp, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        await pilot.pause()
        if not app.query(BtwDrawer):
            return
        await asyncio.sleep(0.02)
    raise AssertionError("drawer was not removed in time")


def test_btw_reopen_while_ask_in_flight_isolates_generations(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    gates = {"A": threading.Event(), "B": threading.Event()}

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        last_user = ""
        for m in reversed(payload.get("messages", [])):
            if m.get("role") == "user":
                last_user = m.get("content") or ""
                break
        if isinstance(last_user, str) and last_user.startswith("BTW"):
            key = last_user.split()[-1]
            gates[key].wait(timeout=30)
            return _ok({"role": "assistant", "content": f"answer-{key}"})
        return _ok({"role": "assistant", "content": "main-answer"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw BTW A")
                await pilot.press("enter")
                await _wait_btw_busy(pilot, h.app)
                session_a = h.app._btw_session
                assert session_a is not None
                gen_a = h.app._btw_generation
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                # Reopen immediately while A's ask worker is still blocked.
                composer.load_text("/btw BTW B")
                await pilot.press("enter")
                await _wait_btw_busy(pilot, h.app)
                session_b = h.app._btw_session
                assert session_b is not None and session_b is not session_a
                # Close invalidates A's generation; reopen bumps it again.
                assert h.app._btw_generation > gen_a
                cancel_b = h.app._btw_cancel
                gates["A"].set()  # release the OLD ask; its messages arrive late
                deadline = time.monotonic() + 10
                while not session_a.is_closed and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                await pilot.pause()
                # B's state must be untouched by A's late outcome/events.
                assert h.app._btw_busy is True
                assert cancel_b is not None and not cancel_b.is_set()
                drawer = h.app.query_one(BtwDrawer)
                texts = [md.current_text for md in drawer.query(AssistantMarkdown)]
                assert "answer-A" not in texts
                # Closing B still cancels and waits for B's own ask worker.
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                assert cancel_b.is_set()
                assert not session_b.is_closed  # B's ask still blocked
                gates["B"].set()
                deadline = time.monotonic() + 10
                while not session_b.is_closed and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                assert session_b.is_closed
                await h.app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_btw_reopen_while_open_in_flight_closes_old_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    open_gate = threading.Event()
    sessions: dict[int, Any] = {}
    calls: list[int] = []

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            orig = h.runtime.open_btw

            def slow_open(**kwargs: Any) -> Any:
                idx = len(calls)
                calls.append(idx)
                if idx == 0:
                    open_gate.wait(timeout=30)
                session = orig(**kwargs)
                sessions[idx] = session
                return session

            monkeypatch.setattr(h.runtime, "open_btw", slow_open)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._btw_session is None  # open still in flight
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                session_b = h.app._btw_session
                assert session_b is not None and len(sessions) == 1
                open_gate.set()  # the OLD open completes after the reopen
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    await pilot.pause()
                    if 0 in sessions and sessions[0].is_closed:
                        break
                    await asyncio.sleep(0.02)
                assert len(sessions) == 2
                assert sessions[0].is_closed  # stale session released, no temp leak
                assert h.app._btw_session is session_b is sessions[1]
                assert h.app.query_one(BtwDrawer) is not None
                await h.app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_btw_drawer_input_back_closes_without_request(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    requests: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        requests.append(req.url.path)
        return _ok({"role": "assistant", "content": "ok"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                n_before = len(requests)
                bc = h.app.query_one(BtwDrawer).query_one(BtwComposer)
                assert h.app.focused is bc
                bc.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                assert len(requests) == n_before  # /back never reaches the model
                # /exit typed in the drawer closes the drawer, NOT the app.
                h.app.query_one("#composer", Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                h.app.query_one(BtwDrawer).query_one(BtwComposer).load_text("/exit")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                assert h.app.return_code is None
                assert len(requests) == n_before

    asyncio.run(scenario())


def test_btw_drawer_help_status_unknown_commands(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    requests: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        requests.append(req.url.path)
        return _ok({"role": "assistant", "content": "ok"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                drawer = h.app.query_one(BtwDrawer)
                bc = drawer.query_one(BtwComposer)
                view = drawer.query_one(TranscriptView)
                bc.load_text("/help")
                await pilot.press("enter")
                await pilot.pause()
                assert any("Btw commands:" in t for t in _system_texts(view))
                bc.load_text("/status")
                await pilot.press("enter")
                await pilot.pause()
                assert any(
                    "btw questions=0 | snapshot_messages=0 |" in t for t in _system_texts(view)
                )
                bc.load_text("/nope")
                await pilot.press("enter")
                await pilot.pause()
                assert any(
                    "Unknown btw command: /nope. Type /help or /back." in t
                    for t in _system_texts(view)
                )
                assert h.app.query(BtwDrawer)  # still open
                assert not requests  # none of these reached the model

    asyncio.run(scenario())


def test_btw_streaming_text_and_thinking(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path, stream=True)

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        last_user = ""
        for m in reversed(payload.get("messages", [])):
            if m.get("role") == "user":
                last_user = m.get("content") or ""
                break
        if isinstance(last_user, str) and last_user.startswith("BTW"):
            return _btw_sse(
                [("thinking", "pon"), ("thinking", "der"), ("text", "Hel"), ("text", "lo")],
                {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
            )
        return _ok({"role": "assistant", "content": "ok"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW q")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                mds = list(drawer.query(AssistantMarkdown))
                assert mds and mds[-1].current_text == "Hello"
                blocks = list(drawer.query(ThinkingBlock))
                assert blocks and blocks[-1].current_text == "ponder"
                # Streaming landed in the drawer only; the main transcript is empty.
                assert not list(h.app.query_one(TranscriptView).children)
                status = str(drawer.query_one("#btw-status", Static).content)
                assert "in 9 / out 4" in status

    asyncio.run(scenario())


def test_btw_concurrent_streams_do_not_cross(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path, stream=True)
    main_release = threading.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        last_user = ""
        for m in reversed(payload.get("messages", [])):
            if m.get("role") == "user":
                last_user = m.get("content") or ""
                break
        if isinstance(last_user, str) and last_user.startswith("BTW"):
            return _btw_sse([("text", "side-1"), ("text", "side-2")])
        main_release.wait(timeout=30)
        return _sse(["main-1", "main-2"])

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("MAIN go")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._main_busy is True
                h.app.query_one("#composer", Composer).load_text("/btw BTW q")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                drawer = h.app.query_one(BtwDrawer)
                mds = list(drawer.query(AssistantMarkdown))
                assert mds and mds[-1].current_text == "side-1side-2"
                # Main is still blocked: nothing of it has rendered anywhere yet.
                assert not list(h.app.query_one(TranscriptView).query(AssistantMarkdown))
                main_release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                main_mds = list(h.app.query_one(TranscriptView).query(AssistantMarkdown))
                assert main_mds and main_mds[-1].current_text == "main-1main-2"
                assert mds[-1].current_text == "side-1side-2"  # unchanged

    asyncio.run(scenario())


def test_btw_toolcard_read_file_renders(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")
    btw_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal btw_calls
        payload = json.loads(req.content)
        last_user = ""
        for m in reversed(payload.get("messages", [])):
            if m.get("role") == "user":
                last_user = m.get("content") or ""
                break
        if isinstance(last_user, str) and last_user.startswith("BTW"):
            btw_calls += 1
            if btw_calls == 1:
                return _ok(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": "note.txt"}),
                                },
                            }
                        ],
                    }
                )
            return _ok({"role": "assistant", "content": "file read"})
        return _ok({"role": "assistant", "content": "ok"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW q")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                cards = list(drawer.query(ToolCard))
                assert len(cards) == 1
                assert "read_file" in str(cards[0].content)
                assert "ok" in str(cards[0].content)
                mds = list(drawer.query(AssistantMarkdown))
                assert mds and mds[-1].current_text == "file read"
                assert not list(h.app.query_one(TranscriptView).children)

    asyncio.run(scenario())


def test_btw_exit_while_open_in_flight_closes_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    open_gate = threading.Event()
    sessions: list[Any] = []

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            orig = h.runtime.open_btw

            def slow_open(**kwargs: Any) -> Any:
                open_gate.wait(timeout=30)
                session = orig(**kwargs)
                sessions.append(session)
                return session

            monkeypatch.setattr(h.runtime, "open_btw", slow_open)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._btw_session is None
                # Drive quit as a task: the in-flight open worker holds the exit.
                quit_task = asyncio.create_task(h.app.action_quit())
                await asyncio.sleep(0.2)
                assert not quit_task.done()
                open_gate.set()
                await quit_task
            assert len(sessions) == 1
            assert sessions[0].is_closed  # adopted-then-shutdown or stale path closed it

    asyncio.run(scenario())


def test_btw_ask_error_renders_and_resets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.runtime import BtwSession

    cfg, home, _work = _make_config(tmp_path)

    def boom(self: BtwSession, question: str, *, cancel: threading.Event | None = None) -> Any:
        raise RuntimeError("boom")

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            monkeypatch.setattr(BtwSession, "ask", boom)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW q")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                assert any(
                    "[btw error] RuntimeError: boom" in t
                    for t in _system_texts(drawer.query_one(TranscriptView))
                )
                assert h.app._btw_busy is False
                assert h.app._btw_cancel is None
                assert "idle" in str(drawer.query_one("#btw-status", Static).content)

    asyncio.run(scenario())


def test_btw_max_turns_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.core.types import AgentRunResult
    from lingagent.runtime import BtwSession

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            monkeypatch.setattr(
                BtwSession,
                "ask",
                lambda self, q, **k: AgentRunResult(status="max_turns", turns=3),
            )
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW q")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                assert any(
                    "[stopped: reached max_turns (3)]" in t
                    for t in _system_texts(drawer.query_one(TranscriptView))
                )

    asyncio.run(scenario())


def test_btw_close_timeout_warns_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    cfg, home, _work = _make_config(tmp_path, timeout_s=1)
    monkeypatch.setattr("lingagent.tui.app._BTW_CLOSE_TIMEOUT_PAD_S", 0.05)
    release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler(btw_release=release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW slow")
                await pilot.press("enter")
                await _wait_btw_busy(pilot, h.app)
                session = h.app._btw_session
                assert session is not None
                composer = h.app.query_one("#composer", Composer)
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                # The ask worker ignores cancel inside the blocked provider call;
                # the bounded wait must warn and close anyway (~1.05s here).
                deadline = time.monotonic() + 10
                while not session.is_closed and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                assert session.is_closed
                assert "did not finish before close" in capfd.readouterr().err
                release.set()
                await h.app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_btw_question_queued_while_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, home, _work = _make_config(tmp_path)
    open_gate = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            orig = h.runtime.open_btw

            def slow_open(**kwargs: Any) -> Any:
                open_gate.wait(timeout=30)
                return orig(**kwargs)

            monkeypatch.setattr(h.runtime, "open_btw", slow_open)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._btw_session is None
                # Question typed before the session exists is queued, not dropped.
                h.app.query_one(BtwDrawer).query_one(BtwComposer).load_text("BTW q")
                await pilot.press("enter")
                await pilot.pause()
                open_gate.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                mds = list(drawer.query(AssistantMarkdown))
                assert mds and mds[-1].current_text == "btw-answer"
                assert h.app._btw_session is not None
                assert h.app._btw_session.question_count == 1

    asyncio.run(scenario())


def test_btw_ctrl_c_cancels_side_answer(tmp_path: Path) -> None:
    cfg, home, work = _make_config(tmp_path)
    (work / "note.txt").write_text("body", encoding="utf-8")
    btw_release = threading.Event()

    async def scenario() -> None:
        with _Harness(
            cfg, home, _btw_routing_handler(btw_release=btw_release, btw_tool_call=True)
        ) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw BTW slow")
                await pilot.press("enter")
                await _wait_btw_busy(pilot, h.app)
                # Capture the event object: if the worker short-circuits and
                # finishes during the pause, the app field is reset to None,
                # but the captured event still proves Ctrl+C signalled it.
                cancel = h.app._btw_cancel
                assert cancel is not None
                # Focus is the drawer input with no selection: Ctrl+C mirrors the
                # tri-state and cancels the side answer (not quit, not main).
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert cancel.is_set()
                assert h.app.return_code is None
                btw_release.set()
                deadline = time.monotonic() + 10
                drawer = h.app.query_one(BtwDrawer)
                while time.monotonic() < deadline:
                    await pilot.pause()
                    if any(
                        "[cancelled]" in t for t in _system_texts(drawer.query_one(TranscriptView))
                    ):
                        break
                    await asyncio.sleep(0.02)
                assert any(
                    "[cancelled]" in t for t in _system_texts(drawer.query_one(TranscriptView))
                )
                await h.app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_btw_esc_idle_closes_drawer_even_when_main_busy(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    main_release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler(main_release=main_release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("MAIN go")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._main_busy is True
                h.app.query_one("#composer", Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # Ruling: drawer owns Esc while open; idle drawer closes even if
                # main is busy (main interrupt then needs a second Esc).
                await pilot.press("escape")
                await _wait_drawer_gone(pilot, h.app)
                assert h.app._main_cancel is not None and not h.app._main_cancel.is_set()
                assert h.app._main_busy is True
                main_release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()

    asyncio.run(scenario())


def test_btw_reopen_focus_and_question_via_command(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # Ctrl+B with the drawer already open focuses its input.
                h.app.query_one("#composer", Composer).focus()
                await pilot.pause()
                await pilot.press("ctrl+b")
                await pilot.pause()
                assert isinstance(h.app.focused, BtwComposer)
                # /btw with a question while open submits it to the same session.
                composer = h.app.query_one("#composer", Composer)
                composer.focus()
                await pilot.pause()
                composer.load_text("/btw BTW q")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                mds = list(drawer.query(AssistantMarkdown))
                assert mds and mds[-1].current_text == "btw-answer"
                assert h.app._btw_session is not None
                assert h.app._btw_session.question_count == 1

    asyncio.run(scenario())


def test_btw_event_system_lines(tmp_path: Path) -> None:
    from lingagent.core.types import AgentEvent
    from lingagent.tui.messages import BtwEventMessage

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                gen = h.app._btw_generation
                for event in (
                    AgentEvent(
                        type="retry",
                        data={"attempt": 1, "max_retries": 3, "error": "boom", "delay_s": 0.5},
                    ),
                    AgentEvent(
                        type="context_compacted",
                        data={"kind": "micro", "before_tokens": 900, "after_tokens": 400},
                    ),
                    AgentEvent(type="compaction_superseded", data={"kind": "micro"}),
                    AgentEvent(type="error", data={"error": "provider said no"}),
                ):
                    h.app.post_message(BtwEventMessage(event, gen))
                await pilot.pause()
                texts = _system_texts(h.app.query_one(BtwDrawer).query_one(TranscriptView))
                assert any("[retry 1/3] boom (backoff 0.5s)" in t for t in texts)
                assert any("[compacted micro] 900 -> 400 tokens" in t for t in texts)
                assert any("[compaction superseded" in t for t in texts)
                assert any("[error] provider said no" in t for t in texts)

    asyncio.run(scenario())


def test_btw_status_exact_values(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        last_user = ""
        for m in reversed(payload.get("messages", [])):
            if m.get("role") == "user":
                last_user = m.get("content") or ""
                break
        if isinstance(last_user, str) and last_user.startswith("BTW"):
            return _ok(
                {"role": "assistant", "content": "btw-answer"},
                {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 2},
                },
            )
        return _ok(
            {"role": "assistant", "content": "main-answer"},
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        )

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("MAIN seed")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                h.app.query_one("#composer", Composer).load_text("/btw BTW q")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                drawer = h.app.query_one(BtwDrawer)
                status = str(drawer.query_one("#btw-status", Static).content)
                # Exact values: snapshot seeded from the main turn (user+assistant),
                # questions counted, usage read from the side session snapshot.
                assert "questions 1" in status
                assert "snapshot 2 msgs" in status
                assert "in 7 / out 3 / cached 2" in status

    asyncio.run(scenario())


def test_btw_close_while_open_in_flight_releases_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    open_gate = threading.Event()
    sessions: list[Any] = []

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            orig = h.runtime.open_btw

            def slow_open(**kwargs: Any) -> Any:
                open_gate.wait(timeout=30)
                session = orig(**kwargs)
                sessions.append(session)
                return session

            monkeypatch.setattr(h.runtime, "open_btw", slow_open)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._btw_session is None
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                # No reopen: the late same-generation BtwOpened must still release
                # the session (drawer-gone branch), not leak its temp dir.
                open_gate.set()
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    await pilot.pause()
                    if sessions and sessions[0].is_closed:
                        break
                    await asyncio.sleep(0.02)
                assert sessions and sessions[0].is_closed
                assert h.app._btw_session is None
                assert not h.app.query(BtwDrawer)
                await h.app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_btw_stale_open_failed_does_not_touch_new_drawer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    open_gate = threading.Event()
    calls: list[int] = []

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            orig = h.runtime.open_btw

            def flaky_open(**kwargs: Any) -> Any:
                idx = len(calls)
                calls.append(idx)
                if idx == 0:
                    open_gate.wait(timeout=30)
                    raise ValueError("corrupt snapshot")
                return orig(**kwargs)

            monkeypatch.setattr(h.runtime, "open_btw", flaky_open)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await pilot.pause()
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                session_b = h.app._btw_session
                assert session_b is not None
                open_gate.set()  # the OLD open now fails; its message is stale
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                # The stale failure must not remove the new drawer or log an error.
                assert h.app.query_one(BtwDrawer) is not None
                assert h.app._btw_session is session_b
                assert not any(
                    "[btw error]" in t for t in _system_texts(h.app.query_one(TranscriptView))
                )

    asyncio.run(scenario())


def test_btw_ctrl_c_idle_double_press_quits(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # Drawer idle: Ctrl+C falls through to the double-press quit.
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.return_code is None
                await pilot.press("ctrl+c")
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    await pilot.pause()
                    if h.app.return_code is not None:
                        break
                    await asyncio.sleep(0.02)
                assert h.app.return_code == 0

    asyncio.run(scenario())


def test_btw_ctrl_c_copies_drawer_selection(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                bc = h.app.query_one(BtwDrawer).query_one(BtwComposer)
                bc.load_text("side text")
                bc.select_all()
                await pilot.pause()
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert h.app.clipboard == "side text"
                assert h.app.query(BtwDrawer)  # copy does not close or cancel

    asyncio.run(scenario())


def test_btw_command_variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, home, _work = _make_config(tmp_path)
    requests: list[str] = []
    open_gate = threading.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        requests.append(req.url.path)
        return _ok({"role": "assistant", "content": "ok"})

    async def scenario() -> None:
        with _Harness(cfg, home, handler) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                # /done, /quit and case-insensitive /BACK all close the drawer.
                for cmd in ("/done", "/quit", "/BACK"):
                    composer.focus()
                    await pilot.pause()
                    composer.load_text("/btw")
                    await pilot.press("enter")
                    await _wait_btw_idle(pilot, h.app)
                    h.app.query_one(BtwDrawer).query_one(BtwComposer).load_text(cmd)
                    await pilot.press("enter")
                    await _wait_drawer_gone(pilot, h.app)
                assert not requests
                # /btw with no argument while open just focuses the drawer input.
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                session = h.app._btw_session
                composer.focus()
                await pilot.pause()
                composer.load_text("/btw")
                await pilot.press("enter")
                await pilot.pause()
                assert isinstance(h.app.focused, BtwComposer)
                assert h.app._btw_session is session
                assert not requests
                # /status while the session is still opening gives a hint.
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                orig = h.runtime.open_btw

                def slow_open(**kwargs: Any) -> Any:
                    open_gate.wait(timeout=30)
                    return orig(**kwargs)

                monkeypatch.setattr(h.runtime, "open_btw", slow_open)
                composer.load_text("/btw")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._btw_session is None
                h.app.query_one(BtwDrawer).query_one(BtwComposer).load_text("/status")
                await pilot.press("enter")
                await pilot.pause()
                view = h.app.query_one(BtwDrawer).query_one(TranscriptView)
                assert any("btw session is still opening…" in t for t in _system_texts(view))
                open_gate.set()
                await h.app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_btw_stale_submit_does_not_act_on_new_drawer(tmp_path: Path) -> None:
    from lingagent.tui.messages import BtwSubmitted

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                old_drawer = h.app.query_one(BtwDrawer)
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                await pilot.press("enter")
                await _wait_drawer_gone(pilot, h.app)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                new_drawer = h.app.query_one(BtwDrawer)
                assert new_drawer is not old_drawer
                session = h.app._btw_session
                # A submit queued by the OLD drawer arrives after the rebuild:
                # neither a question nor a /back may act on the new cycle.
                h.app.post_message(BtwSubmitted("BTW stale question", old_drawer))
                h.app.post_message(BtwSubmitted("/back", old_drawer))
                await pilot.pause()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert h.app.query_one(BtwDrawer) is new_drawer  # /back discarded
                assert h.app._btw_session is session
                assert session is not None and session.question_count == 0
                assert h.app._btw_pending_question is None
                assert not list(new_drawer.query(AssistantMarkdown))

    asyncio.run(scenario())


def test_run_tui_app_fatal_path_closes_btw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.tui import run_tui

    cfg, home, _work = _make_config(tmp_path)
    captured: dict[str, Any] = {}
    holder: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        cancel = holder.get("cancel")
        if cancel is not None:
            cancel.wait(timeout=30)
        return _ok({"role": "assistant", "content": "ok"})

    def fake_run(self: LingAgentTUIApp) -> None:
        # Mimic a fatal exit with a blocked side ask. A plain thread registers the
        # same completion-event contract as _btw_ask_worker, so run_tui_app's
        # finally (_shutdown_workers_sync) is the only cancel/wait/close point.
        captured["provider"] = self.runtime._provider
        captured["app"] = self
        session = self.runtime.open_btw()
        captured["session"] = session
        self._btw_session = session
        self._btw_cancel = threading.Event()
        holder["cancel"] = self._btw_cancel
        done = threading.Event()
        captured["done"] = done
        with self._worker_lock:
            self._worker_events.add(done)

        def work() -> None:
            try:
                session.ask("BTW slow", cancel=self._btw_cancel)
            finally:
                done.set()
                with self._worker_lock:
                    self._worker_events.discard(done)

        threading.Thread(target=work, daemon=True).start()
        time.sleep(0.1)

    monkeypatch.setattr(LingAgentTUIApp, "run", fake_run)
    run_tui(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_registry(handler),
        shell_backend_factory=_StubBackend,
    )
    assert captured["done"].is_set()
    assert captured["session"].is_closed
    assert captured["provider"]._client.is_closed
    assert not captured["app"]._worker_events


def test_btw_close_await_window_rejects_ghost_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.tui.messages import BtwSubmitted

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                drawer = h.app.query_one(BtwDrawer)
                session = h.app._btw_session
                assert session is not None
                gate = asyncio.Event()
                entered = asyncio.Event()
                orig_remove = BtwDrawer.remove

                async def gated_remove(self: BtwDrawer) -> Any:
                    entered.set()
                    await gate.wait()  # hold _close_btw suspended at the await
                    return await orig_remove(self)

                monkeypatch.setattr(BtwDrawer, "remove", gated_remove)
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                # press() waits for the whole event cascade (_wait_for_screen),
                # which would block on the gated handler: drive it as a task.
                press_task = asyncio.create_task(pilot.press("enter"))
                try:
                    # While the pump is suspended inside the close handler, only
                    # asyncio.sleep polling is safe: pilot.pause/mount would wait
                    # for the very pump that is blocked (PR1 hold-lock lesson).
                    deadline = time.monotonic() + 10
                    while not entered.is_set() and time.monotonic() < deadline:
                        await asyncio.sleep(0.02)
                    assert entered.is_set()
                    # State was invalidated synchronously BEFORE the await.
                    assert h.app._btw_session is None
                    assert h.app._btw_closing is True
                    # A submit queued behind the suspended close must not start a
                    # ghost ask on the dying session once the pump drains.
                    h.app.post_message(BtwSubmitted("BTW ghost", drawer))
                finally:
                    gate.set()  # never leave the pump blocked on a failed assert
                await press_task
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert session.is_closed
                assert session.question_count == 0
                assert h.app._btw_pending_question is None
                assert not h.app.query(BtwDrawer)

    asyncio.run(scenario())


def test_btw_stale_submit_not_consumed_by_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.tui.messages import BtwSubmitted

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                drawer = h.app.query_one(BtwDrawer)
                gate = asyncio.Event()
                entered = asyncio.Event()
                orig_remove = BtwDrawer.remove

                async def gated_remove(self: BtwDrawer) -> Any:
                    entered.set()
                    await gate.wait()
                    return await orig_remove(self)

                monkeypatch.setattr(BtwDrawer, "remove", gated_remove)
                composer.focus()
                await pilot.pause()
                composer.load_text("/back")
                press_task = asyncio.create_task(pilot.press("enter"))
                try:
                    deadline = time.monotonic() + 10
                    while not entered.is_set() and time.monotonic() < deadline:
                        await asyncio.sleep(0.02)
                    assert entered.is_set()
                    # Queue a submit behind the suspended close; it drains after
                    # the drawer is gone and must not poison the next open cycle.
                    h.app.post_message(BtwSubmitted("BTW stale", drawer))
                finally:
                    gate.set()  # never leave the pump blocked on a failed assert
                await press_task
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert h.app._btw_pending_question is None
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                session = h.app._btw_session
                assert session is not None
                assert session.question_count == 0  # stale question not consumed
                assert not list(h.app.query_one(BtwDrawer).query(AssistantMarkdown))

    asyncio.run(scenario())


def test_btw_submit_refused_while_closing(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    btw_release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler(btw_release=btw_release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # White-box: the closing flag must refuse new asks even when a
                # session still exists (defense for direct-call paths). The
                # handler blocks so a leaked ask would stay observably busy.
                h.app._btw_closing = True
                h.app._submit_btw_question("BTW late")
                await pilot.pause()
                assert h.app._btw_busy is False
                assert h.app._btw_pending_question is None
                view = h.app.query_one(BtwDrawer).query_one(TranscriptView)
                assert not [c for c in view.children if "user-line" in c.classes]
                h.app._btw_closing = False
                btw_release.set()
                await h.app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_btw_event_rechecks_generation_after_await(tmp_path: Path) -> None:
    from lingagent.core.types import AgentEvent
    from lingagent.tui.messages import BtwEventMessage

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                gen = h.app._btw_generation
                # Hold the flush lock so the forced flush inside turn_start
                # suspends; bump the generation mid-suspension (close/reopen).
                await h.app._flush_lock.acquire()
                task = asyncio.create_task(
                    h.app.on_btw_event_message(
                        BtwEventMessage(AgentEvent(type="turn_start", data={}, turn=7), gen)
                    )
                )
                await asyncio.sleep(0.05)
                assert not task.done()
                h.app._btw_generation += 1
                h.app._flush_lock.release()
                await task
                assert h.app._btw_turn != 7  # stale event dropped after the await

    asyncio.run(scenario())


def test_btw_open_post_failure_closes_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.tui.messages import BtwOpened

    cfg, home, _work = _make_config(tmp_path)
    sessions: list[Any] = []

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            orig_open = h.runtime.open_btw

            def spy(**kwargs: Any) -> Any:
                session = orig_open(**kwargs)
                sessions.append(session)
                return session

            monkeypatch.setattr(h.runtime, "open_btw", spy)
            orig_post = h.app.post_message

            def fake_post(message: Any) -> bool:
                if isinstance(message, BtwOpened):
                    return False  # pump gone: nobody will adopt the session
                return orig_post(message)

            monkeypatch.setattr(h.app, "post_message", fake_post)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert len(sessions) == 1
                assert sessions[0].is_closed  # released instead of leaked
                assert h.app._btw_session is None

    asyncio.run(scenario())


def test_btw_double_ctrl_b_single_drawer(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                # Two rapid presses: the second open must not mount a duplicate.
                await pilot.press("ctrl+b")
                await pilot.press("ctrl+b")
                await pilot.pause()
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                assert len(h.app.query(BtwDrawer)) == 1
                assert h.app.return_code is None  # no DuplicateIds crash

    asyncio.run(scenario())


def _fake_checkpoint_records() -> list[Any]:
    from lingagent.context.checkpoint import CheckpointRecord

    return [
        CheckpointRecord(
            id="cp-0001",
            created_at="2026-12-17T10:00:00",
            label="with code",
            message_count=4,
            workspace_tree="abc123",
        ),
        CheckpointRecord(
            id="cp-0002",
            created_at="2026-12-17T11:00:00",
            label="chat only",
            message_count=2,
            is_pre_rewind=True,
        ),
    ]


def test_ctrl_r_opens_rewind_modal_and_esc_dismisses(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                options = list(modal.query_one(OptionList).options)
                assert options  # the auto checkpoint from the seeded run is listed
                # Esc is handled by the modal's own escape binding (App escape is
                # non-priority): dismiss, not interrupt.
                await pilot.press("escape")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                assert h.app._main_cancel is None
                assert "[IDLE]" in str(h.app.query_one(HeaderBar).content)

    asyncio.run(scenario())


def test_rewind_modal_list_fields_and_code_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import RadioButton

    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                prompts = [str(o.prompt) for o in modal.query_one(OptionList).options]
                assert "cp-0001" in prompts[0] and "code+chat" in prompts[0]
                assert "4 msgs" in prompts[0] and "with code" in prompts[0]
                assert "2026-12-17T10:00:00" in prompts[0]
                assert "cp-0002" in prompts[1] and "chat-only" in prompts[1]
                assert "2 msgs" in prompts[1]
                # One-shot (#55): the legacy pre-rewind marker is not surfaced.
                assert "[pre-rewind]" not in prompts[1]
                code = modal.query_one("#rewind-code", RadioButton)
                both = modal.query_one("#rewind-both", RadioButton)
                # First record has a code snapshot: Code only is enabled.
                assert code.disabled is False
                # Select Code only, then move to the chat-only record: it must
                # disable and fall back to Both, never stay selected.
                await pilot.click("#rewind-code")
                await pilot.pause()
                assert code.value is True
                # Clicking the radio moved focus to the RadioSet; bring it back
                # to the list so "down" changes the highlighted checkpoint.
                modal.query_one(OptionList).focus()
                await pilot.pause()
                await pilot.press("down")
                await pilot.pause()
                assert code.disabled is True
                assert code.value is False
                assert both.value is True

    asyncio.run(scenario())


def test_rewind_modal_confirm_modes_and_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.context.checkpoint import CheckpointRecord
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()
    calls: list[tuple[str, str]] = []

    def fake_rewind(cp_id: str, *, mode: Literal["both", "chat", "code"] = "both") -> RewindResult:
        calls.append((cp_id, mode))
        rec = next(r for r in records if r.id == cp_id)
        return RewindResult(
            checkpoint=rec,
            mode=mode,
            chat_reverted=mode in ("both", "chat"),
            code_reverted=mode in ("both", "code"),
            pre_rewind_checkpoint=CheckpointRecord(
                id="cp-0000", created_at="2026-12-17T09:00:00", label="undo", message_count=6
            ),
            restored_paths=(),
            deleted_paths=(),
            skipped_gitlinks=(),
            note=None,
        )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", fake_rewind)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed turn")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                # Default mode Both on the first (with-code) record.
                await pilot.press("ctrl+r")
                await pilot.pause()
                await pilot.press("enter")  # native OptionSelected confirms the highlighted record
                await pilot.pause()
                assert calls == [("cp-0001", "both")]
                assert not isinstance(h.app.screen, RewindModal)
                view = h.app.query_one("#transcript", TranscriptView)
                texts = _system_texts(view)
                assert any("Rewound to cp-0001 (chat=yes, code=yes" in t for t in texts)
                # One-shot (#55): no undo line even though fake_rewind sets the
                # deprecated pre_rewind_checkpoint field.
                assert not any("Undo with" in t for t in texts)
                # Chat-only mode via radio click on the second record; confirm
                # via the button (enter on a focused RadioSet toggles natively).
                await pilot.press("ctrl+r")
                await pilot.pause()
                await pilot.press("down")
                await pilot.click("#rewind-chat")
                await pilot.pause()
                await pilot.click("#rewind-confirm")
                await pilot.pause()
                assert calls[-1] == ("cp-0002", "chat")
                texts = _system_texts(h.app.query_one("#transcript", TranscriptView))
                assert any("Rewound to cp-0002 (chat=yes, code=no" in t for t in texts)
                assert not any("Undo with" in t for t in texts)
                # Code-only mode on the with-code record.
                await pilot.press("ctrl+r")
                await pilot.pause()
                await pilot.click("#rewind-code")
                await pilot.pause()
                await pilot.click("#rewind-confirm")
                await pilot.pause()
                assert calls[-1] == ("cp-0001", "code")

    asyncio.run(scenario())


def test_rewind_modal_cancel_button_and_ctrl_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()
    calls: list[str] = []

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", lambda *a, **k: calls.append("x"))
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                assert isinstance(h.app.screen, RewindModal)
                await pilot.click("#rewind-cancel")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                assert not calls
                # Ctrl+C over a modal dismisses it (tri-state delegation).
                await pilot.press("ctrl+r")
                await pilot.pause()
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                assert not calls
                assert h.app.return_code is None

    asyncio.run(scenario())


def test_rewind_blocked_while_main_busy(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()

    async def scenario() -> None:
        with _Harness(cfg, home, _blocking_handler(release)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("slow")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app._main_busy is True
                await pilot.press("ctrl+r")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                h.app.query_one("#composer", Composer).load_text("/rewind")
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()

    asyncio.run(scenario())


def test_fork_modal_lists_boundaries_and_confirms(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed turn")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                h.app.query_one("#composer", Composer).load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, ForkModal)
                prompts = [str(o.prompt) for o in modal.query_one(OptionList).options]
                assert prompts and prompts[0].startswith("0:")
                # Target dir with consecutive spaces must survive the Input.
                target = tmp_path / "fork  target"
                modal.query_one("#fork-target", Input).value = target.as_posix()
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(h.app.screen, ForkModal)
                assert (target / "transcript.json").exists()
                texts = _system_texts(h.app.query_one("#transcript", TranscriptView))
                assert any("Forked session at #0" in t for t in texts)
                assert any("Resume with: lingagent --resume" in t for t in texts)

    asyncio.run(scenario())


def test_fork_modal_cancel_and_esc(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed turn")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                h.app.query_one("#composer", Composer).load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                assert isinstance(h.app.screen, ForkModal)
                await pilot.click("#fork-cancel")
                await pilot.pause()
                assert not isinstance(h.app.screen, ForkModal)
                h.app.query_one("#composer", Composer).load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()
                assert not isinstance(h.app.screen, ForkModal)
                assert not any(
                    "Forked session" in t
                    for t in _system_texts(h.app.query_one("#transcript", TranscriptView))
                )

    asyncio.run(scenario())


def test_rewind_modal_markup_labels_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.context.checkpoint import CheckpointRecord

    cfg, home, _work = _make_config(tmp_path)
    records = [
        CheckpointRecord(id="cp-0001", created_at="t", label="fix a[/]b", message_count=1),
        CheckpointRecord(id="cp-0002", created_at="t", label="[red]raw[/]", message_count=2),
    ]

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                # Rendering must not raise MarkupError on the stray close tag,
                # nor swallow the [red] tag: prompts stay literal.
                assert h.app.return_code is None
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                prompts = [str(o.prompt) for o in modal.query_one(OptionList).options]
                assert "fix a[/]b" in prompts[0]
                assert "[red]raw[/]" in prompts[1]

    asyncio.run(scenario())


def test_fork_modal_markup_summary_renders(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("look [/] here [red]x[/]")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                h.app.query_one("#composer", Composer).load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                assert h.app.return_code is None
                modal = h.app.screen
                assert isinstance(modal, ForkModal)
                prompts = [str(o.prompt) for o in modal.query_one(OptionList).options]
                assert any("[/]" in p for p in prompts)

    asyncio.run(scenario())


def test_rewind_modal_enter_on_cancel_cancels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()
    calls: list[str] = []

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", lambda *a, **k: calls.append("x"))
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                # Focus the Cancel button and press Enter: native Button.Pressed
                # must cancel, not confirm (the old priority enter confirmed).
                modal.query_one("#rewind-cancel", Button).focus()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                assert not calls

    asyncio.run(scenario())


def test_rewind_modal_radio_keyboard_then_confirm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()
    calls: list[tuple[str, str]] = []

    def fake_rewind(cp_id: str, *, mode: Literal["both", "chat", "code"] = "both") -> RewindResult:
        calls.append((cp_id, mode))
        rec = next(r for r in records if r.id == cp_id)
        return RewindResult(
            checkpoint=rec,
            mode=mode,
            chat_reverted=True,
            code_reverted=False,
            pre_rewind_checkpoint=None,
            restored_paths=(),
            deleted_paths=(),
            skipped_gitlinks=(),
            note=None,
        )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", fake_rewind)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                # Keyboard: focus the RadioSet, arrow down to Chat only (native
                # radio semantics press it), then confirm via the button.
                modal.query_one(RadioSet).focus()
                await pilot.pause()
                await pilot.press("down")
                await pilot.pause()
                # down only moves the highlight; enter/space presses the radio
                # natively (the removed priority enter used to intercept this).
                await pilot.press("enter")
                await pilot.pause()
                assert modal.query_one("#rewind-chat", RadioButton).value is True
                await pilot.click("#rewind-confirm")
                await pilot.pause()
                assert calls == [("cp-0001", "chat")]

    asyncio.run(scenario())


def test_rewind_modal_fast_down_enter_selects_correct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()
    calls: list[tuple[str, str]] = []

    def fake_rewind(cp_id: str, *, mode: Literal["both", "chat", "code"] = "both") -> RewindResult:
        calls.append((cp_id, mode))
        rec = next(r for r in records if r.id == cp_id)
        return RewindResult(
            checkpoint=rec,
            mode=mode,
            chat_reverted=True,
            code_reverted=False,
            pre_rewind_checkpoint=None,
            restored_paths=(),
            deleted_paths=(),
            skipped_gitlinks=(),
            note=None,
        )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", fake_rewind)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                # Same-batch down+enter: both keys go to the OptionList pump in
                # order, so enter selects the SECOND record (no cross-pump race).
                await pilot.press("down", "enter")
                await pilot.pause()
                assert calls == [("cp-0002", "both")]

    asyncio.run(scenario())


def test_fork_modal_fast_input_enter_keeps_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    captured: dict[str, Any] = {}

    def fake_fork(session_dir: Path, target: Path, *, cut_index: int) -> Path:
        captured["target"] = target
        captured["cut"] = cut_index
        return target

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr("lingagent.tui.app.fork_session", fake_fork)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed turn")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                h.app.query_one("#composer", Composer).load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, ForkModal)
                modal.query_one("#fork-target", Input).focus()
                await pilot.pause()
                # Fast chars + enter in one batch: the Input pump processes them
                # in order, so Submitted carries the full typed value.
                await pilot.press("a", "b", "c", "enter")
                await pilot.pause()
                assert captured["target"].name == "abc"
                assert captured["cut"] == 0

    asyncio.run(scenario())


def test_rewind_modal_code_clamp_same_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()
    calls: list[tuple[str, str]] = []

    def fake_rewind(cp_id: str, *, mode: Literal["both", "chat", "code"] = "both") -> RewindResult:
        calls.append((cp_id, mode))
        rec = next(r for r in records if r.id == cp_id)
        return RewindResult(
            checkpoint=rec,
            mode=mode,
            chat_reverted=True,
            code_reverted=False,
            pre_rewind_checkpoint=None,
            restored_paths=(),
            deleted_paths=(),
            skipped_gitlinks=(),
            note=None,
        )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", fake_rewind)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                await pilot.click("#rewind-code")
                await pilot.pause()
                # Move the highlight WITHOUT draining the message queue: the
                # OptionHighlighted handler (radio fallback) has not run yet, so
                # code.value is still True. Confirm in the same tick — the clamp
                # must force Both for a record without a snapshot.
                modal.query_one(OptionList).highlighted = 1
                modal.action_confirm()
                await pilot.pause()
                assert calls == [("cp-0002", "both")]

    asyncio.run(scenario())


def test_fork_target_whitespace_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, home, _work = _make_config(tmp_path)
    captured: list[Path] = []

    def fake_fork(session_dir: Path, target: Path, *, cut_index: int) -> Path:
        captured.append(target)
        return target

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr("lingagent.tui.app.fork_session", fake_fork)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed turn")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                for raw, expect_name in (("   ", None), ("  spaced  ", "spaced")):
                    h.app.query_one("#composer", Composer).load_text("/fork")
                    await pilot.press("enter")
                    await pilot.pause()
                    modal = h.app.screen
                    assert isinstance(modal, ForkModal)
                    modal.query_one("#fork-target", Input).value = raw
                    await pilot.click("#fork-confirm")
                    await pilot.pause()
                    if expect_name is None:
                        # Pure whitespace == empty target: a fresh timestamped
                        # session dir, never a directory named "   ".
                        assert captured[-1].name.strip() != ""
                        assert captured[-1].name != "   "
                    else:
                        assert captured[-1].name == expect_name

    asyncio.run(scenario())


def test_fork_empty_history_cli_parity(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/fork")
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(h.app.screen, ForkModal)
                assert any(
                    "No conversation history available to fork." in t
                    for t in _system_texts(h.app.query_one("#transcript", TranscriptView))
                )

    asyncio.run(scenario())


def test_fork_command_corrupt_transcript(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                (h.runtime.session_dir / "transcript.json").write_bytes(b"{corrupt")
                h.app.query_one(Composer).load_text("/fork 0")
                await pilot.press("enter")
                await pilot.pause()
                assert any(
                    "[fork error] transcript unreadable" in t
                    for t in _system_texts(h.app.query_one("#transcript", TranscriptView))
                )

    asyncio.run(scenario())


def test_modal_open_ctrl_r_and_ctrl_b_ignored(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                await pilot.press("ctrl+r")  # no second modal stacked
                await pilot.pause()
                assert h.app.screen is modal
                await pilot.press("ctrl+b")  # no drawer behind the modal
                await pilot.pause()
                assert not h.app.query(BtwDrawer)
                assert h.app.screen is modal

    asyncio.run(scenario())


def test_rewind_modal_confirm_button_and_footer_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path, context_window=1000)
    records = _fake_checkpoint_records()
    calls: list[tuple[str, str]] = []

    def fake_rewind(cp_id: str, *, mode: Literal["both", "chat", "code"] = "both") -> RewindResult:
        calls.append((cp_id, mode))
        rec = next(r for r in records if r.id == cp_id)
        return RewindResult(
            checkpoint=rec,
            mode=mode,
            chat_reverted=True,
            code_reverted=False,
            pre_rewind_checkpoint=None,
            restored_paths=(),
            deleted_paths=(),
            skipped_gitlinks=(),
            note=None,
        )

    async def scenario() -> None:
        with _Harness(
            cfg,
            home,
            lambda req: _ok(
                {"role": "assistant", "content": "ok"},
                {"prompt_tokens": 200, "completion_tokens": 5, "total_tokens": 205},
            ),
        ) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", fake_rewind)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("seed")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                await pilot.click("#rewind-confirm")
                await pilot.pause()
                assert calls == [("cp-0001", "both")]
                # §9.5: the status bar is refreshed from the agent snapshot.
                footer = str(h.app.query_one(FooterStatus).content)
                assert "200/1000 (20%)" in footer

    asyncio.run(scenario())


def test_rewind_execute_refused_while_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, home, _work = _make_config(tmp_path)
    calls: list[str] = []

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "rewind", lambda *a, **k: calls.append("x"))
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                # White-box: even a direct execution call must refuse mid-run.
                h.app._main_busy = True
                await h.app._execute_rewind("cp-0001", "both")
                await pilot.pause()
                assert not calls
                h.app._main_busy = False

    asyncio.run(scenario())


def test_rewind_modal_all_chat_only_initial_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.context.checkpoint import CheckpointRecord

    cfg, home, _work = _make_config(tmp_path)
    records = [
        CheckpointRecord(id="cp-0001", created_at="t", label="a", message_count=1),
        CheckpointRecord(id="cp-0002", created_at="t", label="b", message_count=2),
    ]

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                # First record is chat-only: Code only disabled right at mount.
                assert modal.query_one("#rewind-code", RadioButton).disabled is True
                assert modal.query_one("#rewind-both", RadioButton).value is True

    asyncio.run(scenario())


def test_completer_popup_filter_and_hide(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                assert comp.display is False
                # Empty input never pops the list (the leading-slash guard).
                composer.load_text("")
                await pilot.pause()
                assert comp.display is False
                # Leading slash pops the full command set, in /help order.
                composer.load_text("/")
                await pilot.pause()
                assert comp.display is True
                assert comp._matches == [
                    "/status",
                    "/compact",
                    "/clone",
                    "/fork",
                    "/rewind",
                    "/btw",
                    "/back",
                    "/help",
                    "/exit",
                    "/quit",
                ]
                # Prefix filters; the popup sits flush above the composer.
                composer.load_text("/re")
                await pilot.pause()
                assert comp._matches == ["/rewind"]
                assert comp.region.y + comp.region.height == composer.region.y
                # Whitespace (argument typing) hides it.
                composer.load_text("/rewind ")
                await pilot.pause()
                assert comp.display is False
                # No matching candidate hides it.
                composer.load_text("/zzz")
                await pilot.pause()
                assert comp.display is False
                # Non-slash text never shows it.
                composer.load_text("hello")
                await pilot.pause()
                assert comp.display is False
                # Back to a bare slash reopens it.
                composer.load_text("/")
                await pilot.pause()
                assert comp.display is True

    asyncio.run(scenario())


def test_completer_navigation_wrap_and_tab(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/")
                await pilot.pause()
                n = len(comp._matches)
                await pilot.press("down", "down")
                await pilot.pause()
                assert comp.highlighted == 2
                await pilot.press("up")
                await pilot.pause()
                assert comp.highlighted == 1
                # Wrap around both ends.
                comp.highlighted = 0
                await pilot.press("up")
                await pilot.pause()
                assert comp.highlighted == n - 1
                await pilot.press("down")
                await pilot.pause()
                assert comp.highlighted == 0
                # Tab completes the highlighted command, adds a trailing space,
                # hides the popup, and never submits.
                await pilot.press("tab")
                await pilot.pause()
                assert composer.text == "/status "
                assert comp.display is False
                assert not _system_texts(h.app.query_one("#transcript", TranscriptView))

    asyncio.run(scenario())


def test_completer_enter_completes_then_submits(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/sta")
                await pilot.pause()
                assert comp.active is True
                # First Enter completes (priority submit binding is intercepted).
                await pilot.press("enter")
                await pilot.pause()
                assert composer.text == "/status "
                assert comp.display is False
                assert not _system_texts(h.app.query_one("#transcript", TranscriptView))
                # Second Enter submits the completed command for real.
                await pilot.press("enter")
                await pilot.pause()
                assert any(
                    "Context" in t or "usage" in t.lower() or "tokens" in t.lower()
                    for t in _system_texts(h.app.query_one("#transcript", TranscriptView))
                )

    asyncio.run(scenario())


def test_completer_exact_command_submits_directly(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                # A fully typed command has nothing left to complete: popup hides
                # so Enter submits it instead of re-completing.
                composer.load_text("/help")
                await pilot.pause()
                assert comp.active is False
                await pilot.press("enter")
                await pilot.pause()
                assert any(
                    "Commands:" in t
                    for t in _system_texts(h.app.query_one("#transcript", TranscriptView))
                )

    asyncio.run(scenario())


def test_completer_esc_closes_not_interrupt(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/")
                await pilot.pause()
                assert comp.active is True
                # App priority Esc routes to the popup first: close it, never
                # touch the main cancel or badge.
                await pilot.press("escape")
                await pilot.pause()
                assert comp.display is False
                assert h.app._main_cancel is None
                assert composer.text == "/"

    asyncio.run(scenario())


def test_completer_history_suppressed_while_active(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                # Seed history with a prior submit.
                composer.load_text("earlier message")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                composer.load_text("/")
                await pilot.pause()
                assert comp.active is True
                # Up/down navigate the popup, not the history ring.
                await pilot.press("up", "down")
                await pilot.pause()
                assert composer.text == "/"

    asyncio.run(scenario())


def test_completer_mouse_click_completes(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/")
                await pilot.pause()
                assert comp.active is True
                # Click the first option row (below the top border): native
                # OptionSelected completes it and returns focus to the composer.
                await pilot.click("#slash-completer", offset=(5, 1))
                await pilot.pause()
                assert composer.text == "/status "
                assert comp.display is False
                assert h.app.focused is composer

    asyncio.run(scenario())


def test_completer_absent_in_drawer(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                drawer_input = h.app.query_one("#btw-composer", BtwComposer)
                drawer_input.load_text("/")
                await pilot.pause()
                # The drawer input has no completer wired: the main popup must
                # stay hidden and the drawer text is untouched.
                assert comp.display is False
                assert drawer_input.text == "/"

    asyncio.run(scenario())


def test_completer_real_typing_flow(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                # Real key events (not load_text): each printable key falls through
                # _on_key to TextArea insert, then Changed re-syncs the popup.
                await pilot.press("/", "r", "e")
                await pilot.pause()
                assert composer.text == "/re"
                assert comp._matches == ["/rewind"]
                assert comp.display is True
                await pilot.press("enter")
                await pilot.pause()
                assert composer.text == "/rewind "
                assert comp.display is False
                # Cursor parked at the end so arguments append after the command.
                assert composer.cursor_location == (0, len("/rewind "))
                # Backspace deletes back into a bare slash and reopens the popup.
                await pilot.press(*(["backspace"] * 7))
                await pilot.pause()
                assert composer.text == "/"
                assert comp.display is True

    asyncio.run(scenario())


def test_completer_defensive_guards(tmp_path: Path) -> None:
    from textual.widgets.option_list import Option

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("untouched")
                await pilot.pause()
                # White-box: the guards are unreachable in normal flow (active
                # implies non-empty matches and a set highlight), but must be
                # no-ops if ever hit, never crash or mutate the composer.
                comp._matches = []
                comp.highlighted = None
                comp.move(1)
                comp.accept_selected()
                assert composer.text == "untouched"
                # Out-of-range native selection is ignored.
                comp._matches = ["/help"]
                comp.on_option_list_option_selected(OptionList.OptionSelected(comp, Option("x"), 5))
                assert composer.text == "untouched"
                assert comp.display is False

    asyncio.run(scenario())


def test_narrow_80x24_footer_single_line_and_flow(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path, context_window=1000)
    usage = {"prompt_tokens": 900, "completion_tokens": 50, "total_tokens": 950}

    async def scenario() -> None:
        with _Harness(
            cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"}, usage)
        ) as h:
            async with h.app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("hello narrow world")
                await pilot.press("enter")
                await h.app.workers.wait_for_complete()
                await pilot.pause()
                footer = h.app.query_one(FooterStatus)
                # The status bar stays a single line (no wrap/misalignment) even
                # with a long usage string at 80 columns.
                assert footer.size.height == 1
                assert h.app.return_code is None
                assert "900/1000 (90%)" in str(footer.content)
                # nowrap + ellipsis: the overflowing line truncates with "…"
                # rather than wrapping to a second row.
                assert footer.render_line(0).text.rstrip().endswith("…")
                # The completer still pops and sits above the composer at 80x24.
                comp = h.app.query_one(SlashCompleter)
                composer.load_text("/")
                await pilot.pause()
                assert comp.display is True
                assert comp.region.y + comp.region.height == composer.region.y
                assert h.app.return_code is None

    asyncio.run(scenario())


def test_narrow_80x24_drawer_renders(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw BTW hi")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # Drawer (min-width 32) plus main area must render without crash.
                assert h.app.query_one(BtwDrawer) is not None
                assert h.app.return_code is None
                assert h.app.query_one(FooterStatus).size.height == 1

    asyncio.run(scenario())


async def _press_batch(pilot: Any, app: LingAgentTUIApp, *keys: str) -> None:
    """Post keys as one terminal-read batch (no per-key drain), then settle.

    pilot.press waits for idle between keys, which hides same-batch cross-pump
    races; posting straight to the App pump reproduces a fast terminal batch.
    """
    for k in keys:
        char = k if len(k) == 1 else None
        ev = events.Key(k, char)
        ev.set_sender(app)
        app.post_message(ev)
    await pilot.pause()
    await pilot.pause()


def test_completer_batch_down_enter_selects_correct(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                # Same-batch / + down + enter: navigation and confirm stay ordered
                # in the widget pump, so enter completes the SECOND command.
                await _press_batch(pilot, h.app, "/", "down", "enter")
                assert composer.text == "/compact "

    asyncio.run(scenario())


def test_completer_batch_char_enter_completes_fresh(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                # Same-batch / + r + enter: the insert syncs synchronously before
                # enter, so it completes /rewind (not the stale full list).
                await _press_batch(pilot, h.app, "/", "r", "enter")
                assert composer.text == "/rewind "
                await asyncio.sleep(0)
                composer.clear()
                await pilot.pause()
                await _press_batch(pilot, h.app, "/", "r", "e", "enter")
                assert composer.text == "/rewind "

    asyncio.run(scenario())


def test_completer_batch_char_escape_dismisses(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                # Same-batch / + r + escape: Esc is handled in the widget pump
                # after the inserts, and the dismissal suppresses any in-flight
                # Changed reopening.
                await _press_batch(pilot, h.app, "/", "r", "escape")
                assert composer.text == "/r"
                assert comp.display is False
                # Typing more of the same slash word stays dismissed.
                await _press_batch(pilot, h.app, "e")
                assert comp.display is False
                # Removing the leading slash lifts the suppression.
                composer.load_text("")
                await pilot.pause()
                composer.load_text("/")
                await pilot.pause()
                assert comp.display is True

    asyncio.run(scenario())


def test_completer_busy_esc_closes_popup_then_cancels(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)
    release = threading.Event()
    reached: dict[str, Any] = {}

    async def scenario() -> None:
        with _Harness(cfg, home, _blocking_handler(release, reached)) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("slow run")
                await pilot.press("enter")
                deadline = time.monotonic() + 10
                while not reached.get("main") and time.monotonic() < deadline:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                assert reached.get("main")
                assert h.app._main_busy is True
                # Popup open while the main task runs: first Esc closes the popup
                # and must NOT cancel the main task.
                composer.load_text("/")
                await pilot.pause()
                assert comp.active is True
                await pilot.press("escape")
                await pilot.pause()
                assert comp.display is False
                assert h.app._main_cancel is not None and not h.app._main_cancel.is_set()
                # Second Esc (popup gone) cancels the main task.
                await pilot.press("escape")
                await pilot.pause()
                assert h.app._main_cancel.is_set()
                release.set()
                await h.app.workers.wait_for_complete()
                await pilot.pause()

    asyncio.run(scenario())


def test_completer_ctrl_j_newline_hides_popup(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/")
                await pilot.pause()
                assert comp.active is True
                # Ctrl+J still inserts a newline (priority binding untouched); the
                # whitespace hides the popup.
                await pilot.press("ctrl+j")
                await pilot.pause()
                assert "\n" in composer.text
                assert comp.display is False

    asyncio.run(scenario())


def test_completer_blur_hides_and_drawer_own_esc(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # Main popup open, then focus moves to the drawer input: blur must
                # hide the popup so it neither overlays the drawer nor steals Esc.
                composer.focus()
                await pilot.pause()
                composer.load_text("/")
                await pilot.pause()
                assert comp.active is True
                h.app.query_one("#btw-composer", BtwComposer).focus()
                await pilot.pause()
                assert comp.display is False
                # Esc now belongs to the drawer (idle -> close), not the popup.
                await pilot.press("escape")
                await _wait_drawer_gone(pilot, h.app)
                assert not h.app.query(BtwDrawer)

    asyncio.run(scenario())


def test_completer_hide_without_completer_is_noop(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # The drawer composer has no completer wired: hide is a no-op.
                drawer_input = h.app.query_one("#btw-composer", BtwComposer)
                assert drawer_input._completer is None
                drawer_input.hide_completer()
                assert drawer_input.completer_active is False

    asyncio.run(scenario())


def test_completer_late_option_selected_ignored(tmp_path: Path) -> None:
    from textual.widgets.option_list import Option

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/")
                await pilot.pause()
                assert comp.active is True
                comp.hide()
                # A selection arriving after the popup is hidden must not complete
                # from stale matches.
                comp.on_option_list_option_selected(
                    OptionList.OptionSelected(comp, Option("/status"), 0)
                )
                assert composer.text == "/"

    asyncio.run(scenario())


def test_narrow_80x24_rewind_modal_buttons_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.context.checkpoint import CheckpointRecord

    cfg, home, _work = _make_config(tmp_path)
    # Several records with wrapping labels: a non-shrinking list would push the
    # buttons off the 24-row screen; the flexible list keeps them visible.
    records = [
        CheckpointRecord(
            id=f"cp-{i}",
            created_at="t",
            label="a long checkpoint label that wraps " * 2,
            message_count=i,
            workspace_tree="abc",
        )
        for i in range(4)
    ]

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            async with h.app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                await pilot.press("ctrl+r")
                await pilot.pause()
                modal = h.app.screen
                assert isinstance(modal, RewindModal)
                # Buttons stay within the 24-row screen (no overflow/off-screen).
                for sel in ("#rewind-confirm", "#rewind-cancel"):
                    region = modal.query_one(sel, Button).region
                    assert region.y + region.height <= 24
                assert h.app.return_code is None
                await pilot.press("escape")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)

    asyncio.run(scenario())


def test_rewind_noarg_defaults_to_latest_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.runtime import RewindResult

    cfg, home, _work = _make_config(tmp_path)
    # cp-0002 is a legacy pre-rewind record: the default target must skip it.
    records = _fake_checkpoint_records()
    calls: list[tuple[str, str]] = []

    def fake_rewind(cp_id: str, *, mode: Literal["both", "chat", "code"] = "both") -> RewindResult:
        calls.append((cp_id, mode))
        rec = next(r for r in records if r.id == cp_id)
        return RewindResult(
            checkpoint=rec,
            mode=mode,
            chat_reverted=True,
            code_reverted=False,
            pre_rewind_checkpoint=None,
            restored_paths=(),
            deleted_paths=(),
            skipped_gitlinks=(),
            note=None,
        )

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", fake_rewind)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                # No-arg /rewind rewinds directly to the latest usable checkpoint
                # (issue #55) — it does not open the picker.
                composer.load_text("/rewind")
                await pilot.press("enter")
                await pilot.pause()
                assert calls == [("cp-0001", "both")]
                assert not isinstance(h.app.screen, RewindModal)
                # An explicit flag still applies to the default target.
                composer.load_text("/rewind --chat")
                await pilot.press("enter")
                await pilot.pause()
                assert calls[-1] == ("cp-0001", "chat")

    asyncio.run(scenario())


def test_rewind_list_opens_modal_and_rejects_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)
    records = _fake_checkpoint_records()

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                view = h.app.query_one("#transcript", TranscriptView)
                # /rewind list opens the picker (the old no-arg behavior, #55).
                composer.load_text("/rewind list")
                await pilot.press("enter")
                await pilot.pause()
                assert isinstance(h.app.screen, RewindModal)
                await pilot.press("escape")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                # list does not accept mode flags.
                composer.load_text("/rewind list --chat")
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                assert any(
                    "'list' does not accept --chat/--code." in t for t in _system_texts(view)
                )

    asyncio.run(scenario())


def test_completer_esc_dismiss_survives_blur_roundtrip(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/r")
                composer.move_cursor((0, 2))
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()
                assert comp.display is False
                # Open the drawer (Ctrl+B keeps the composer text), move focus away
                # and back: the Esc dismissal must survive the blur round-trip.
                await pilot.press("ctrl+b")
                await _wait_btw_idle(pilot, h.app)
                h.app.query_one("#btw-composer", BtwComposer).focus()
                await pilot.pause()
                composer.focus()
                await pilot.pause()
                await pilot.press("e")  # /r -> /re, same slash word
                await pilot.pause()
                assert composer.text == "/re"
                assert comp.display is False
                # Removing the slash lifts the suppression.
                composer.load_text("")
                await pilot.pause()
                composer.load_text("/")
                composer.move_cursor((0, 1))
                await pilot.pause()
                assert comp.display is True

    asyncio.run(scenario())


def test_completer_hide_not_reopened_by_inflight_changed(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                # Focus the drawer input so the main composer is unfocused, then
                # queue a Changed on the main composer: the popup must not show
                # while its composer lacks focus (in-flight Changed cannot reopen).
                h.app.query_one("#btw-composer", BtwComposer).focus()
                await pilot.pause()
                composer.load_text("/")
                await pilot.pause()
                assert comp.display is False

    asyncio.run(scenario())


def test_completer_non_edit_key_preserves_highlight(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/")
                await pilot.pause()
                await pilot.press("down")
                await pilot.pause()
                assert comp.highlighted == 1
                # Non-edit keys must not rebuild the list and reset the highlight.
                await pilot.press("left", "right", "home", "end")
                await pilot.pause()
                assert comp.highlighted == 1
                assert comp.display is True

    asyncio.run(scenario())


def test_rewind_list_empty_and_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                view = h.app.query_one("#transcript", TranscriptView)
                # /rewind list with no checkpoints: empty message, no modal.
                monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: [])
                composer.load_text("/rewind list")
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                assert any("No checkpoints recorded yet." in t for t in _system_texts(view))

                # list_checkpoints raising: error line, app stays usable.
                def boom() -> list[Any]:
                    raise OSError("disk gone")

                monkeypatch.setattr(h.runtime, "list_checkpoints", boom)
                composer.load_text("/rewind list")
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(h.app.screen, RewindModal)
                assert any("[rewind error]" in t for t in _system_texts(view))
                assert h.app._main_busy is False

    asyncio.run(scenario())


def test_rewind_noarg_all_pre_rewind_reports_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingagent.context.checkpoint import CheckpointRecord

    cfg, home, _work = _make_config(tmp_path)
    # Every record is a legacy pre-rewind point: no usable default target.
    records = [
        CheckpointRecord(
            id="cp-0001", created_at="t", label="legacy", message_count=1, is_pre_rewind=True
        )
    ]
    calls: list[str] = []

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            monkeypatch.setattr(h.runtime, "list_checkpoints", lambda: records)
            monkeypatch.setattr(h.runtime, "rewind", lambda *a, **k: calls.append("x"))
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                view = h.app.query_one("#transcript", TranscriptView)
                composer.load_text("/rewind")
                await pilot.press("enter")
                await pilot.pause()
                assert not calls
                assert any("No checkpoints recorded yet." in t for t in _system_texts(view))

    asyncio.run(scenario())


def test_completer_batch_backspace_enter_completes_fresh(tmp_path: Path) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                # /cl narrows to /clone; a same-batch backspace+enter must complete
                # from the post-delete text (/c -> /compact), not the stale /clone.
                await _press_batch(pilot, h.app, "/", "c", "l")
                assert comp._matches == ["/clone"]
                await _press_batch(pilot, h.app, "backspace", "enter")
                assert composer.text == "/compact "

    asyncio.run(scenario())


def test_completer_selection_resolves_by_id_not_index(tmp_path: Path) -> None:
    from textual.widgets.option_list import Option

    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                comp = h.app.query_one(SlashCompleter)
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/c")
                await pilot.pause()
                assert comp._matches == ["/compact", "/clone"]
                # A selection carrying id=/compact but a stale index (1 -> /clone)
                # must complete by id, not by positional index.
                comp.on_option_list_option_selected(
                    OptionList.OptionSelected(comp, Option("/compact", id="/compact"), 1)
                )
                assert composer.text == "/compact "

    asyncio.run(scenario())


def test_btw_question_during_close_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                submitted: list[str] = []
                notices: list[str] = []
                monkeypatch.setattr(h.app, "_submit_btw_question", lambda q: submitted.append(q))
                monkeypatch.setattr(h.app, "notify", lambda msg, **k: notices.append(str(msg)))
                # Drawer mid-removal: a question must not be silently dropped.
                h.app._btw_closing = True
                await h.app._open_btw("what about X?")
                assert submitted == []
                assert any("closing" in n for n in notices)

    asyncio.run(scenario())


def test_btw_ctrl_b_during_close_notifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                notices: list[str] = []
                monkeypatch.setattr(h.app, "notify", lambda msg, **k: notices.append(str(msg)))
                # Ctrl+B mid-removal must not focus the dying input silently; it
                # mirrors _open_btw's closing guard with a retry notice.
                h.app._btw_closing = True
                h.app.action_btw()
                assert any("closing" in n for n in notices)

    asyncio.run(scenario())


def test_flush_buffers_routes_main_by_id_not_dom_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                main_view = h.app.query_one("#transcript", TranscriptView)
                drawer_view = h.app.query_one("#btw-transcript", TranscriptView)
                called: list[str] = []
                monkeypatch.setattr(main_view, "_after_content", lambda: called.append("main"))
                monkeypatch.setattr(drawer_view, "_after_content", lambda: called.append("drawer"))
                # Simulate a future layout where the drawer view precedes the main
                # view in a type-based query: the main flush must still route by
                # #transcript id, not DOM order.
                orig_query = h.app.query

                def fake_query(selector: Any, *a: Any, **k: Any) -> Any:
                    if selector is TranscriptView:
                        return [drawer_view, main_view]
                    return orig_query(selector, *a, **k)

                monkeypatch.setattr(h.app, "query", fake_query)
                await h.app._flush_buffers(force=True)
                assert called and called[0] == "main"

    asyncio.run(scenario())


def test_rewind_execute_compaction_only_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                notices: list[str] = []
                monkeypatch.setattr(h.app, "notify", lambda msg, **k: notices.append(str(msg)))
                # Only compaction busy: the notice must name compaction, not a main
                # run (Esc cannot interrupt compaction).
                h.app._compact_busy = True
                await h.app._execute_rewind("cp-0001", "both")
                assert any("Compaction in progress" in n for n in notices)
                assert not any("Main task running" in n for n in notices)
                h.app._compact_busy = False

    asyncio.run(scenario())


def test_shutdown_close_failure_does_not_abort_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, lambda req: _ok({"role": "assistant", "content": "ok"})) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                composer = h.app.query_one("#composer", Composer)
                composer.load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                session = h.app._btw_session
                assert session is not None

                def boom() -> None:
                    raise PermissionError("temp dir locked")

                monkeypatch.setattr(session, "close", boom)
                # A temp-dir cleanup failure on the exit path must be a warning,
                # not an exception that aborts shutdown.
                h.app._shutdown_workers_sync(timeout=1.0)
                assert h.app._btw_session is None

    asyncio.run(scenario())


def test_btw_open_failed_reopen_during_remove_no_clobber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, home, _work = _make_config(tmp_path)

    async def scenario() -> None:
        with _Harness(cfg, home, _btw_routing_handler()) as h:
            async with h.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                h.app.query_one(Composer).load_text("/btw")
                await pilot.press("enter")
                await _wait_btw_idle(pilot, h.app)
                gate = asyncio.Event()
                entered = asyncio.Event()
                orig_remove = BtwDrawer.remove

                async def gated_remove(self: BtwDrawer) -> Any:
                    entered.set()
                    await gate.wait()
                    return await orig_remove(self)

                monkeypatch.setattr(BtwDrawer, "remove", gated_remove)
                h.app._btw_turn_text = "old cycle"
                task = asyncio.create_task(h.app._remove_btw_drawer())
                try:
                    deadline = time.monotonic() + 10
                    while not entered.is_set() and time.monotonic() < deadline:
                        await asyncio.sleep(0.02)
                    assert entered.is_set()
                    # A reopen during the await owns fresh state + a bumped
                    # generation; the resuming removal must not wipe it.
                    h.app._btw_generation += 1
                    h.app._btw_turn_text = "new cycle state"
                finally:
                    gate.set()
                await task
                await pilot.pause()
                assert h.app._btw_turn_text == "new cycle state"

    asyncio.run(scenario())
