"""Textual app: event bridge, worker lifecycle, event mapping, and slash commands."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
import sys
import threading
import time
from typing import Any, Literal

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding

from lingagent.context import (
    clone_session,
    find_safe_turn_boundaries,
    fork_session,
    read_transcript_items,
)
from lingagent.core.protocols import ShellBackend
from lingagent.core.types import AgentEvent, LingAgentError
from lingagent.providers import ProviderRegistry
from lingagent.runtime import (
    AgentRuntime,
    RuntimeConfig,
    create_runtime,
    resolve_session_target,
    summarize_fork_boundary,
)
from lingagent.tui.messages import (
    CompactFinished,
    EventMessage,
    RunFinished,
    Submitted,
    TraceWarningMessage,
)
from lingagent.tui.widgets import (
    AssistantMarkdown,
    Composer,
    FooterStatus,
    HeaderBar,
    ThinkingBlock,
    ToolCard,
    TranscriptView,
)

_FLUSH_INTERVAL_S = 0.04
_CTRL_C_DOUBLE_PRESS_S = 2.0
_HISTORY_CAP = 100

_HELP_TEXT = (
    "Commands: /status /compact [focus] /clone [target_dir] /fork [idx] [target_dir] "
    "/rewind [id] [--chat|--code] /help /exit /quit\n"
    "Keys: Enter send · Ctrl+J newline · Esc interrupt · Ctrl+T thinking · Ctrl+Q quit"
)


class _EventBridge:
    """Late-binding adapter so create_runtime callbacks can precede App construction."""

    def __init__(self) -> None:
        self._app: LingAgentTUIApp | None = None

    def attach(self, app: LingAgentTUIApp) -> None:
        self._app = app

    def detach(self) -> None:
        self._app = None

    def on_event(self, event: AgentEvent) -> None:
        # Called from worker threads: post_message is the one thread-safe UI entry.
        app = self._app
        if app is not None:
            app.post_message(EventMessage(event))

    def on_trace_warning(self, text: str) -> None:
        app = self._app
        if app is not None:
            app.post_message(TraceWarningMessage(text))


class LingAgentTUIApp(App):
    """Three-pane conversation UI over one AgentRuntime; main runs are serialized."""

    CSS_PATH = "app.tcss"
    TITLE = "lingagent"
    BINDINGS = [
        Binding("ctrl+c", "tri_state", priority=True, show=False),
        Binding("escape", "interrupt", priority=True, show=False),
        Binding("ctrl+t", "toggle_thinking", show=False),
        Binding("ctrl+q", "quit", priority=True, show=False),
    ]

    def __init__(
        self,
        runtime: AgentRuntime,
        bridge: _EventBridge,
        config: RuntimeConfig,
        *,
        show_thinking: bool = False,
        home: Path,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.bridge = bridge
        self.config = config
        self._home = home
        self._badge = "IDLE"
        self._main_busy = False
        self._main_cancel: threading.Event | None = None
        self._compact_busy = False
        self._turn = 0
        self._turn_md: AssistantMarkdown | None = None
        self._turn_think: ThinkingBlock | None = None
        self._turn_text = ""
        self._think_text = ""
        self._toolcards: dict[tuple[int, str], ToolCard] = {}
        self._tool_started: dict[tuple[int, str], float] = {}
        self._flush_lock = asyncio.Lock()
        self._thinking_expanded = show_thinking
        self._last_ctrl_c = 0.0
        # Per-worker completion events, tracked so run_tui_app can cancel and wait
        # for the work to finish on every exit path (including Textual's fatal-
        # exception path, which never delivers ExitApp). Events rather than thread
        # joins: @work(thread=True) runs on persistent executor threads that never
        # exit, so joining the thread would hang.
        self._worker_events: set[threading.Event] = set()
        # Guards _worker_events across the UI thread (add), worker threads
        # (discard), and the cleanup snapshot, which run concurrently.
        self._worker_lock = threading.Lock()

    # --- layout & lifecycle ---

    def compose(self) -> ComposeResult:
        yield HeaderBar(id="header")
        yield TranscriptView(id="transcript")
        yield FooterStatus(id="footer")
        yield Composer(id="composer")

    def on_mount(self) -> None:
        self._refresh_header()
        self._refresh_footer()
        self.query_one(Composer).focus()
        self.set_interval(_FLUSH_INTERVAL_S, self._flush_buffers)
        if self.config.resume:
            self._replay_history()

    async def action_quit(self) -> None:
        # Cancel cooperative workers and wait for the threads before detaching;
        # the Provider pool is released by run_tui_app's context exit afterwards.
        if self._main_cancel is not None:
            self._main_cancel.set()
        try:
            await self.workers.wait_for_complete()
        except Exception:
            pass  # a failed/cancelled worker must not block exit
        self.bridge.detach()
        self.exit()

    async def _shutdown(self) -> None:
        # Signal cooperative cancel while the loop is still alive. On Python 3.12
        # App.run() uses asyncio.run(), whose Runner.close() blocks in
        # shutdown_default_executor() BEFORE run() returns; setting cancel only in
        # run_tui_app's finally would be too late (the blocked worker never gets
        # the signal). _shutdown runs inside run_async on every exit path,
        # including the fatal-exception path, before that executor shutdown.
        if self._main_cancel is not None:
            self._main_cancel.set()
        try:
            await self.workers.wait_for_complete()
        except Exception:
            pass  # a failed/cancelled worker must not block shutdown
        self.bridge.detach()
        await super()._shutdown()

    def _shutdown_workers_sync(self, timeout: float) -> None:
        """Cancel and wait for worker completion synchronously, loop-independent.

        Called from run_tui_app's finally so the guarantee holds on every exit
        path, including Textual's fatal-exception path (which closes messages
        without delivering ExitApp). The main worker observes the cancel event;
        the wait is bounded so a stuck provider call cannot hang shutdown forever.
        """
        if self._main_cancel is not None:
            self._main_cancel.set()
        with self._worker_lock:
            pending = list(self._worker_events)
        for done in pending:
            if not done.wait(timeout):
                # Bounded-wait invariant: a worker still running past the timeout
                # (e.g. a compact call with no cancel path) is abandoned so exit
                # cannot hang forever; surface it rather than failing silently.
                sys.stderr.write(
                    "[tui] warning: a background worker did not finish within "
                    f"{timeout:.0f}s of shutdown; continuing exit.\n"
                )

    def _refresh_header(self) -> None:
        self.query_one(HeaderBar).set_state(
            profile=self.config.profile,
            provider_model=f"{self.config.provider}:{self.config.model}",
            workdir=self.config.workdir.as_posix(),
            badge=self._badge,
        )

    def _refresh_footer(self) -> None:
        # Snapshot reads only: token accounting lives in AgentLoop, never in the UI.
        self.query_one(FooterStatus).set_usage(
            last_prompt_tokens=self.runtime.agent.last_prompt_tokens,
            context_window=self.config.context_window,
            usage=self.runtime.agent.total_usage,
        )

    # --- submission & main worker ---

    async def on_submitted(self, message: Submitted) -> None:
        text = message.text
        if text.startswith("/"):
            await self._handle_command(text)
            return
        if self._main_busy or self._compact_busy:
            if self._main_busy:
                self.notify(
                    "Main task running — press Esc to interrupt.", severity="warning", markup=False
                )
            else:
                self.notify(
                    "Compaction in progress — please wait.", severity="warning", markup=False
                )
            return
        self._start_main(text)

    def _start_main(self, text: str) -> None:
        try:
            self.runtime.create_checkpoint(label=text)
        except Exception as exc:
            self.notify(f"Checkpoint skipped: {exc}", severity="warning", markup=False)
        self._main_busy = True
        self._main_cancel = threading.Event()
        self._badge = "THINKING"
        self._refresh_header()
        view = self.query_one(TranscriptView)
        view.resume_follow()
        view.add_user(text)
        # Register the completion event in the UI thread BEFORE scheduling, so a
        # concurrent cleanup snapshot cannot miss a worker that has not yet run.
        done = threading.Event()
        with self._worker_lock:
            self._worker_events.add(done)
        self._run_main_worker(text, self._main_cancel, done)

    @work(thread=True)
    def _run_main_worker(self, text: str, cancel: threading.Event, done: threading.Event) -> None:
        try:
            result = self.runtime.agent.run(text, cancel=cancel)
            # Post before done.set() releases cleanup, so the message is queued
            # while the app is still alive rather than after it unloads.
            self.post_message(RunFinished(result))
        except Exception as exc:
            self.post_message(RunFinished(None, exc))
        finally:
            done.set()
            with self._worker_lock:
                self._worker_events.discard(done)

    def on_run_finished(self, message: RunFinished) -> None:
        if self._shutting_down:
            return
        self._main_busy = False
        self._main_cancel = None
        view = self.query_one(TranscriptView)
        if message.error is not None:
            view.add_system(
                f"[run error] {type(message.error).__name__}: {message.error}", error=True
            )
            self._badge = "ERROR"
        else:
            result = message.result
            if result is not None and result.status == "cancelled":
                view.add_system("[cancelled]")
            elif result is not None and result.status == "max_turns":
                view.add_system(f"[stopped: reached max_turns ({result.turns})]")
            self._badge = "IDLE"
        self._refresh_header()
        self._refresh_footer()

    # --- event mapping (all 11 AgentEvent types) ---

    async def on_event_message(self, message: EventMessage) -> None:
        if self._shutting_down:
            return  # queued events must not touch the DOM during shutdown
        event = message.event
        kind = event.type
        data = event.data
        view = self.query_one(TranscriptView)
        if kind == "run_start":
            self._badge = "THINKING"
            self._refresh_header()
        elif kind == "turn_start":
            await self._flush_buffers(force=True)
            self._turn = event.turn if event.turn is not None else self._turn + 1
            self._turn_md = None
            self._turn_think = None
            self._turn_text = ""
            self._think_text = ""
            self._badge = "THINKING"
            self._refresh_header()
        elif kind == "llm_delta":
            self._on_llm_delta(data)
        elif kind == "llm_response":
            content = data.get("content")
            if self._turn_md is None and isinstance(content, str) and content.strip():
                self._turn_md = view.new_assistant()
                # Sync the streaming buffer too, or the periodic flush would
                # overwrite the backfilled body with the empty delta buffer.
                self._turn_text = content
                await self._turn_md.set_text(content)
            self._refresh_footer()
        elif kind == "tool_start":
            await self._flush_buffers(force=True)
            key = (self._turn, str(data.get("id")))
            card = view.new_toolcard(str(data.get("id")), str(data.get("name")), data.get("args"))
            self._toolcards[key] = card
            self._tool_started[key] = time.monotonic()
            self._badge = f"TOOL: {data.get('name')}"
            self._refresh_header()
        elif kind == "tool_end":
            key = (self._turn, str(data.get("id")))
            card = self._toolcards.get(key)
            if card is not None:
                started = self._tool_started.pop(key, None)
                elapsed = time.monotonic() - started if started is not None else 0.0
                card.mark_done(
                    is_error=bool(data.get("is_error")),
                    cancelled=bool(data.get("cancelled")),
                    elapsed_s=elapsed,
                    content_len=int(data.get("content_len", 0)),
                    output_file=data.get("output_file"),
                )
            self._badge = "THINKING"
            self._refresh_header()
        elif kind == "retry":
            view.add_system(
                f"[retry {data.get('attempt')}/{data.get('max_retries')}] "
                f"{data.get('error')} (backoff {data.get('delay_s')}s)"
            )
        elif kind == "context_compacted":
            view.add_system(
                f"[compacted {data.get('kind')}] "
                f"{data.get('before_tokens')} -> {data.get('after_tokens')} tokens"
            )
            self._refresh_footer()
        elif kind == "compaction_superseded":
            view.add_system("[compaction superseded by concurrent external edits]")
            self._refresh_footer()
        elif kind == "error":
            view.add_system(f"[error] {data.get('error')}", error=True)
        elif kind == "run_end":
            await self._flush_buffers(force=True)
            self._refresh_footer()

    def _on_llm_delta(self, data: dict[str, Any]) -> None:
        view = self.query_one(TranscriptView)
        kind = data.get("kind")
        text = data.get("text") or ""
        if kind == "text" and text:
            if self._turn_md is None:
                self._turn_md = view.new_assistant()
            self._turn_text += text
        elif kind == "thinking" and text:
            if self._turn_think is None:
                self._turn_think = view.new_thinking(expanded=self._thinking_expanded)
            self._think_text += text

    @property
    def _shutting_down(self) -> bool:
        """True once exit or shutdown pruning began; DOM access is unsafe then."""
        return self._exit or self._closing or self._pruning

    async def _flush_buffers(self, force: bool = False) -> None:
        # The interval timer can fire during shutdown pruning (which does not
        # always set _exit); bail out before touching the DOM.
        if self._shutting_down:
            return
        # A non-forced tick merges into the next round if a flush is in progress;
        # a forced flush (turn_start/tool_start/run_end) serializes behind it.
        if not force and self._flush_lock.locked():
            return
        async with self._flush_lock:
            # Re-check after acquiring: shutdown may have begun, or the screen
            # been pruned, while this flush waited for the lock.
            if self._shutting_down:
                return
            views = self.query(TranscriptView)
            if not views:
                return
            view = views.first()
            if self._turn_md is not None and self._turn_text != self._turn_md.current_text:
                await self._turn_md.set_text(self._turn_text)
            if self._turn_think is not None and self._think_text != self._turn_think.current_text:
                self._turn_think.set_text(self._think_text)
            view._after_content()

    # --- key bindings ---

    def action_interrupt(self) -> None:
        if self._main_busy and self._main_cancel is not None:
            self._main_cancel.set()
            self._badge = "CANCELLING"
            self._refresh_header()

    def action_tri_state(self) -> None:
        composer = self.query_one(Composer)
        if composer.selected_text:
            self.copy_to_clipboard(composer.selected_text)
            return
        if self._main_busy:
            self.action_interrupt()
            return
        now = time.monotonic()
        if self._last_ctrl_c and now - self._last_ctrl_c <= _CTRL_C_DOUBLE_PRESS_S:
            self.call_later(self.action_quit)
        else:
            self._last_ctrl_c = now
            self.notify("Press Ctrl+C again within 2s to quit.", severity="warning", markup=False)

    def action_toggle_thinking(self) -> None:
        self._thinking_expanded = not self._thinking_expanded
        for block in self.query(ThinkingBlock):
            block.set_expanded(self._thinking_expanded)

    # --- slash commands ---

    async def _handle_command(self, text: str) -> None:
        # split(None, 1) keeps the raw remainder intact: target paths may contain
        # consecutive spaces (Windows), which a full split()+join would collapse.
        parts = text.split(None, 1)
        cmd = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        view = self.query_one(TranscriptView)
        if cmd in ("/exit", "/quit"):
            await self.action_quit()
            return
        if cmd == "/help":
            view.add_system(_HELP_TEXT)
            return
        if cmd == "/status":
            view.add_system(self._status_line())
            return
        if self._main_busy or self._compact_busy:
            if self._main_busy:
                self.notify(
                    "Main task running — write commands are blocked (Esc to interrupt).",
                    severity="warning",
                    markup=False,
                )
            else:
                self.notify(
                    "Compaction in progress — write commands are blocked.",
                    severity="warning",
                    markup=False,
                )
            return
        if cmd == "/compact":
            self._compact_busy = True
            self._badge = "COMPACTING"
            self._refresh_header()
            done = threading.Event()
            with self._worker_lock:
                self._worker_events.add(done)
            self._compact_worker(arg or None, done)
        elif cmd == "/clone":
            self._cmd_clone(arg)
        elif cmd == "/fork":
            self._cmd_fork(arg)
        elif cmd == "/rewind":
            await self._cmd_rewind(arg)
        else:
            view.add_system(f"Unknown command: {cmd}. Type /help for available commands.")

    def _status_line(self) -> str:
        usage = self.runtime.agent.total_usage
        lines = [
            f"session: {self.runtime.session_dir.as_posix()}",
            f"profile: {self.config.profile} · provider: {self.config.provider} · "
            f"model: {self.config.model}",
        ]
        if self.runtime.trace_dir is not None:
            lines.append(f"trace: {self.runtime.trace_dir.as_posix()}")
        lines.append(
            f"tokens: in {usage.prompt_tokens} / out {usage.completion_tokens} / "
            f"cached {usage.cached_tokens} · last prompt {self.runtime.agent.last_prompt_tokens}"
        )
        return "\n".join(lines)

    @work(thread=True)
    def _compact_worker(self, focus: str | None, done: threading.Event) -> None:
        try:
            result = self.runtime.agent.compact(focus=focus)
            if result is None:
                summary = "Compaction not available or not needed in the current profile."
            else:
                summary = (
                    f"Compacted ({result.kind}): "
                    f"{result.before_tokens} -> {result.after_tokens} tokens."
                )
            self.post_message(CompactFinished(summary))
        except Exception as exc:
            self.post_message(CompactFinished(None, exc))
        finally:
            done.set()
            with self._worker_lock:
                self._worker_events.discard(done)

    def on_compact_finished(self, message: CompactFinished) -> None:
        if self._shutting_down:
            return
        self._compact_busy = False
        self._badge = "IDLE"
        self._refresh_header()
        view = self.query_one(TranscriptView)
        if message.error is not None:
            view.add_system(
                f"[compact error] {type(message.error).__name__}: {message.error}", error=True
            )
        elif message.summary is not None:
            view.add_system(message.summary)
        self._refresh_footer()

    def _cmd_clone(self, arg: str) -> None:
        view = self.query_one(TranscriptView)
        try:
            target = resolve_session_target(
                arg,
                home=self._home,
                workdir=self.config.workdir,
                trace_dir=self.runtime.trace_dir,
            )
            cloned = clone_session(self.runtime.session_dir, target)
        except (LingAgentError, ValueError, OSError) as exc:
            view.add_system(f"[clone error] {type(exc).__name__}: {exc}", error=True)
            return
        view.add_system(
            f"Cloned session to: {cloned.as_posix()}\n"
            f"Resume with: lingagent --resume {cloned.as_posix()}"
        )

    def _cmd_fork(self, arg: str) -> None:
        view = self.query_one(TranscriptView)
        try:
            items = read_transcript_items(self.runtime.session_dir)
        except (LingAgentError, OSError, ValueError) as exc:
            view.add_system(f"[fork error] transcript unreadable: {exc}", error=True)
            return
        boundaries = find_safe_turn_boundaries(items)
        if not arg:
            lines = [f"  {idx}: {summarize_fork_boundary(items, idx)}" for idx in boundaries]
            view.add_system(
                "Safe fork points:\n" + "\n".join(lines) + "\nUsage: /fork <cut_index> [target_dir]"
            )
            return
        # split(None, 1) keeps spaces inside the target path (Windows paths often
        # contain spaces); only the first whitespace run separates idx from target.
        pieces = arg.split(None, 1)
        try:
            cut_idx = int(pieces[0])
        except ValueError:
            view.add_system("Usage: /fork <cut_index> [target_dir]")
            return
        if cut_idx not in boundaries:
            view.add_system(f"[fork error] {cut_idx} is not a safe fork boundary.")
            return
        try:
            target = resolve_session_target(
                pieces[1] if len(pieces) > 1 else "",
                home=self._home,
                workdir=self.config.workdir,
                trace_dir=self.runtime.trace_dir,
            )
            forked = fork_session(self.runtime.session_dir, target, cut_index=cut_idx)
        except (LingAgentError, ValueError, OSError) as exc:
            view.add_system(f"[fork error] {type(exc).__name__}: {exc}", error=True)
            return
        view.add_system(
            f"Forked session at #{cut_idx} to: {forked.as_posix()}\n"
            f"Resume with: lingagent --resume {forked.as_posix()}"
        )

    async def _cmd_rewind(self, arg: str) -> None:
        view = self.query_one(TranscriptView)
        if not arg:
            try:
                records = self.runtime.list_checkpoints()
            except (LingAgentError, ValueError, OSError) as exc:
                view.add_system(f"[rewind error] {type(exc).__name__}: {exc}", error=True)
                return
            if not records:
                view.add_system("No checkpoints yet.")
                return
            lines = []
            for rec in records:
                scope = "code+chat" if rec.workspace_tree else "chat-only"
                marker = " [pre-rewind]" if rec.is_pre_rewind else ""
                lines.append(
                    f"  {rec.id} · {rec.created_at} · {scope} · {rec.message_count} msgs · "
                    f"{rec.label}{marker}"
                )
            view.add_system(
                "Checkpoints:\n" + "\n".join(lines) + "\nUsage: /rewind <id> [--chat|--code]"
            )
            return
        # Strict parsing mirroring cli/main.py: arbitrary order, mutually exclusive
        # --chat/--code, reject unknown flags and extra args, require an id. A typo
        # like --chat-only must NOT silently fall back to mode="both" (which would
        # roll back the user's workspace code).
        cp_id: str | None = None
        selected_mode: Literal["chat", "code"] | None = None
        for token in arg.split():
            if token in ("--chat", "--code"):
                if selected_mode is not None:
                    view.add_system(
                        "[rewind error] Specify at most one of --chat or --code.", error=True
                    )
                    return
                selected_mode = "chat" if token == "--chat" else "code"
            elif token.startswith("-"):
                view.add_system(
                    f"[rewind error] Unknown flag: {token!r}. Use --chat or --code.", error=True
                )
                return
            elif cp_id is not None:
                view.add_system(
                    f"[rewind error] Unexpected extra argument {token!r}. "
                    "Usage: /rewind <id> [--chat|--code]",
                    error=True,
                )
                return
            else:
                cp_id = token
        if cp_id is None:
            view.add_system(
                "[rewind error] Missing checkpoint id. Usage: /rewind <id> [--chat|--code]",
                error=True,
            )
            return
        mode: Literal["both", "chat", "code"] = selected_mode or "both"
        try:
            result = self.runtime.rewind(cp_id, mode=mode)
        except (LingAgentError, ValueError, OSError) as exc:
            view.add_system(f"[rewind error] {type(exc).__name__}: {exc}", error=True)
            return
        chat_word = "yes" if result.chat_reverted else "no"
        code_word = "yes" if result.code_reverted else "no"
        summary = (
            f"Rewound to {result.checkpoint.id} "
            f"(chat={chat_word}, code={code_word}; "
            f"restored={len(result.restored_paths)}, deleted={len(result.deleted_paths)})."
        )
        if result.note:
            summary += f"\nNote: {result.note}"
        if result.pre_rewind_checkpoint is not None:
            mode_suffix = f" --{result.mode}" if result.mode in ("chat", "code") else ""
            summary += f"\nUndo with: /rewind {result.pre_rewind_checkpoint.id}{mode_suffix}"
        # Re-render first: remove_children would wipe a confirmation line added earlier.
        await view.remove_children()
        self._replay_history()
        view.add_system(summary)
        self._refresh_footer()

    # --- resume replay & warnings ---

    def _replay_history(self) -> None:
        view = self.query_one(TranscriptView)
        try:
            items = read_transcript_items(self.runtime.session_dir)
        except (LingAgentError, OSError, ValueError) as exc:
            view.add_system(
                f"[history] transcript unreadable ({exc}); starting fresh — "
                "the first run self-heals.",
                error=True,
            )
            return
        view.render_history(items, cap=_HISTORY_CAP)

    def on_trace_warning_message(self, message: TraceWarningMessage) -> None:
        if self._shutting_down:
            return
        self.query_one(TranscriptView).add_system(f"[trace] {message.text}")


def run_tui_app(
    config: RuntimeConfig,
    *,
    show_thinking: bool = False,
    env: Mapping[str, str],
    home: Path,
    provider_registry: ProviderRegistry | None = None,
    shell_backend_factory: Callable[[], ShellBackend] | None = None,
) -> int:
    """Assemble the runtime, drive the Textual app, and release the Provider pool."""
    bridge = _EventBridge()
    with create_runtime(
        config,
        env=env,
        home=home,
        on_event=bridge.on_event,
        on_trace_warning=bridge.on_trace_warning,
        provider_registry=provider_registry,
        shell_backend_factory=shell_backend_factory,
    ) as runtime:
        app = LingAgentTUIApp(runtime, bridge, config, show_thinking=show_thinking, home=home)
        bridge.attach(app)
        try:
            app.run()
        finally:
            # Guarantee cancel→join→detach before the Provider pool is released,
            # on every exit path (normal, fatal exception, or unexpected error).
            app._shutdown_workers_sync(timeout=config.timeout_s + 5.0)
            bridge.detach()
        return app.return_code or 0
