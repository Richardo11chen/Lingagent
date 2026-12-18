"""Textual app: event bridge, worker lifecycle, event mapping, and slash commands."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
import sys
import threading
import time
from typing import Any, Literal, cast

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import Button, TextArea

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
    BtwSession,
    RuntimeConfig,
    create_runtime,
    resolve_session_target,
)
from lingagent.tui.messages import (
    BtwAskFinished,
    BtwClosed,
    BtwEventMessage,
    BtwOpened,
    BtwOpenFailed,
    BtwSubmitted,
    CompactFinished,
    EventMessage,
    RunFinished,
    Submitted,
    TraceWarningMessage,
)
from lingagent.tui.panels import BtwDrawer, ForkModal, RewindModal, SlashCompleter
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
_BTW_CLOSE_TIMEOUT_PAD_S = 5.0

_HELP_TEXT = (
    "Commands: /status /compact [focus] /clone [target_dir] /fork [idx] [target_dir] "
    "/rewind [id|list] [--chat|--code] (no id = latest) /btw [question] /back /help /exit /quit\n"
    "Keys: Enter send · Ctrl+J newline · Esc interrupt · Ctrl+B btw · Ctrl+T thinking · Ctrl+Q quit"
)

# Completion candidates mirror _handle_command's dispatch set, in /help order.
_SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/status", "show session status"),
    ("/compact", "compact the context [focus]"),
    ("/clone", "clone this session [target_dir]"),
    ("/fork", "fork at a safe cut point [idx] [target_dir]"),
    ("/rewind", "rewind to a checkpoint [id|list] [--chat|--code]"),
    ("/btw", "open the side-question drawer [question]"),
    ("/back", "close the /btw drawer"),
    ("/help", "list commands and keys"),
    ("/exit", "quit"),
    ("/quit", "quit"),
)

_BTW_HELP_TEXT = (
    "Btw commands:\n"
    "  /status                    Show side-session usage and snapshot size\n"
    "  /back                      Return to main session (also /done, /exit, /quit)\n"
    "  /help                      Show this help"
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
        # Non-priority: a focused Composer intercepts Esc in _on_key first (the
        # widget pump) so completion dismissal is ordered with same-batch
        # keystrokes; otherwise Esc bubbles here for modal/drawer/main routing.
        Binding("escape", "interrupt", show=False),
        Binding("ctrl+b", "btw", show=False),
        Binding("ctrl+r", "rewind_modal", show=False),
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
        # /btw side session: an independent worker group, never gated by
        # _main_busy; its rendering state mirrors the main turn buffers.
        self._btw_session: BtwSession | None = None
        self._btw_busy = False
        self._btw_cancel: threading.Event | None = None
        self._btw_ask_done: threading.Event | None = None
        self._btw_pending_question: str | None = None
        self._btw_closing = False
        self._btw_mounting = False
        # Open-cycle counter: every worker message carries the generation it was
        # scheduled with, so late messages from a closed/replaced session cannot
        # mutate the current drawer's state (busy flag, cancel event, transcript).
        self._btw_generation = 0
        self._btw_turn = 0
        self._btw_turn_md: AssistantMarkdown | None = None
        self._btw_turn_think: ThinkingBlock | None = None
        self._btw_turn_text = ""
        self._btw_think_text = ""
        self._btw_toolcards: dict[tuple[int, str], ToolCard] = {}
        self._btw_tool_started: dict[tuple[int, str], float] = {}

    # --- layout & lifecycle ---

    def compose(self) -> ComposeResult:
        yield HeaderBar(id="header")
        yield TranscriptView(id="transcript")
        yield FooterStatus(id="footer")
        composer = Composer(id="composer")
        completer = SlashCompleter(_SLASH_COMMANDS, composer)
        composer.set_completer(completer)
        yield composer
        yield completer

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
        if self._btw_cancel is not None:
            self._btw_cancel.set()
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
        if self._btw_cancel is not None:
            self._btw_cancel.set()
        try:
            await self.workers.wait_for_complete()
        except Exception:
            pass  # a failed/cancelled worker must not block shutdown
        # Close any still-open side session (idempotent; the closer worker may
        # have done it already). Never touches the shared Provider. Wrapped like
        # the other cleanup paths: a temp-dir failure (e.g. an abandoned worker
        # still holding a file handle on Windows) must not abort shutdown.
        if self._btw_session is not None:
            self._close_stale_session(self._btw_session)
            self._btw_session = None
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
        if self._btw_cancel is not None:
            self._btw_cancel.set()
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
        if self._btw_session is not None:
            # Wrapped: a temp-dir failure must not abort the exit guarantee.
            self._close_stale_session(self._btw_session)
            self._btw_session = None

    def _main_transcript(self) -> TranscriptView:
        # Explicit id: with the drawer mounted there are two TranscriptViews;
        # never rely on DOM order to pick the main one.
        return self.query_one("#transcript", TranscriptView)

    def _hide_main_completer(self) -> None:
        # Defensive query: a scheduled open/close callback can fire during the
        # shutdown pruning window when the composer may already be detached.
        composers = [w for w in self.query("#composer") if isinstance(w, Composer)]
        if composers:
            composers[0].hide_completer()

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
        view = self._main_transcript()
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
        view = self._main_transcript()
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
        view = self._main_transcript()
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
        view = self._main_transcript()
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
            # Explicit #transcript (not DOM order): with the drawer mounted there
            # are two TranscriptViews; defensive query survives the pruning window.
            views = [w for w in self.query("#transcript") if isinstance(w, TranscriptView)]
            if not views:
                return
            view = views[0]
            if self._turn_md is not None and self._turn_text != self._turn_md.current_text:
                await self._turn_md.set_text(self._turn_text)
            if self._turn_think is not None and self._think_text != self._turn_think.current_text:
                self._turn_think.set_text(self._think_text)
            view._after_content()
            # The drawer's streaming buffers flush under the same lock, so the
            # reentrancy guarantee covers both transcripts. The parent check
            # skips widgets already detached by pruning (is_mounted stays True
            # forever and is_running lags until the pump closes — both verified
            # against Textual 8.2.8). The residual mid-prune window is benign:
            # update() on a closing pump is a no-op.
            if (
                self._btw_turn_md is not None
                and self._btw_turn_md.parent is not None
                and self._btw_turn_text != self._btw_turn_md.current_text
            ):
                await self._btw_turn_md.set_text(self._btw_turn_text)
            if (
                self._btw_turn_think is not None
                and self._btw_turn_think.parent is not None
                and self._btw_think_text != self._btw_turn_think.current_text
            ):
                self._btw_turn_think.set_text(self._btw_think_text)
            btw_drawer = self._btw_drawer()
            if btw_drawer is not None:
                # Defensive: the interval can fire while drawer.remove() is
                # pruning its children; a bare query_one would crash the app.
                btw_views = btw_drawer.query(TranscriptView)
                if btw_views:
                    btw_views.first()._after_content()

    # --- key bindings ---

    def action_interrupt(self) -> None:
        # Esc is non-priority: a pushed ModalScreen's own escape binding dismisses
        # it (Textual's modal binding chain stops at the modal, so this App action
        # is not reached while a modal is open). Completion-popup Esc is handled
        # in Composer._on_key (widget pump). Here Esc is context-routed: an open
        # drawer owns it (cancel the side answer when busy, close when idle) and
        # never touches the main task's cancel.
        if self._btw_drawer() is not None:
            if self._btw_busy and self._btw_cancel is not None:
                self._btw_cancel.set()
            else:
                self.call_later(self._close_btw)
            return
        if self._main_busy and self._main_cancel is not None:
            self._main_cancel.set()
            self._badge = "CANCELLING"
            self._refresh_header()

    def action_tri_state(self) -> None:
        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)  # Ctrl+C over a modal cancels the modal
            return
        # Copy from whichever TextArea is focused (main composer or drawer input).
        focused = self.focused
        if isinstance(focused, TextArea) and focused.selected_text:
            self.copy_to_clipboard(focused.selected_text)
            return
        if self._btw_drawer() is not None:
            # Drawer context mirrors the tri-state on the side session: cancel
            # the side answer when busy, otherwise fall through to double-press
            # quit (2026-12-17 ruling; Esc alone owns drawer close/cancel too).
            if self._btw_busy:
                if self._btw_cancel is not None:
                    self._btw_cancel.set()
                return
        elif self._main_busy:
            if self._main_cancel is not None:
                self._main_cancel.set()
                self._badge = "CANCELLING"
                self._refresh_header()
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
        view = self._main_transcript()
        if cmd in ("/exit", "/quit"):
            await self.action_quit()
            return
        if cmd == "/help":
            view.add_system(_HELP_TEXT)
            return
        if cmd == "/status":
            view.add_system(self._status_line())
            return
        # /btw and /back are deliberately ahead of the busy gate: the side
        # session is an independent worker group and stays usable while the
        # main task runs (spec §9.5).
        if cmd == "/btw":
            await self._open_btw(arg or None)
            return
        if cmd == "/back":
            if self._btw_drawer() is not None:
                await self._close_btw()
            else:
                view.add_system("No /btw drawer is open.")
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
            await self._cmd_fork(arg)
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
        view = self._main_transcript()
        if message.error is not None:
            view.add_system(
                f"[compact error] {type(message.error).__name__}: {message.error}", error=True
            )
        elif message.summary is not None:
            view.add_system(message.summary)
        self._refresh_footer()

    def _cmd_clone(self, arg: str) -> None:
        view = self._main_transcript()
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

    async def _cmd_fork(self, arg: str) -> None:
        view = self._main_transcript()
        if not arg:
            self._open_fork_modal()
            return
        # split(None, 1) keeps spaces inside the target path (Windows paths often
        # contain spaces); only the first whitespace run separates idx from target.
        pieces = arg.split(None, 1)
        try:
            cut_idx = int(pieces[0])
        except ValueError:
            view.add_system("Usage: /fork <cut_index> [target_dir]")
            return
        await self._execute_fork(cut_idx, pieces[1] if len(pieces) > 1 else "")

    async def _execute_fork(self, cut_idx: int, target_arg: str) -> None:
        view = self._main_transcript()
        # CLI parity: trim surrounding whitespace, keep internal runs of spaces.
        target_arg = target_arg.strip()
        try:
            items = read_transcript_items(self.runtime.session_dir)
        except (LingAgentError, OSError, ValueError) as exc:
            view.add_system(f"[fork error] transcript unreadable: {exc}", error=True)
            return
        if cut_idx not in find_safe_turn_boundaries(items):
            view.add_system(f"[fork error] {cut_idx} is not a safe fork boundary.")
            return
        try:
            target = resolve_session_target(
                target_arg,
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
        view = self._main_transcript()
        # Strict parsing mirroring cli/main.py: arbitrary order, mutually exclusive
        # --chat/--code, reject unknown flags and extra args. A typo like
        # --chat-only must NOT silently fall back to mode="both" (which would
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
                    "Usage: /rewind [id|list] [--chat|--code]",
                    error=True,
                )
                return
            else:
                cp_id = token
        # `/rewind list` opens the picker (the old no-arg behavior, issue #55).
        if cp_id == "list":
            if selected_mode is not None:
                view.add_system("[rewind error] 'list' does not accept --chat/--code.", error=True)
                return
            self._open_rewind_modal()
            return
        # No id defaults to the most recent usable checkpoint (issue #55); legacy
        # pre-rewind records from old sessions are skipped for the default target.
        if cp_id is None:
            try:
                records = self.runtime.list_checkpoints()
            except (LingAgentError, ValueError, OSError) as exc:
                view.add_system(f"[rewind error] {type(exc).__name__}: {exc}", error=True)
                return
            usable = [rec for rec in records if not rec.is_pre_rewind]
            if not usable:
                view.add_system("No checkpoints recorded yet.")
                return
            cp_id = usable[-1].id
        mode: Literal["both", "chat", "code"] = selected_mode or "both"
        await self._execute_rewind(cp_id, mode)

    async def _execute_rewind(self, cp_id: str, mode: Literal["both", "chat", "code"]) -> None:
        view = self._main_transcript()
        if self._main_busy or self._compact_busy:
            # Defensive re-check: the modal callback runs after dismiss; a run
            # must never be rolled back mid-flight even if the gate was bypassed.
            # Distinguish the cause like action_rewind_modal (Esc only interrupts
            # a main run, not compaction).
            if self._main_busy:
                self.notify(
                    "Main task running — rewind is blocked (Esc to interrupt).",
                    severity="warning",
                    markup=False,
                )
            else:
                self.notify(
                    "Compaction in progress — rewind is blocked.",
                    severity="warning",
                    markup=False,
                )
            return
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
        # One-shot rewind (issue #55): no addressable undo point is produced, so
        # there is no "Undo with" line (pre_rewind_checkpoint is always None).
        # Re-render first: remove_children would wipe a confirmation line added earlier.
        await view.remove_children()
        self._replay_history()
        view.add_system(summary)
        self._refresh_footer()

    # --- /btw side session (independent worker group, spec §9.5) ---

    def action_btw(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return  # a modal owns the interaction; no drawer behind it
        drawer = self._btw_drawer()
        if drawer is not None:
            if self._btw_closing:
                # Mirror _open_btw's guard: focusing the dying input mid-removal
                # would let a typed question be swallowed without feedback.
                self.notify(
                    "The /btw drawer is closing — retry Ctrl+B.",
                    severity="warning",
                    markup=False,
                )
                return
            self._hide_main_completer()
            drawer.focus_input()
            return
        self.call_later(self._open_btw, None)

    def action_rewind_modal(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        if self._main_busy or self._compact_busy:
            if self._main_busy:
                self.notify(
                    "Main task running — rewind is blocked (Esc to interrupt).",
                    severity="warning",
                    markup=False,
                )
            else:
                self.notify(
                    "Compaction in progress — rewind is blocked.",
                    severity="warning",
                    markup=False,
                )
            return
        self._open_rewind_modal()

    def _open_rewind_modal(self) -> None:
        view = self._main_transcript()
        try:
            records = self.runtime.list_checkpoints()
        except (LingAgentError, ValueError, OSError) as exc:
            view.add_system(f"[rewind error] {type(exc).__name__}: {exc}", error=True)
            return
        if not records:
            view.add_system("No checkpoints recorded yet.")
            return
        self.push_screen(RewindModal(records), callback=self._on_rewind_modal_result)

    async def _on_rewind_modal_result(self, result: tuple[str, str] | None) -> None:
        if result is None:
            return
        cp_id, mode = result
        await self._execute_rewind(cp_id, cast(Literal["both", "chat", "code"], mode))

    def _open_fork_modal(self) -> None:
        view = self._main_transcript()
        try:
            items = read_transcript_items(self.runtime.session_dir)
        except (LingAgentError, OSError, ValueError) as exc:
            view.add_system(f"[fork error] transcript unreadable: {exc}", error=True)
            return
        if not items:
            # CLI parity: an empty history has nothing to fork (boundaries always
            # contain 0, so checking them would offer a meaningless empty fork).
            view.add_system("No conversation history available to fork.")
            return
        boundaries = find_safe_turn_boundaries(items)
        self.push_screen(ForkModal(items, boundaries), callback=self._on_fork_modal_result)

    async def _on_fork_modal_result(self, result: tuple[int, str] | None) -> None:
        if result is None:
            return
        cut_idx, target = result
        await self._execute_fork(cut_idx, target)

    def _btw_drawer(self) -> BtwDrawer | None:
        drawers = self.query(BtwDrawer)
        return drawers.first() if drawers else None

    async def _open_btw(self, question: str | None) -> None:
        # The popup must not linger over the drawer's own input area.
        self._hide_main_completer()
        drawer = self._btw_drawer()
        if drawer is not None:
            if self._btw_closing:
                # The drawer is mid-removal: focusing its dying input and submitting
                # would silently drop the question (_submit_btw_question guards on
                # _btw_closing). Surface it instead of swallowing; reopening now
                # would race the removal and duplicate the drawer id.
                if question:
                    self.notify(
                        "The /btw drawer is closing — question not submitted. Retry /btw.",
                        severity="warning",
                        markup=False,
                    )
                return
            drawer.focus_input()
            if question:
                self._submit_btw_question(question)
            return
        if self._btw_mounting:
            # Defensive: the pump serializes opens and mount() inserts into the
            # DOM before yielding (verified on 8.2.8), so this is unreachable
            # today; kept as cheap insurance against reentrant direct calls.
            return
        self._btw_mounting = True
        self._btw_closing = False
        self._btw_generation += 1
        self._btw_pending_question = question
        try:
            await self.mount(BtwDrawer(id="btw-drawer"))
        finally:
            self._btw_mounting = False
        drawer = self._btw_drawer()
        if drawer is None:
            return  # removed while mounting (e.g. shutdown began)
        drawer.focus_input()
        # open_btw reads the transcript from disk; keep it off the UI thread.
        done = threading.Event()
        with self._worker_lock:
            self._worker_events.add(done)
        self._open_btw_worker(done, self._btw_generation)

    def _submit_btw_question(self, question: str) -> None:
        if self._btw_closing:
            return  # a queued submit must not start an ask on the dying session
        if self._btw_session is None:
            # Still opening: queue the question; BtwOpened starts it.
            self._btw_pending_question = question
            return
        if self._btw_busy:
            self.notify(
                "Side question running — press Esc to interrupt.",
                severity="warning",
                markup=False,
            )
            return
        self._start_btw_ask(question)

    def _start_btw_ask(self, question: str) -> None:
        session = self._btw_session
        drawer = self._btw_drawer()
        if session is None or drawer is None:
            return
        views = drawer.query(TranscriptView)
        if not views:
            return  # drawer mid-removal
        self._btw_busy = True
        self._btw_cancel = threading.Event()
        view = views.first()
        view.resume_follow()
        view.add_user(question)
        self._refresh_btw_status()
        done = threading.Event()
        with self._worker_lock:
            self._worker_events.add(done)
        self._btw_ask_done = done
        self._btw_ask_worker(session, question, self._btw_cancel, done, self._btw_generation)

    @work(thread=True)
    def _open_btw_worker(self, done: threading.Event, generation: int) -> None:
        def on_event(event: AgentEvent) -> None:
            # Called from the side-session worker thread; post_message is the one
            # thread-safe UI entry. The generation is captured at schedule time,
            # not read live: a replaced drawer must not adopt this session's events.
            self.post_message(BtwEventMessage(event, generation))

        try:
            session = self.runtime.open_btw(on_event=on_event)
            # If the pump is gone (fatal shutdown), post_message returns False
            # and nobody will ever adopt the session: release it here.
            if self._shutting_down or not self.post_message(BtwOpened(session, generation)):
                self._close_stale_session(session)
        except Exception as exc:
            self.post_message(BtwOpenFailed(exc, generation))
        finally:
            done.set()
            with self._worker_lock:
                self._worker_events.discard(done)

    @work(thread=True)
    def _btw_ask_worker(
        self,
        session: BtwSession,
        question: str,
        cancel: threading.Event,
        done: threading.Event,
        generation: int,
    ) -> None:
        try:
            result = session.ask(question, cancel=cancel)
            self.post_message(BtwAskFinished(result, generation))
        except Exception as exc:
            self.post_message(BtwAskFinished(None, generation, exc))
        finally:
            done.set()
            with self._worker_lock:
                self._worker_events.discard(done)

    @work(thread=True)
    def _btw_close_worker(
        self,
        session: BtwSession,
        ask_done: threading.Event | None,
        done: threading.Event,
        generation: int,
    ) -> None:
        try:
            try:
                # Wait for the ask worker BEFORE closing the session's temp dir;
                # bounded so a stuck provider call cannot hang cleanup forever.
                if ask_done is not None and not ask_done.wait(
                    self.config.timeout_s + _BTW_CLOSE_TIMEOUT_PAD_S
                ):
                    sys.stderr.write(
                        "[tui] warning: /btw worker did not finish before close; continuing.\n"
                    )
                session.close()
            except Exception as exc:
                sys.stderr.write(f"[tui] warning: /btw cleanup failed: {exc}\n")
            self.post_message(BtwClosed(generation))
        finally:
            done.set()
            with self._worker_lock:
                self._worker_events.discard(done)

    def _close_stale_session(self, session: BtwSession) -> None:
        # Release a session that was never adopted (or already closed). Wrapped
        # like the closer worker's cleanup: a temp-dir failure must not be fatal.
        try:
            session.close()
        except Exception as exc:
            sys.stderr.write(f"[tui] warning: /btw cleanup failed: {exc}\n")

    def on_btw_opened(self, message: BtwOpened) -> None:
        if message.generation != self._btw_generation:
            # A replaced open-cycle: this session was never adopted (or already
            # closed); release its temp dir and leave the current drawer alone.
            self._close_stale_session(message.session)
            return
        if self._shutting_down:
            self._close_stale_session(message.session)
            return
        drawer = self._btw_drawer()
        if drawer is None or self._btw_closing:
            # The drawer was closed while open_btw was in flight; no ask worker
            # exists yet, so closing here is safe and immediate.
            self._close_stale_session(message.session)
            return
        views = drawer.query(TranscriptView)
        if not views:
            # Drawer mid-removal: nothing to render into; release the session.
            self._close_stale_session(message.session)
            return
        self._btw_session = message.session
        view = views.first()
        view.add_system(
            f"Snapshot: {message.session.snapshot_length} messages · read-only tools · "
            "main session untouched"
        )
        self._refresh_btw_status()
        question = self._btw_pending_question
        self._btw_pending_question = None
        if question:
            self._start_btw_ask(question)

    async def on_btw_open_failed(self, message: BtwOpenFailed) -> None:
        if message.generation != self._btw_generation:
            return  # stale failure from a replaced open-cycle
        if self._shutting_down:
            return
        self._main_transcript().add_system(
            f"[btw error] {type(message.error).__name__}: {message.error}", error=True
        )
        await self._remove_btw_drawer()

    def on_btw_ask_finished(self, message: BtwAskFinished) -> None:
        if message.generation != self._btw_generation:
            # Late outcome from a closed/replaced session: its closer worker owns
            # the cancel/wait/close sequence; never touch the current state.
            return
        if self._shutting_down:
            return
        self._btw_busy = False
        self._btw_cancel = None
        self._btw_ask_done = None
        drawer = self._btw_drawer()
        if drawer is None:
            return
        views = drawer.query(TranscriptView)
        if not views:
            return  # drawer mid-removal
        view = views.first()
        if message.error is not None:
            view.add_system(
                f"[btw error] {type(message.error).__name__}: {message.error}", error=True
            )
        else:
            result = message.result
            if result is not None and result.status == "cancelled":
                view.add_system("[cancelled]")
            elif result is not None and result.status == "max_turns":
                view.add_system(f"[stopped: reached max_turns ({result.turns})]")
        self._refresh_btw_status()

    def on_btw_submitted(self, message: BtwSubmitted) -> None:
        if self._shutting_down:
            return
        if message.drawer is None or message.drawer is not self._btw_drawer():
            return  # submit queued by a removed/replaced drawer: never act on the new cycle
        text = message.text
        if text.startswith("/"):
            # Slash input in the drawer is a local command, never a model
            # question (parity with the CLI btw> sub-REPL).
            self._handle_btw_command(text)
            return
        self._submit_btw_question(text)

    def _handle_btw_command(self, text: str) -> None:
        drawer = self._btw_drawer()
        if drawer is None:
            return
        cmd = text.split(None, 1)[0].lower()
        if cmd in ("/back", "/done", "/exit", "/quit"):
            # These return to the main session (close the drawer), not quit the app.
            self.call_later(self._close_btw)
            return
        views = drawer.query(TranscriptView)
        if not views:
            return
        view = views.first()
        if cmd == "/help":
            view.add_system(_BTW_HELP_TEXT)
        elif cmd == "/status":
            session = self._btw_session
            if session is not None:
                usage = session.total_usage
                view.add_system(
                    f"btw questions={session.question_count} | "
                    f"snapshot_messages={session.snapshot_length} | "
                    f"in {usage.prompt_tokens} / out {usage.completion_tokens} / "
                    f"cached {usage.cached_tokens}"
                )
            else:
                view.add_system("btw session is still opening…")
        else:
            view.add_system(f"Unknown btw command: {cmd}. Type /help or /back.", error=True)

    def on_btw_closed(self, message: BtwClosed) -> None:
        if message.generation == self._btw_generation:
            self._btw_closing = False

    async def on_button_pressed(self, message: Button.Pressed) -> None:
        if message.button.id == "btw-close":
            await self._close_btw()

    async def _close_btw(self) -> None:
        drawer = self._btw_drawer()
        if drawer is None or self._btw_closing:
            return
        self._btw_closing = True
        if self._btw_cancel is not None:
            self._btw_cancel.set()
        # Snapshot AND invalidate synchronously before the await: while
        # drawer.remove() suspends, the pump may deliver a queued submit or a
        # reopen. Clearing state only after the await let a ghost ask start on
        # the dying session (closer would not wait for it) and let a fast reopen
        # have its fresh state wiped by the resuming close.
        session = self._btw_session
        ask_done = self._btw_ask_done
        self._btw_generation += 1
        gen = self._btw_generation
        self._btw_session = None
        self._btw_busy = False
        self._btw_cancel = None
        self._btw_ask_done = None
        self._btw_pending_question = None
        self._reset_btw_render_state()
        await drawer.remove()
        # Never overwrite runtime state after the await: a reopen may already
        # own it. Only restore focus when no new drawer took over.
        if not self._shutting_down and self._btw_drawer() is None:
            self.query_one("#composer", Composer).focus()
        if session is None:
            # open_btw still in flight: its BtwOpened is now stale (generation
            # bumped) and closes the session itself.
            self._btw_closing = False
            return
        done = threading.Event()
        with self._worker_lock:
            self._worker_events.add(done)
        self._btw_close_worker(session, ask_done, done, gen)

    async def _remove_btw_drawer(self) -> None:
        drawer = self._btw_drawer()
        if drawer is None:
            return
        gen = self._btw_generation
        await drawer.remove()
        # A queued reopen during the await may already own the fresh render state
        # and a new drawer: do not clobber it (same post-await guard as _close_btw).
        if self._btw_generation != gen or self._btw_drawer() is not None:
            return
        self._reset_btw_render_state()
        self._btw_closing = False
        if not self._shutting_down:
            self.query_one("#composer", Composer).focus()

    def _reset_btw_render_state(self) -> None:
        self._btw_turn = 0
        self._btw_turn_md = None
        self._btw_turn_think = None
        self._btw_turn_text = ""
        self._btw_think_text = ""
        self._btw_toolcards.clear()
        self._btw_tool_started.clear()

    def _refresh_btw_status(self) -> None:
        drawer = self._btw_drawer()
        session = self._btw_session
        if drawer is None or session is None:
            return
        drawer.set_status(
            questions=session.question_count,
            snapshot_length=session.snapshot_length,
            usage=session.total_usage,
            busy=self._btw_busy,
        )

    def _btw_event_stale(self, message: BtwEventMessage) -> bool:
        # Re-check after every await: a forced flush or Markdown update can
        # suspend while the drawer is closed/reopened, invalidating this event.
        return (
            message.generation != self._btw_generation
            or self._shutting_down
            or self._btw_drawer() is None
        )

    async def on_btw_event_message(self, message: BtwEventMessage) -> None:
        if message.generation != self._btw_generation:
            return  # stale event from a closed/replaced session
        if self._shutting_down:
            return
        drawer = self._btw_drawer()
        if drawer is None:
            return
        event = message.event
        kind = event.type
        data = event.data
        views = drawer.query(TranscriptView)
        if not views:
            return  # drawer mid-removal: queued events must not touch pruned children
        view = views.first()
        if kind == "run_start":
            self._refresh_btw_status()
        elif kind == "turn_start":
            await self._flush_buffers(force=True)
            if self._btw_event_stale(message):
                return
            self._btw_turn = event.turn if event.turn is not None else self._btw_turn + 1
            self._btw_turn_md = None
            self._btw_turn_think = None
            self._btw_turn_text = ""
            self._btw_think_text = ""
        elif kind == "llm_delta":
            delta_kind = data.get("kind")
            text = data.get("text") or ""
            if delta_kind == "text" and text:
                if self._btw_turn_md is None:
                    self._btw_turn_md = view.new_assistant()
                self._btw_turn_text += text
            elif delta_kind == "thinking" and text:
                if self._btw_turn_think is None:
                    self._btw_turn_think = view.new_thinking(expanded=self._thinking_expanded)
                self._btw_think_text += text
        elif kind == "llm_response":
            content = data.get("content")
            if self._btw_turn_md is None and isinstance(content, str) and content.strip():
                self._btw_turn_md = view.new_assistant()
                self._btw_turn_text = content
                await self._btw_turn_md.set_text(content)
                if self._btw_event_stale(message):
                    return
            self._refresh_btw_status()
        elif kind == "tool_start":
            await self._flush_buffers(force=True)
            if self._btw_event_stale(message):
                return
            key = (self._btw_turn, str(data.get("id")))
            self._btw_toolcards[key] = view.new_toolcard(
                str(data.get("id")), str(data.get("name")), data.get("args")
            )
            self._btw_tool_started[key] = time.monotonic()
        elif kind == "tool_end":
            key = (self._btw_turn, str(data.get("id")))
            card = self._btw_toolcards.get(key)
            if card is not None:
                started = self._btw_tool_started.pop(key, None)
                elapsed = time.monotonic() - started if started is not None else 0.0
                card.mark_done(
                    is_error=bool(data.get("is_error")),
                    cancelled=bool(data.get("cancelled")),
                    elapsed_s=elapsed,
                    content_len=int(data.get("content_len", 0)),
                    output_file=data.get("output_file"),
                )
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
            self._refresh_btw_status()
        elif kind == "compaction_superseded":
            view.add_system("[compaction superseded by concurrent external edits]")
            self._refresh_btw_status()
        elif kind == "error":
            view.add_system(f"[error] {data.get('error')}", error=True)
        elif kind == "run_end":
            await self._flush_buffers(force=True)
            if self._btw_event_stale(message):
                return
            self._refresh_btw_status()

    # --- resume replay & warnings ---

    def _replay_history(self) -> None:
        view = self._main_transcript()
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
        self._main_transcript().add_system(f"[trace] {message.text}")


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
