"""TUI widgets: header/footer chrome, transcript blocks, and the input composer."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from textual import events
from textual.await_complete import AwaitComplete
from textual.binding import Binding, NoBinding
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static, TextArea

from lingagent.core.types import Usage
from lingagent.tui.messages import Submitted

if TYPE_CHECKING:
    from lingagent.tui.panels import SlashCompleter

_WORKDIR_DISPLAY_LIMIT = 40
_ARGS_SUMMARY_LIMIT = 60


class HeaderBar(Static):
    """Single-line identity and state badge: profile · provider:model · workdir."""

    def __init__(self, **kwargs: Any) -> None:
        # markup=False: identity/workdir/badge are uncontrolled text, not Rich markup.
        super().__init__("", markup=False, **kwargs)

    def set_state(self, *, profile: str, provider_model: str, workdir: str, badge: str) -> None:
        # Left-truncate long workdirs so the tail (the distinguishing part) survives.
        shown = workdir if len(workdir) <= _WORKDIR_DISPLAY_LIMIT else "…" + workdir[-39:]
        self.update(f"{profile} · {provider_model} · {shown}  [{badge}]")


class FooterStatus(Static):
    """Context watermark, cumulative token usage, and key hints."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", markup=False, **kwargs)

    def set_usage(
        self, *, last_prompt_tokens: int, context_window: int | None, usage: Usage
    ) -> None:
        if context_window:
            pct = round(100 * last_prompt_tokens / context_window)
            level = f"{last_prompt_tokens}/{context_window} ({pct}%)"
            self.set_class(pct > 75, "warning")
        else:
            level = f"{last_prompt_tokens}/—"
            self.set_class(False, "warning")
        self.update(
            f"{level} · in {usage.prompt_tokens} / out {usage.completion_tokens} / "
            f"cached {usage.cached_tokens} · Enter send · Ctrl+J newline · "
            "Esc interrupt · Ctrl+Q quit"
        )


class ThinkingBlock(Static):
    """Collapsible thinking text; collapsed by default, Ctrl+T toggles the fleet."""

    def __init__(self, *, expanded: bool = False) -> None:
        super().__init__("", classes="thinking-block", markup=False)
        self._text = ""
        self._expanded = expanded
        self._redraw()

    @property
    def current_text(self) -> str:
        return self._text

    @property
    def expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self._redraw()

    def set_text(self, text: str) -> None:
        self._text = text
        self._redraw()

    def _redraw(self) -> None:
        if self._expanded:
            self.update(f"💭 Thinking\n{self._text}")
        else:
            self.update(f"💭 Thinking ({len(self._text)} chars) — Ctrl+T to expand")


class AssistantMarkdown(Markdown):
    """Streaming assistant body; the app owns buffering and throttled updates."""

    def __init__(self) -> None:
        super().__init__("")
        self._text = ""

    @property
    def current_text(self) -> str:
        return self._text

    def set_text(self, text: str) -> AwaitComplete:
        self._text = text
        return self.update(text)


class ToolCard(Static):
    """One tool call: summary title plus expandable args JSON and output path."""

    def __init__(self, tool_id: str, name: str, args: object) -> None:
        super().__init__("", classes="tool-card", markup=False)
        self.tool_id = tool_id
        self._name = name
        self._args_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        self._expanded = False
        self._status = "running"
        self._detail = ""
        self._meta = "running"
        self._redraw()

    def _args_summary(self) -> str:
        compact = " ".join(self._args_text.split())
        if len(compact) > _ARGS_SUMMARY_LIMIT:
            return compact[: _ARGS_SUMMARY_LIMIT - 3] + "..."
        return compact

    def mark_done(
        self,
        *,
        is_error: bool,
        cancelled: bool,
        elapsed_s: float,
        content_len: int,
        output_file: str | None,
    ) -> None:
        self._status = "cancelled" if cancelled else ("error" if is_error else "ok")
        try:
            pretty = json.dumps(json.loads(self._args_text), ensure_ascii=False, indent=2)
        except ValueError:
            pretty = self._args_text
        self._detail = pretty
        if output_file:
            self._detail += f"\noutput_file: {output_file}"
        self._meta = f"{self._status} · {elapsed_s:.1f}s · {content_len} chars"
        self._redraw()

    def mark_interrupted(self) -> None:
        self._status = "interrupted"
        self._meta = "interrupted (no tool result recorded)"
        self._redraw()

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._redraw()

    def on_click(self) -> None:
        self.toggle()

    def _redraw(self) -> None:
        title = f"⚙ {self._name}({self._args_summary()}) — {self._meta}"
        if self._expanded and self._detail:
            self.update(f"{title}\n{self._detail}")
        else:
            self.update(title)


class Composer(TextArea):
    """Multi-line input: Enter submits, Ctrl+J always inserts a newline,
    Shift+Enter is a best-effort newline where the terminal reports it."""

    BINDINGS = [
        Binding("ctrl+j", "newline", "Newline", show=False, priority=True),
        Binding("shift+enter", "newline", "Newline", show=False, priority=True),
        Binding("up", "history_prev", show=False),
        Binding("down", "history_next", show=False),
    ]
    # Enter is handled in _on_key (the widget pump), not a priority binding: a
    # priority Enter runs in the App pump ahead of the widget-pump inserts and
    # navigation, so a same-terminal-batch down+enter or char+enter would
    # complete against a stale highlight/text. Keeping Enter in _on_key orders
    # it with those edits; handling it before super() also overrides TextArea's
    # enter-as-newline without needing priority.

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", soft_wrap=True, **kwargs)
        self._history: list[str] = []
        self._hist_idx = 0
        self._completer: SlashCompleter | None = None

    def set_completer(self, completer: SlashCompleter | None) -> None:
        self._completer = completer

    @property
    def completer_active(self) -> bool:
        return self._completer is not None and self._completer.active

    def hide_completer(self) -> None:
        if self._completer is not None:
            self._completer.hide()

    def action_submit(self) -> None:
        text = self.text.strip()
        if not text:
            return
        self._history.append(text)
        self._hist_idx = len(self._history)
        self.post_message(Submitted(text))
        self.clear()

    async def _on_key(self, event: events.Key) -> None:
        completer = self._completer
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            if completer is not None and completer.active:
                completer.accept_selected()
            else:
                self.action_submit()
            return
        if (
            completer is not None
            and completer.active
            and event.key in ("up", "down", "tab", "escape")
        ):
            event.stop()
            event.prevent_default()
            if event.key == "tab":
                completer.accept_selected()
            elif event.key == "escape":
                # Widget-pump dismissal: ordered with same-batch keystrokes, so
                # a char+Esc batch closes the popup instead of racing it.
                completer.dismiss()
            else:
                completer.move(-1 if event.key == "up" else 1)
            return
        if completer is not None and completer.active:
            # Delete/edit keys (backspace/delete/ctrl+w/...) are TextArea bindings
            # that otherwise run in the App pump AFTER a same-batch Enter, so Enter
            # would accept stale pre-delete candidates. Run the bound action here
            # in the widget pump, ordered with Enter, and re-sync only on an actual
            # text change (cursor-move bindings must not reset the highlight).
            try:
                bindings = self._bindings.get_bindings_for_key(event.key)
            except NoBinding:
                bindings = []
            if bindings:
                event.stop()
                event.prevent_default()
                before = self.text
                await self.run_action(bindings[0].action)
                if self.text != before:
                    completer.sync(self.text)
                return
        before = self.text
        await super()._on_key(event)
        if completer is not None and self.text != before:
            # Sync synchronously after an actual edit so a same-batch Enter sees
            # the fresh candidates; skip non-edit keys so they do not rebuild the
            # list and reset the user's highlight. The async Changed handler covers
            # the remaining edit paths (history load, clear).
            completer.sync(self.text)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        # Changed fires on every edit path (typing, deletes, load_text, clear),
        # unlike the non-reactive text property — keeps the popup in sync for
        # edits that do not pass through _on_key's insert branch.
        if self._completer is not None:
            self._completer.sync(self.text)

    def _on_blur(self, event: events.Blur) -> None:
        # Focus leaving the composer (e.g. to the /btw drawer) must not leave a
        # stale popup floating over the drawer or stealing the drawer's Esc.
        self.hide_completer()

    def action_newline(self) -> None:
        self.insert("\n")

    def action_history_prev(self) -> None:
        if self.cursor_location[0] == 0 and self._history and self._hist_idx > 0:
            self._hist_idx -= 1
            self.load_text(self._history[self._hist_idx])
        else:
            self.action_cursor_up()

    def action_history_next(self) -> None:
        last_row = self.document.line_count - 1
        if self.cursor_location[0] == last_row and self._hist_idx < len(self._history):
            self._hist_idx += 1
            if self._hist_idx < len(self._history):
                self.load_text(self._history[self._hist_idx])
            else:
                self.clear()
        else:
            self.action_cursor_down()


class TranscriptView(VerticalScroll):
    """Scrolling conversation log with bottom-follow that pauses on scroll-up."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._follow = True
        self._scroll_pending = False
        self._scroll_mark = 0.0

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        self._follow = new_value >= self.max_scroll_y - 1

    def resume_follow(self) -> None:
        self._follow = True
        # Invalidate any pending follow scroll: its stale position mark would
        # otherwise abort this fresh follow after the user had scrolled up.
        self._scroll_pending = False
        self._after_content()

    def _after_content(self) -> None:
        # Coalesce follow-scrolls into one per refresh: queued scroll_end
        # animations would otherwise pile up and fire at unpredictable times.
        if self._follow and not self._scroll_pending:
            self._scroll_pending = True
            self._scroll_mark = self.scroll_offset.y
            self.call_after_refresh(self._do_follow_scroll)

    def _do_follow_scroll(self) -> None:
        self._scroll_pending = False
        if not self._follow:
            return
        if self.scroll_offset.y < self._scroll_mark - 1:
            # The user scrolled up while this scroll was pending; the reactive
            # watch may not have processed yet, so honor the position directly.
            self._follow = False
            return
        self.scroll_end(duration=0, immediate=True)

    def add_user(self, text: str) -> Static:
        line = Static(f"You: {text}", classes="user-line", markup=False)
        self.mount(line)
        self._after_content()
        return line

    def add_system(self, text: str, *, error: bool = False) -> Static:
        line = Static(text, classes="error-line" if error else "system-line", markup=False)
        self.mount(line)
        self._after_content()
        return line

    def new_assistant(self) -> AssistantMarkdown:
        block = AssistantMarkdown()
        self.mount(block)
        self._after_content()
        return block

    def new_thinking(self, *, expanded: bool) -> ThinkingBlock:
        block = ThinkingBlock(expanded=expanded)
        self.mount(block)
        self._after_content()
        return block

    def new_toolcard(self, tool_id: str, name: str, args: object) -> ToolCard:
        card = ToolCard(tool_id, name, args)
        self.mount(card)
        self._after_content()
        return card

    def render_history(self, items: list[dict[str, Any]], *, cap: int = 100) -> None:
        """Replay persisted transcript items, pairing tool calls with results."""
        omitted = max(0, len(items) - cap)
        if omitted:
            self.add_system(f"… {omitted} earlier messages omitted (showing last {cap})")
        cards: dict[str, ToolCard] = {}
        for item in items[-cap:] if cap else items:
            role = item.get("role")
            if role == "user":
                self.add_user(str(item.get("content") or ""))
            elif role == "assistant":
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    self.new_assistant().set_text(content)
                for tc in item.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    # The transcript validator tolerates a non-dict `function`
                    # (ToolCall.from_dict treats it as {}), so guard the shape here
                    # instead of assuming upstream strictness.
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        fn = {}
                    name = fn.get("name") or tc.get("name") or "?"
                    tc_id = str(tc.get("id"))
                    # A repeated id with an earlier unpaired card: retire the old
                    # one so it does not linger in the running state forever.
                    previous = cards.get(tc_id)
                    if previous is not None:
                        previous.mark_interrupted()
                    card = self.new_toolcard(tc_id, str(name), fn.get("arguments", ""))
                    cards[tc_id] = card
            elif role == "tool":
                card = cards.pop(str(item.get("tool_call_id")), None)
                if card is not None:
                    content = str(item.get("content") or "")
                    card.mark_done(
                        is_error=False,
                        cancelled=False,
                        elapsed_s=0.0,
                        content_len=len(content),
                        output_file=None,
                    )
        for card in cards.values():
            card.mark_interrupted()
