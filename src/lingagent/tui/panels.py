"""Side panels: the concurrent /btw drawer and the rewind/fork modal pickers."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, RadioButton, RadioSet, Static
from textual.widgets.option_list import Option

from lingagent.context.checkpoint import CheckpointRecord
from lingagent.core.types import Usage
from lingagent.runtime import summarize_fork_boundary
from lingagent.tui.messages import BtwSubmitted
from lingagent.tui.widgets import Composer, TranscriptView


class BtwComposer(Composer):
    """Drawer input: Enter posts BtwSubmitted so the main session is never touched."""

    def action_submit(self) -> None:
        text = self.text.strip()
        if not text:
            return
        self._history.append(text)
        self._hist_idx = len(self._history)
        # Carry the owning drawer: a submit queued across drawer removal/rebuild
        # must not act on the new cycle (the app checks drawer identity).
        drawer = next((a for a in self.ancestors if isinstance(a, BtwDrawer)), None)
        self.post_message(BtwSubmitted(text, drawer))
        self.clear()


class BtwDrawer(Vertical):
    """Docked read-only side-session view: status line, transcript, and input."""

    def compose(self) -> ComposeResult:
        with Horizontal(id="btw-head"):
            yield Static("/btw · read-only", id="btw-title", markup=False)
            yield Button("✕", id="btw-close")
        yield Static("opening…", id="btw-status", markup=False)
        yield TranscriptView(id="btw-transcript")
        yield BtwComposer(id="btw-composer")

    def set_status(self, *, questions: int, snapshot_length: int, usage: Usage, busy: bool) -> None:
        state = "asking…" if busy else "idle"
        # Defensive query: status refreshes can race drawer removal pruning.
        statuses = [w for w in self.query(Static) if w.id == "btw-status"]
        if statuses:
            statuses[0].update(
                f"{state} · questions {questions} · snapshot {snapshot_length} msgs · "
                f"in {usage.prompt_tokens} / out {usage.completion_tokens} / "
                f"cached {usage.cached_tokens}"
            )

    def focus_input(self) -> None:
        composers = self.query(BtwComposer)
        if composers:
            composers.first().focus()


class RewindModal(ModalScreen[tuple[str, str] | None]):
    """Checkpoint picker: list plus Both/Chat only/Code only; dismisses (id, mode)."""

    # No priority enter binding: it would override the Cancel button's own
    # enter→press, intercept RadioSet toggles, and race widget pumps on fast
    # key batches. Enter confirms via native OptionList.OptionSelected instead.
    # The escape binding is shadowed by the App's priority delegation (same
    # dismiss(None) effect); kept for standalone use of this screen.
    BINDINGS = [Binding("escape", "cancel", show=False)]

    def __init__(self, records: list[CheckpointRecord]) -> None:
        super().__init__()
        self._records = records

    def compose(self) -> ComposeResult:
        with Vertical(id="rewind-dialog"):
            yield Static("Rewind to checkpoint", id="rewind-title", markup=False)
            yield OptionList(
                *[Option(self._record_line(rec), id=rec.id) for rec in self._records],
                id="rewind-list",
                markup=False,
            )
            with RadioSet(id="rewind-mode"):
                yield RadioButton("Both", value=True, id="rewind-both")
                yield RadioButton("Chat only", id="rewind-chat")
                yield RadioButton("Code only", id="rewind-code")
            with Horizontal(id="rewind-buttons"):
                yield Button("Rewind", variant="primary", id="rewind-confirm")
                yield Button("Cancel", id="rewind-cancel")

    @staticmethod
    def _record_line(rec: CheckpointRecord) -> str:
        scope = "code+chat" if rec.workspace_tree is not None else "chat-only"
        marker = " [pre-rewind]" if rec.is_pre_rewind else ""
        return (
            f"{rec.id} · {rec.created_at} · {scope} · {rec.message_count} msgs · "
            f"{rec.label}{marker}"
        )

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()
        self._sync_code_radio()

    def _selected_record(self) -> CheckpointRecord | None:
        highlighted = self.query_one(OptionList).highlighted
        if highlighted is None or not (0 <= highlighted < len(self._records)):
            return None
        return self._records[highlighted]

    def _sync_code_radio(self) -> None:
        rec = self._selected_record()
        has_code = rec is not None and rec.workspace_tree is not None
        code = self.query_one("#rewind-code", RadioButton)
        code.disabled = not has_code
        if not has_code and code.value:
            # Never leave a disabled mode selected: fall back to Both.
            self.query_one("#rewind-both", RadioButton).value = True

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self._sync_code_radio()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        # Native enter-on-list semantics: select confirms that exact record,
        # immune to the cross-pump ordering races of a screen-wide priority key.
        self._confirm_index(event.option_index)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_confirm(self) -> None:
        highlighted = self.query_one(OptionList).highlighted
        if highlighted is not None:
            self._confirm_index(highlighted)

    def _confirm_index(self, idx: int) -> None:
        if not (0 <= idx < len(self._records)):
            return
        rec = self._records[idx]
        mode = "both"
        if self.query_one("#rewind-chat", RadioButton).value:
            mode = "chat"
        elif self.query_one("#rewind-code", RadioButton).value:
            # Hard clamp: the radio fallback is an async Changed message, so a
            # same-tick confirm may still see code.value=True on a chat-only
            # record. Never submit code without a snapshot.
            if rec.workspace_tree is not None:
                mode = "code"
        self.dismiss((rec.id, mode))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "rewind-confirm":
            self.action_confirm()
        elif event.button.id == "rewind-cancel":
            self.action_cancel()


class ForkModal(ModalScreen[tuple[int, str] | None]):
    """Safe-cut picker with optional target dir; dismisses (cut_index, target)."""

    # No priority enter binding (see RewindModal): enter confirms via native
    # OptionList.OptionSelected / Input.Submitted; buttons press natively.
    BINDINGS = [Binding("escape", "cancel", show=False)]

    def __init__(self, items: list[dict[str, Any]], boundaries: list[int]) -> None:
        super().__init__()
        self._items = items
        self._boundaries = boundaries

    def compose(self) -> ComposeResult:
        with Vertical(id="fork-dialog"):
            yield Static("Fork session at safe cut point", id="fork-title", markup=False)
            yield OptionList(
                *[
                    Option(f"{idx}: {summarize_fork_boundary(self._items, idx)}", id=str(idx))
                    for idx in self._boundaries
                ],
                id="fork-list",
                markup=False,
            )
            yield Input(placeholder="target directory (optional)", id="fork-target")
            with Horizontal(id="fork-buttons"):
                yield Button("Fork", variant="primary", id="fork-confirm")
                yield Button("Cancel", id="fork-cancel")

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self._confirm_index(event.option_index)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        highlighted = self.query_one(OptionList).highlighted
        if highlighted is not None:
            self._confirm_index(highlighted)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_confirm(self) -> None:
        highlighted = self.query_one(OptionList).highlighted
        if highlighted is not None:
            self._confirm_index(highlighted)

    def _confirm_index(self, idx: int) -> None:
        if not (0 <= idx < len(self._boundaries)):
            return
        target = self.query_one("#fork-target", Input).value
        self.dismiss((self._boundaries[idx], target))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "fork-confirm":
            self.action_confirm()
        elif event.button.id == "fork-cancel":
            self.action_cancel()
