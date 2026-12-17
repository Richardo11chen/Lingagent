"""Side panels: the concurrent /btw drawer with its own transcript and input."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Static

from lingagent.core.types import Usage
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
