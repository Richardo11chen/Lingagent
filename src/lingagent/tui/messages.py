"""Thread-safe Textual messages carrying core events and worker outcomes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.message import Message

from lingagent.core.types import AgentEvent, AgentRunResult
from lingagent.runtime import BtwSession

if TYPE_CHECKING:
    from lingagent.tui.panels import BtwDrawer


class EventMessage(Message):
    """One AgentEvent forwarded from a worker thread via the event bridge."""

    def __init__(self, event: AgentEvent) -> None:
        self.event = event
        super().__init__()


class TraceWarningMessage(Message):
    """Non-fatal trace warning surfaced as a system line."""

    def __init__(self, text: str) -> None:
        self.text = text
        super().__init__()


class RunFinished(Message):
    """Main-run worker outcome: a result, or an exception escaped as text."""

    def __init__(self, result: AgentRunResult | None, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        super().__init__()


class CompactFinished(Message):
    """Manual /compact worker outcome."""

    def __init__(self, summary: str | None, error: BaseException | None = None) -> None:
        self.summary = summary
        self.error = error
        super().__init__()


class Submitted(Message):
    """Composer submit: a prompt line or a slash command."""

    def __init__(self, text: str) -> None:
        self.text = text
        super().__init__()


class BtwSubmitted(Message):
    """Drawer composer submit: a side question, never a main-session prompt.

    Carries the originating drawer so the app can drop submits queued by a
    removed/replaced drawer (identity check against the currently mounted one).
    """

    def __init__(self, text: str, drawer: BtwDrawer | None) -> None:
        self.text = text
        self.drawer = drawer
        super().__init__()


class BtwEventMessage(Message):
    """One AgentEvent from the isolated /btw agent, routed to the drawer only.

    `generation` identifies the drawer open-cycle that produced it; late messages
    from a closed/replaced session must not touch the current drawer's state.
    """

    def __init__(self, event: AgentEvent, generation: int) -> None:
        self.event = event
        self.generation = generation
        super().__init__()


class BtwOpened(Message):
    """open_btw worker succeeded; carries the isolated side session."""

    def __init__(self, session: BtwSession, generation: int) -> None:
        self.session = session
        self.generation = generation
        super().__init__()


class BtwOpenFailed(Message):
    """open_btw worker failed (e.g. corrupt transcript); the drawer must close."""

    def __init__(self, error: BaseException, generation: int) -> None:
        self.error = error
        self.generation = generation
        super().__init__()


class BtwAskFinished(Message):
    """Side-question worker outcome: a result, or an exception escaped as text."""

    def __init__(
        self, result: AgentRunResult | None, generation: int, error: BaseException | None = None
    ) -> None:
        self.result = result
        self.generation = generation
        self.error = error
        super().__init__()


class BtwClosed(Message):
    """Closer worker finished: the session was closed after the ask worker exited."""

    def __init__(self, generation: int) -> None:
        self.generation = generation
        super().__init__()
