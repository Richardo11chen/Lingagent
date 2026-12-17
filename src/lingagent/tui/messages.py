"""Thread-safe Textual messages carrying core events and worker outcomes."""

from __future__ import annotations

from textual.message import Message

from lingagent.core.types import AgentEvent, AgentRunResult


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
