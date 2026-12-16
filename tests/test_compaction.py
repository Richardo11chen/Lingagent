"""Offline unit and integration tests for lingagent.context.compaction."""

from __future__ import annotations

from collections.abc import Callable
import copy
import json
from pathlib import Path
import threading
from typing import Any

import pytest

from lingagent.context.compaction import (
    BatchThresholdStrategy,
    PassThroughStrategy,
    _select_split_index,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_text_tokens,
)
from lingagent.context.store import FileTranscriptStore, find_safe_turn_boundaries
from lingagent.core.agent import AgentLoop
from lingagent.core.io import PathPolicy, atomic_write_bytes, truncate_middle
from lingagent.core.protocols import ContextStrategy
from lingagent.core.protocols import ToolContext as CoreToolContext
from lingagent.core.types import (
    AgentEvent,
    ContextOverflowError,
    LLMResponse,
    Message,
    Profile,
    ProviderRequestError,
    StreamDelta,
    ToolResult,
    Usage,
)


class ScriptedProvider:
    def __init__(
        self,
        outcomes: list[LLMResponse | BaseException],
        *,
        on_call: Callable[[int], None] | None = None,
    ) -> None:
        self.name = "scripted"
        self._outcomes = list(outcomes)
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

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
        call_index = len(self.calls)
        self.calls.append(
            {
                "system": system,
                "messages": list(messages),
                "tools": list(tools),
                "cancel": cancel,
            }
        )
        if self._on_call is not None:
            self._on_call(call_index)
        if on_wire_request is not None:
            on_wire_request(
                {"system": system, "messages": [m.to_dict() for m in messages]},
                "messages",
            )
        if not self._outcomes:
            raise AssertionError("ScriptedProvider ran out of outcomes")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class DummyTools:
    def specs(self, enabled: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {"name": name, "description": name, "parameters": {"type": "object"}},
            }
            for name in enabled
        ]

    def dispatch(self, name: str, args: dict[str, Any], ctx: CoreToolContext) -> ToolResult:
        return ToolResult(content=f"{name}:{args}")


class DummyToolContext:
    def __init__(self, workdir: Path, output_dir: Path) -> None:
        self.workdir = workdir
        self.cancel: threading.Event | None = None
        self.api_key_env: str | None = None
        self.tool_output_max_chars = 40_000
        self._policy = PathPolicy.from_dirs(workdir, output_dir=output_dir)
        self._output_dir = output_dir
        self._counter = 0

    def check_read(self, raw_path: str | Path) -> Path:
        return self._policy.check_read(raw_path)

    def check_write(self, raw_path: str | Path) -> Path:
        return self._policy.check_write(raw_path)

    def next_output_path(self) -> Path:
        self._counter += 1
        return self._output_dir / f"tool-{self._counter}.log"

    def note_file_state(self, path: Path) -> None:
        pass

    def file_state_status(self, path: Path) -> Any:
        return "fresh"


class RecordingTrace:
    def __init__(self) -> None:
        self.edits: list[
            tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]
        ] = []
        self.events: list[AgentEvent] = []

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
        pass

    def on_response(self, response: LLMResponse) -> None:
        pass

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.edits.append((kind, before, after, meta))

    def on_event(self, event: AgentEvent) -> None:
        self.events.append(event)


def _asst_tc(
    call_id: str, name: str = "read_file", args: str = '{"path":"a.py"}'
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ],
    }


def _tool_msg(call_id: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _summary_response(
    body: str, *, prompt_tokens: int = 120, completion_tokens: int = 45
) -> LLMResponse:
    return LLMResponse(
        message=Message(role="assistant", content=body),
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cached_tokens=0,
        ),
        finish_reason="stop",
        model="fake-summary",
    )


def _assisted_profile() -> Profile:
    return Profile(
        name="assisted",
        prompt_name="assisted.md",
        enabled_tools=["read_file"],
        context_strategy="batch_threshold",
        expose_transcript_path=False,
    )


def _freehand_profile() -> Profile:
    return Profile(
        name="freehand",
        prompt_name="freehand.md",
        enabled_tools=["read_file"],
        context_strategy="pass_through",
        expose_transcript_path=True,
    )


# ---------------------------------------------------------------------------
# Protocol conformance & constructor validation
# ---------------------------------------------------------------------------


def test_protocol_conformance_and_constructor_validation() -> None:
    pt: ContextStrategy = PassThroughStrategy()
    bt: ContextStrategy = BatchThresholdStrategy()
    assert isinstance(pt, ContextStrategy)
    assert isinstance(bt, ContextStrategy)
    assert pt.name == "pass_through"
    assert bt.name == "batch_threshold"

    for bad_int in (True, False, 0, -1, 1.5):
        with pytest.raises(ValueError):
            PassThroughStrategy(keep_recent_tokens=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BatchThresholdStrategy(keep_recent_tokens=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            BatchThresholdStrategy(min_tool_chars=bad_int)  # type: ignore[arg-type]

    for bad_reserve in (True, -1, 2.5):
        with pytest.raises(ValueError):
            BatchThresholdStrategy(reserve_tokens=bad_reserve)  # type: ignore[arg-type]

    for bad_trigger in (True, 0.0, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            BatchThresholdStrategy(trigger_ratio=bad_trigger)  # type: ignore[arg-type]

    for bad_micro in (True, 0.0, -0.2, 0.85, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            BatchThresholdStrategy(trigger_ratio=0.80, micro_safe_ratio=bad_micro)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Offline token estimation & safe split
# ---------------------------------------------------------------------------


def test_token_estimation_ascii_cjk_and_tool_calls() -> None:
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("a") == 1
    assert estimate_text_tokens("abcdefgh") == 2
    assert estimate_text_tokens("你好世界") == 4
    assert estimate_text_tokens("hi中文") == 3

    msg_tokens = estimate_message_tokens(_asst_tc("call_1", "bash", '{"command":"pytest"}'))
    assert msg_tokens > 4
    assert (
        estimate_messages_tokens([{"role": "user", "content": "hello"}, _tool_msg("call_1", "ok")])
        > 8
    )


def test_safe_split_preserves_tool_pairs_and_unclosed_trailing_assistant_tool_calls() -> None:
    # Single atomic segment -> cannot split
    single_pair = [_asst_tc("c1"), _tool_msg("c1", "ok")]
    assert (
        _select_split_index(single_pair, keep_recent_tokens=1, context_window=None, force=True)
        is None
    )

    # Closed pair followed by unclosed trailing assistant(tool_calls):
    # find_safe_turn_boundaries returns [0, 1, 3] (omitting len=4).
    items = [
        {"role": "user", "content": "u1 " * 40},
        _asst_tc("c1"),
        _tool_msg("c1", "r1 " * 40),
        _asst_tc("c2_unclosed"),
    ]
    assert find_safe_turn_boundaries(items) == [0, 1, 3]

    cut_idx = _select_split_index(items, keep_recent_tokens=50, context_window=None, force=True)
    assert cut_idx is not None
    assert 0 < cut_idx < len(items)
    assert cut_idx in find_safe_turn_boundaries(items)
    # Trailing unclosed assistant(tool_calls) must stay intact in suffix.
    assert items[cut_idx:][-1] == items[-1]

    # When total <= keep_recent_tokens and force=True, still splits at last safe boundary.
    small_items = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        _asst_tc("c_open"),
    ]
    assert (
        _select_split_index(small_items, keep_recent_tokens=20_000, context_window=None, force=True)
        == 2
    )


# ---------------------------------------------------------------------------
# PassThroughStrategy
# ---------------------------------------------------------------------------


def test_pass_through_strategy_skips_auto_and_runs_forced_summary(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    strategy = PassThroughStrategy(output_dir=output_dir, keep_recent_tokens=20)
    provider = ScriptedProvider([_summary_response("## Goal\nKeep shipping\n")])
    items = [
        {"role": "user", "content": "Turn one details " * 15},
        {"role": "assistant", "content": "Turn one answer " * 15},
        {"role": "user", "content": "Latest question"},
    ]

    assert (
        strategy.maybe_compact(
            items,
            context_tokens=99_999,
            context_window=100_000,
            provider=provider,
            force=False,
        )
        is None
    )
    assert provider.calls == []

    res = strategy.maybe_compact(
        items,
        context_tokens=0,
        context_window=None,
        provider=provider,
        force=True,
        focus="   ",
    )
    assert res is not None
    assert res.kind == "summary"
    assert res.before_tokens == estimate_messages_tokens(items)
    assert res.after_tokens > 0
    assert res.archived_path is not None
    assert res.archived_path == output_dir / "compaction-0001.json"
    assert res.archived_path.is_file()
    assert provider.calls[0]["tools"] == []
    assert res.new_items[0]["role"] == "user"
    assert "<summary>" in res.new_items[0]["content"]
    assert res.new_items[-1] == items[-1]

    res_manual = strategy.maybe_compact(
        res.new_items
        + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "tail"}],
        context_tokens=500,
        context_window=None,
        provider=ScriptedProvider([_summary_response("<summary>\n## Goal\nFocused\n</summary>")]),
        force=True,
        focus="  auth refactor ",
    )
    assert res_manual is not None
    assert res_manual.kind == "manual"
    assert res_manual.archived_path == output_dir / "compaction-0002.json"


# ---------------------------------------------------------------------------
# BatchThresholdStrategy: thresholds, P1-1 regression, Step A & Step B
# ---------------------------------------------------------------------------


def test_batch_threshold_skips_when_window_none_or_below_threshold() -> None:
    strategy = BatchThresholdStrategy(trigger_ratio=0.80, reserve_tokens=1_000)
    provider = ScriptedProvider([])
    items = [
        {"role": "user", "content": "first " * 20},
        {"role": "assistant", "content": "reply " * 20},
        {"role": "user", "content": "recent"},
    ]

    assert (
        strategy.maybe_compact(
            items, context_tokens=50_000, context_window=None, provider=provider, force=False
        )
        is None
    )
    assert (
        strategy.maybe_compact(
            items, context_tokens=7_000, context_window=10_000, provider=provider, force=False
        )
        is None
    )
    assert provider.calls == []


def test_p1_32k_window_step_a_clamped_below_trigger_threshold(tmp_path: Path) -> None:
    """For 32,768 window with defaults, trigger=16,768 and micro_safe_target=11,528 (< trigger)."""
    output_dir = tmp_path / "outputs"
    strategy = BatchThresholdStrategy(output_dir=output_dir, min_tool_chars=500)

    # Case 1: small tool fold saves ~980 tokens -> 17,800 -> ~16,820.
    # Unclamped 32,768 * 0.55 = 18,022 would falsely short-circuit; clamped 11,528 forces Step B.
    small_items = [
        {"role": "user", "content": "start"},
        _asst_tc("c1"),
        _tool_msg("c1", "x" * 4_000),
        {"role": "user", "content": "r " * 31_600},
    ]
    provider = ScriptedProvider([_summary_response("<summary>\n## Goal\nDone\n</summary>")])
    res_step_b = strategy.maybe_compact(
        small_items,
        context_tokens=17_800,
        context_window=32_768,
        provider=provider,
        force=False,
    )
    assert res_step_b is not None
    assert res_step_b.kind == "summary"
    assert len(provider.calls) == 1
    assert list(output_dir.glob("tool-spilled-*.txt")) == []
    assert (output_dir / "compaction-0001.json").is_file()

    # Case 2: huge old tool fold + recent turn (~10.5k tokens) keeps c2 in prefix;
    # folding c2 (~7k tokens) drops effective_before 17,000 below 11,528 -> Step A short-circuits.
    huge_items = [
        {"role": "user", "content": "start"},
        _asst_tc("c2"),
        _tool_msg("c2", "y" * 28_000),
        {"role": "user", "content": "recent " * 6_000},
    ]
    res_micro = strategy.maybe_compact(
        huge_items,
        context_tokens=17_000,
        context_window=32_768,
        provider=ScriptedProvider([]),
        force=False,
    )
    assert res_micro is not None
    assert res_micro.kind == "micro"
    assert res_micro.usage is None
    assert res_micro.archived_path is None
    assert res_micro.after_tokens <= 11_528
    assert (output_dir / "tool-spilled-0001.txt").is_file()


def test_small_context_window_below_reserve_tokens_does_not_underflow(tmp_path: Path) -> None:
    strategy = BatchThresholdStrategy(
        output_dir=tmp_path / "out",
        trigger_ratio=0.80,
        reserve_tokens=16_000,
        micro_safe_ratio=0.55,
        keep_recent_tokens=20_000,
        min_tool_chars=500,
    )
    items = [
        {"role": "user", "content": "old task"},
        _asst_tc("c1"),
        _tool_msg("c1", "z" * 16_000),
        {"role": "user", "content": "latest question"},
    ]
    res = strategy.maybe_compact(
        items,
        context_tokens=6_500,
        context_window=8_000,
        provider=ScriptedProvider([]),
        force=False,
    )
    assert res is not None
    assert res.kind == "micro"


def test_step_a_reuse_existing_path_idempotence_sequential_files_and_none_output_dir(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    # Unrelated files and an existing spilled file should leave next seq at 0003.
    (output_dir / "readme.txt").write_text("ignore", encoding="utf-8")
    (output_dir / "tool-spilled-0002.txt").write_text("existing", encoding="utf-8")

    pre_spilled = output_dir / "tool-preexisting.log"
    full_pre_text = "line\n" * 6_000
    atomic_write_bytes(pre_spilled, full_pre_text.encode("utf-8"))
    truncated_content = truncate_middle(full_pre_text, 4_000, full_path=pre_spilled)

    already_compacted = "[Tool output compacted (5000 chars); full output: /tmp/x.txt]"

    items = [
        {"role": "user", "content": "old"},
        _asst_tc("c_reused"),
        _tool_msg("c_reused", truncated_content),
        _asst_tc("c_already"),
        _tool_msg("c_already", already_compacted),
        _asst_tc("c_spill"),
        _tool_msg("c_spill", "spill_me " * 1_500),
        _asst_tc("c_kept"),
        _tool_msg("c_kept", "keep_recent_tool " * 300),
    ]
    original_snapshot = copy.deepcopy(items)

    strategy = BatchThresholdStrategy(
        output_dir=output_dir,
        trigger_ratio=0.50,
        reserve_tokens=0,
        micro_safe_ratio=0.45,
        keep_recent_tokens=2_000,
        min_tool_chars=50,
    )
    res = strategy.maybe_compact(
        items,
        context_tokens=0,
        context_window=8_000,
        provider=ScriptedProvider([]),
        force=False,
    )
    assert items == original_snapshot  # input must never be mutated
    assert res is not None
    assert res.kind == "micro"
    # Reused truncate_middle path did not write a new spilled file; new one got 0003.
    assert pre_spilled.as_posix() in res.new_items[2]["content"]
    assert res.new_items[4]["content"] == already_compacted
    spilled_0003 = output_dir / "tool-spilled-0003.txt"
    assert spilled_0003.is_file()
    assert spilled_0003.read_text(encoding="utf-8") == "spill_me " * 1_500
    assert not (output_dir / "tool-spilled-0004.txt").exists()
    # Kept suffix tool message untouched.
    assert res.new_items[-1]["content"] == original_snapshot[-1]["content"]

    # Graceful degradation when output_dir=None.
    no_dir_strategy = BatchThresholdStrategy(
        output_dir=None,
        trigger_ratio=0.50,
        reserve_tokens=0,
        micro_safe_ratio=0.45,
        keep_recent_tokens=2_000,
        min_tool_chars=500,
    )
    res_no_dir = no_dir_strategy.maybe_compact(
        [
            {"role": "user", "content": "old"},
            _asst_tc("c1"),
            _tool_msg("c1", "big_data " * 1_500),
            {"role": "user", "content": "recent"},
        ],
        context_tokens=0,
        context_window=6_000,
        provider=ScriptedProvider([]),
        force=False,
    )
    assert res_no_dir is not None
    assert res_no_dir.kind == "micro"
    folded = res_no_dir.new_items[2]["content"]
    assert "full output not persisted" in folded
    assert "None" not in folded


def test_step_b_rolling_summary_normalization_empty_abort_and_budget(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    strategy = BatchThresholdStrategy(output_dir=output_dir, keep_recent_tokens=50)

    # Normal user message containing "<summary>" must NOT be mistaken for <previous-summary>.
    items_with_tag_mention = [
        {"role": "user", "content": "Please parse <summary>foo</summary> in code"},
        {"role": "assistant", "content": "Working on it."},
        {"role": "user", "content": "Recent follow-up"},
    ]
    provider_wrap = ScriptedProvider([_summary_response("## Goal\nPlain text without tags\n")])
    res1 = strategy.maybe_compact(
        items_with_tag_mention,
        context_tokens=5_000,
        context_window=None,
        provider=provider_wrap,
        force=True,
    )
    assert res1 is not None
    sent_prompt = provider_wrap.calls[0]["messages"][0].content
    assert "<previous-summary>" not in sent_prompt
    assert "Please parse <summary>foo</summary> in code" in sent_prompt
    # Plain text auto-wrapped cleanly without double nesting.
    summary_text = res1.new_items[0]["content"]
    assert summary_text.count("<summary>") == 1
    assert summary_text.count("</summary>") == 1
    assert (output_dir / "compaction-0001.json").is_file()

    # If prefix is ONLY the existing summary and no focus, skip without calling LLM.
    only_summary_prefix = [
        res1.new_items[0],
        {"role": "user", "content": "Small recent turn"},
    ]
    no_call_provider = ScriptedProvider([])
    assert (
        strategy.maybe_compact(
            only_summary_prefix,
            context_tokens=1_000,
            context_window=None,
            provider=no_call_provider,
            force=True,
            focus=None,
        )
        is None
    )
    assert no_call_provider.calls == []

    # With explicit focus, rewriting the existing summary IS allowed.
    res_focused = strategy.maybe_compact(
        only_summary_prefix,
        context_tokens=1_000,
        context_window=None,
        provider=ScriptedProvider(
            [_summary_response("Here is your update:\n<summary>\n## Goal\nFocused\n</summary>")]
        ),
        force=True,
        focus="tests",
    )
    assert res_focused is not None
    assert res_focused.kind == "manual"
    assert res_focused.new_items[0]["content"].count("<summary>") == 1
    assert "Here is your update" not in res_focused.new_items[0]["content"]

    # Rolling update with new messages extracts <previous-summary>, and preserves it under budget.
    many_old_msgs = [{"role": "user", "content": f"msg-{i} " + ("detail " * 80)} for i in range(60)]
    rolling_items = [res1.new_items[0], *many_old_msgs, {"role": "user", "content": "Newest turn"}]
    rolling_provider = ScriptedProvider(
        [_summary_response("<summary>\n## Goal\nRolled\n</summary>")]
    )
    res_rolled = strategy.maybe_compact(
        rolling_items,
        context_tokens=20_000,
        context_window=10_000,
        provider=rolling_provider,
        force=True,
    )
    assert res_rolled is not None
    rolled_prompt = rolling_provider.calls[0]["messages"][0].content
    assert "<previous-summary>" in rolled_prompt
    assert "earlier messages omitted due to summary input budget" in rolled_prompt
    assert "msg-59" in rolled_prompt

    # Verify archive JSON format (UTF-8 without BOM, LF).
    archive_raw = (output_dir / "compaction-0001.json").read_bytes()
    assert not archive_raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in archive_raw
    archive_data = json.loads(archive_raw.decode("utf-8"))
    assert archive_data["items"] == items_with_tag_mention[:2]

    # Empty / whitespace / empty <summary></summary> / ProviderError must abort with zero archives.
    for empty_body in (
        "",
        "   \n",
        "<summary>\n  \n</summary>",
        "Sure:\n<summary>\n   \n</summary>",
    ):
        before_files = set(output_dir.iterdir())
        aborted = strategy.maybe_compact(
            items_with_tag_mention,
            context_tokens=5_000,
            context_window=None,
            provider=ScriptedProvider([_summary_response(empty_body)]),
            force=True,
        )
        assert aborted is None
        assert set(output_dir.iterdir()) == before_files

    before_err_files = set(output_dir.iterdir())
    with pytest.raises(ProviderRequestError):
        strategy.maybe_compact(
            items_with_tag_mention,
            context_tokens=5_000,
            context_window=None,
            provider=ScriptedProvider([ProviderRequestError(500, True, "boom")]),
            force=True,
        )
    assert set(output_dir.iterdir()) == before_err_files


# ---------------------------------------------------------------------------
# Integration tests: AgentLoop + FileTranscriptStore + ContextStrategies
# ---------------------------------------------------------------------------


def test_agent_loop_auto_micro_compaction_and_overflow_recovery(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    session_dir = tmp_path / "session"
    output_dir = session_dir / "log" / "outputs"
    store = FileTranscriptStore(session_dir)
    trace = RecordingTrace()

    # Seed existing history with a large old tool output so turn 1 auto Step A triggers cleanly.
    store.append(
        [
            {"role": "user", "content": "old request"},
            _asst_tc("c_old"),
            _tool_msg("c_old", "big_tool_output " * 2_000),
            {"role": "assistant", "content": "old answer"},
        ]
    )
    store.commit_good()

    # Turn 1 sets prompt_tokens=17_000 (>= trigger 16_768 for 32_768 window).
    # Turn 2 triggers Step A micro compaction automatically without calling summary provider,
    # then Turn 2 simulates ContextOverflowError once -> forced Step B -> succeeds on retry.
    provider = ScriptedProvider(
        [
            LLMResponse(
                message=Message(role="assistant", content="First turn ok."),
                usage=Usage(prompt_tokens=17_000, completion_tokens=10, total_tokens=17_010),
                finish_reason="stop",
            ),
            ContextOverflowError("context window exceeded"),
            _summary_response("<summary>\n## Goal\nOverflow recovered\n</summary>"),
            LLMResponse(
                message=Message(role="assistant", content="Second turn ok."),
                usage=Usage(prompt_tokens=800, completion_tokens=10, total_tokens=810),
                finish_reason="stop",
            ),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=DummyTools(),
        tool_ctx=DummyToolContext(workdir, output_dir),
        profile=_assisted_profile(),
        system_prompt="sys",
        store=store,
        strategy=BatchThresholdStrategy(
            output_dir=output_dir,
            keep_recent_tokens=200,
            min_tool_chars=500,
        ),
        trace=trace,
        context_window=32_768,
    )

    res1 = agent.run("first")
    assert res1.status == "completed"

    res2 = agent.run("second")
    assert res2.status == "completed"
    assert res2.final_text == "Second turn ok."

    compaction_edits = [e for e in trace.edits if e[0] == "compaction"]
    assert [e[3]["kind"] for e in compaction_edits] == ["micro", "summary"]  # type: ignore[index]
    assert compaction_edits[0][3]["usage"] is None  # type: ignore[index]
    assert compaction_edits[1][3]["usage"]["total_tokens"] == 165  # type: ignore[index]
    # Trace before-snapshot from Step A still holds uncompacted tool text (not mutated).
    assert "big_tool_output" in compaction_edits[0][1][2]["content"]
    assert (output_dir / "tool-spilled-0001.txt").is_file()
    assert (output_dir / "compaction-0001.json").is_file()


def test_agent_loop_concurrent_hot_edit_supersedes_auto_compaction(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    session_dir = tmp_path / "session"
    output_dir = session_dir / "log" / "outputs"
    store = FileTranscriptStore(session_dir)
    trace = RecordingTrace()

    store.append(
        [
            {"role": "user", "content": "old1 " * 80},
            {"role": "assistant", "content": "ans1 " * 80},
            {"role": "user", "content": "old2"},
        ]
    )
    store.commit_good()

    def inject_hot_edit_on_summary(call_idx: int) -> None:
        # Call 0: turn 1 LLM response; Call 1: Step B summary LLM call during turn 2.
        if call_idx == 1:
            atomic_write_bytes(
                session_dir / "transcript.json",
                json.dumps(
                    {
                        "items": [
                            {"role": "user", "content": "manually edited transcript"},
                            {"role": "assistant", "content": "kept intact"},
                        ]
                    },
                    indent=2,
                ).encode("utf-8"),
            )

    provider = ScriptedProvider(
        [
            LLMResponse(
                message=Message(role="assistant", content="Turn 1"),
                usage=Usage(prompt_tokens=9_000, completion_tokens=10, total_tokens=9_010),
                finish_reason="stop",
            ),
            _summary_response("<summary>\n## Goal\nSuperseded\n</summary>"),
            LLMResponse(
                message=Message(role="assistant", content="Saw hot edit"),
                usage=Usage(prompt_tokens=300, completion_tokens=10, total_tokens=310),
                finish_reason="stop",
            ),
        ],
        on_call=inject_hot_edit_on_summary,
    )
    agent = AgentLoop(
        provider=provider,
        tools=DummyTools(),
        tool_ctx=DummyToolContext(workdir, output_dir),
        profile=_assisted_profile(),
        system_prompt="sys",
        store=store,
        strategy=BatchThresholdStrategy(
            output_dir=output_dir,
            trigger_ratio=0.80,
            reserve_tokens=1_000,
            keep_recent_tokens=100,
        ),
        trace=trace,
        context_window=10_000,
    )

    assert agent.run("turn 1").status == "completed"
    res2 = agent.run("turn 2")
    assert res2.status == "completed"

    superseded = [ev for ev in trace.events if ev.type == "compaction_superseded"]
    assert len(superseded) == 1
    assert superseded[0].data["usage"]["total_tokens"] == 165
    # Summary spend is still billed even when superseded by concurrent hot edit.
    assert agent.total_usage.total_tokens == 9_010 + 165 + 310
    loaded = store.load()
    assert loaded[0]["content"] == "manually edited transcript"


def test_agent_loop_passthrough_skips_auto_and_allows_manual_compact(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    session_dir = tmp_path / "session"
    output_dir = session_dir / "log" / "outputs"
    store = FileTranscriptStore(session_dir)

    provider = ScriptedProvider(
        [
            LLMResponse(
                message=Message(role="assistant", content="First reply"),
                usage=Usage(prompt_tokens=50_000, completion_tokens=10, total_tokens=50_010),
                finish_reason="stop",
            ),
            LLMResponse(
                message=Message(role="assistant", content="Second reply (no auto-compact)"),
                usage=Usage(prompt_tokens=51_000, completion_tokens=10, total_tokens=51_010),
                finish_reason="stop",
            ),
            _summary_response("<summary>\n## Goal\nManual compact\n</summary>"),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=DummyTools(),
        tool_ctx=DummyToolContext(workdir, output_dir),
        profile=_freehand_profile(),
        system_prompt="sys",
        store=store,
        strategy=PassThroughStrategy(output_dir=output_dir, keep_recent_tokens=20),
        context_window=10_000,
    )

    assert agent.run("u1").status == "completed"
    assert agent.run("u2").status == "completed"
    assert len(provider.calls) == 2

    compact_res = agent.compact(focus="auth")
    assert compact_res is not None
    assert compact_res.kind == "manual"
    assert agent.total_usage.total_tokens == 50_010 + 51_010 + 165


def test_nonpositive_context_window_normalized_safely(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    batch = BatchThresholdStrategy(output_dir=output_dir, keep_recent_tokens=20)
    passthrough = PassThroughStrategy(output_dir=output_dir, keep_recent_tokens=20)
    items = [
        {"role": "user", "content": "Old message " * 20},
        {"role": "assistant", "content": "Old reply " * 20},
        {"role": "user", "content": "Latest message"},
    ]

    for bad_window in (0, -100):
        no_call = ScriptedProvider([])
        assert (
            batch.maybe_compact(
                items,
                context_tokens=50_000,
                context_window=bad_window,
                provider=no_call,
                force=False,
            )
            is None
        )
        assert no_call.calls == []

        forced_batch = batch.maybe_compact(
            items,
            context_tokens=500,
            context_window=bad_window,
            provider=ScriptedProvider([_summary_response("<summary>\n## Goal\nSafe\n</summary>")]),
            force=True,
        )
        assert forced_batch is not None
        assert forced_batch.kind == "summary"

        forced_pt = passthrough.maybe_compact(
            items,
            context_tokens=500,
            context_window=bad_window,
            provider=ScriptedProvider([_summary_response("<summary>\n## Goal\nSafe\n</summary>")]),
            force=True,
        )
        assert forced_pt is not None
        assert forced_pt.kind == "summary"


def test_p1_rolling_summary_advances_cut_when_suffix_consumes_all_new_turns(
    tmp_path: Path,
) -> None:
    prev_summary_msg = {
        "role": "user",
        "content": "<summary>\n## Goal\n" + ("Prior context " * 140) + "\n</summary>",
    }

    # Case A: [prev_summary (~500 tok), turn1 (~15k tok), turn2 (~5k tok)], keep=20k, win=60k.
    turn1 = {"role": "user", "content": "a " * 29_900}
    turn2 = {"role": "user", "content": "b " * 9_900}
    items_plain = [prev_summary_msg, turn1, turn2]
    assert estimate_messages_tokens(items_plain) > 20_000
    assert estimate_messages_tokens([turn1, turn2]) <= 20_000

    strategy_60k = BatchThresholdStrategy(
        output_dir=tmp_path / "out_60k",
        keep_recent_tokens=20_000,
    )
    for is_force in (False, True):
        provider = ScriptedProvider([_summary_response("<summary>\n## Goal\nMerged\n</summary>")])
        res = strategy_60k.maybe_compact(
            items_plain,
            context_tokens=50_000,
            context_window=60_000,
            provider=provider,
            force=is_force,
            focus=None,
        )
        assert res is not None
        assert res.kind == "summary"
        assert len(provider.calls) == 1
        sent = provider.calls[0]["messages"][0].content
        assert "<previous-summary>" in sent
        assert "Prior context" in sent
        assert "a a a" in sent
        assert len(res.new_items) == 2
        assert res.new_items[1] == turn2

    # Case B: 32k window (effective_keep=16,384) with assistant(tool_calls)+tool after summary.
    asst_tc = _asst_tc("c_roll")
    tool_res = _tool_msg("c_roll", "t " * 15_900)
    tail_turn = {"role": "user", "content": "u " * 15_900}
    items_tool_pair = [prev_summary_msg, asst_tc, tool_res, tail_turn]
    assert estimate_messages_tokens(items_tool_pair) > 16_384
    assert estimate_messages_tokens([asst_tc, tool_res, tail_turn]) <= 16_384

    out_32k = tmp_path / "out_32k"
    strategy_32k = BatchThresholdStrategy(
        output_dir=out_32k,
        keep_recent_tokens=20_000,
        min_tool_chars=100_000,
    )
    res_pair = strategy_32k.maybe_compact(
        items_tool_pair,
        context_tokens=17_000,
        context_window=32_768,
        provider=ScriptedProvider(
            [_summary_response("<summary>\n## Goal\nPair merged\n</summary>")]
        ),
        force=False,
        focus=None,
    )
    assert res_pair is not None
    assert len(res_pair.new_items) == 2
    assert res_pair.new_items[1] == tail_turn
    assert res_pair.archived_path is not None
    archived = json.loads(res_pair.archived_path.read_text(encoding="utf-8"))
    assert archived["item_count"] == 3

    # Case C: AgentLoop ContextOverflowError recovery succeeds instead of returning None.
    workdir = tmp_path / "work"
    workdir.mkdir()
    session_dir = tmp_path / "session"
    output_dir = session_dir / "log" / "outputs"
    store = FileTranscriptStore(session_dir)
    store.append([prev_summary_msg, {"role": "assistant", "content": "m " * 15_900}])
    store.commit_good()

    loop_provider = ScriptedProvider(
        [
            ContextOverflowError("prompt too long"),
            _summary_response("<summary>\n## Goal\nOverflow fixed\n</summary>"),
            LLMResponse(
                message=Message(role="assistant", content="Recovered after rolling compact."),
                usage=Usage(prompt_tokens=900, completion_tokens=10, total_tokens=910),
                finish_reason="stop",
            ),
        ]
    )
    agent = AgentLoop(
        provider=loop_provider,
        tools=DummyTools(),
        tool_ctx=DummyToolContext(workdir, output_dir),
        profile=_assisted_profile(),
        system_prompt="sys",
        store=store,
        strategy=BatchThresholdStrategy(output_dir=output_dir, keep_recent_tokens=20_000),
        context_window=32_768,
    )
    run_res = agent.run("n " * 15_900)
    assert run_res.status == "completed"
    assert run_res.final_text == "Recovered after rolling compact."
    assert len(store.load()) == 3
