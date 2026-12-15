"""Context compaction strategies: PassThroughStrategy and BatchThresholdStrategy."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import re
from typing import Any

from lingagent.context.store import find_safe_turn_boundaries
from lingagent.core.io import atomic_write_bytes
from lingagent.core.protocols import Provider
from lingagent.core.types import CompactionResult, Message, require_finite_float, require_int

_COMPACTED_TOOL_PREFIX = "[Tool output compacted "
_TRUNCATE_MIDDLE_PATH_RE = re.compile(
    r"\[\.\.\. \d+ characters truncated; full output: ([^\r\n]+?) \.\.\.\]"
)
_SPILLED_TOOL_FILE_RE = re.compile(r"^tool-spilled-(\d+)\.txt$")
_COMPACTION_ARCHIVE_FILE_RE = re.compile(r"^compaction-(\d+)\.json$")
_SUMMARY_BLOCK_RE = re.compile(
    r"^(?:\[Previous conversation summary[^\r\n]*\]\r?\n)?<summary>\r?\n?(.*?)\r?\n?</summary>\s*$",
    re.DOTALL,
)
_EXACT_SUMMARY_RE = re.compile(r"^<summary>\r?\n?(.*?)\r?\n?</summary>$", re.DOTALL)
_INLINE_SUMMARY_RE = re.compile(r"<summary>\r?\n?(.*?)\r?\n?</summary>", re.DOTALL)
_DEFAULT_SUMMARY_MAX_CHARS = 100_000

_SUMMARY_SYSTEM_PROMPT = """You are a conversation compaction assistant.
Summarize the provided conversation prefix (and update any <previous-summary> if present)
into a single <summary>...</summary> block using this exact 6-section markdown template:

<summary>
## Goal
## Constraints
## Progress
### Done
### In Progress
### Blocked
## Key Decisions
## Next Steps
## Exact Paths & Errors
</summary>

Rules:
- Preserve exact file paths, symbol names, command outputs, and error messages.
- Merge facts from <previous-summary> without losing still-relevant constraints or decisions.
- If a <focus> block is provided, prioritize preserving details relevant to that focus.
- Output ONLY the <summary>...</summary> block and nothing else.
"""


def estimate_text_tokens(text: str) -> int:
    """Estimate token count for a string without external tokenizer dependencies."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / 4) + non_ascii_chars)


def estimate_message_tokens(item: dict[str, Any]) -> int:
    """Estimate token count for a serialized OpenAI Chat message dict."""
    tokens = 4
    content = item.get("content")
    if isinstance(content, str):
        tokens += estimate_text_tokens(content)

    tool_call_id = item.get("tool_call_id")
    if isinstance(tool_call_id, str):
        tokens += estimate_text_tokens(tool_call_id)

    tool_calls = item.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tokens += 4
            tc_id = tc.get("id")
            if isinstance(tc_id, str):
                tokens += estimate_text_tokens(tc_id)
            fn = tc.get("function")
            if isinstance(fn, dict):
                name = fn.get("name")
                if isinstance(name, str):
                    tokens += estimate_text_tokens(name)
                args = fn.get("arguments")
                if isinstance(args, str):
                    tokens += estimate_text_tokens(args)
                elif args is not None:
                    tokens += estimate_text_tokens(json.dumps(args, ensure_ascii=False))
    return tokens


def estimate_messages_tokens(items: Sequence[dict[str, Any]]) -> int:
    """Estimate total token count across a sequence of message dicts."""
    return sum(estimate_message_tokens(item) for item in items if isinstance(item, dict))


def _next_seq(output_dir: Path, pattern: re.Pattern[str]) -> int:
    if not output_dir.is_dir():
        return 1
    max_seq = 0
    for entry in output_dir.iterdir():
        if not entry.is_file():
            continue
        match = pattern.match(entry.name)
        if match is not None:
            seq = int(match.group(1))
            if seq > max_seq:
                max_seq = seq
    return max_seq + 1


def _extract_previous_summary(item: object) -> str | None:
    if not isinstance(item, dict) or item.get("role") != "user":
        return None
    content = item.get("content")
    if not isinstance(content, str):
        return None
    match = _SUMMARY_BLOCK_RE.match(content)
    if match is None:
        return None
    inner = match.group(1).strip()
    return inner if inner else None


def _normalize_context_window(context_window: int | None) -> int | None:
    if context_window is None or isinstance(context_window, bool) or context_window <= 0:
        return None
    return context_window


def _normalize_summary_text(raw: str) -> str | None:
    stripped = raw.strip()
    if not stripped:
        return None
    exact = _EXACT_SUMMARY_RE.match(stripped)
    if exact is not None:
        inner = exact.group(1).strip()
        return f"<summary>\n{inner}\n</summary>" if inner else None
    inline_matches = _INLINE_SUMMARY_RE.findall(stripped)
    if len(inline_matches) == 1:
        inner = inline_matches[0].strip()
        return f"<summary>\n{inner}\n</summary>" if inner else None
    return f"<summary>\n{stripped}\n</summary>"


def _select_split_index(
    items: Sequence[dict[str, Any]],
    *,
    keep_recent_tokens: int,
    context_window: int | None,
    force: bool,
) -> int | None:
    """Pick a safe turn boundary separating older prefix from recent kept suffix."""
    if not items:
        return None
    boundaries = find_safe_turn_boundaries(items)
    candidate_cuts = [b for b in boundaries if 0 < b < len(items)]
    if not candidate_cuts:
        return None

    effective_keep = (
        min(keep_recent_tokens, max(1, int(context_window * 0.5)))
        if context_window is not None
        else keep_recent_tokens
    )

    # Suffix always extends to len(items) so an unclosed trailing assistant(tool_calls)
    # segment stays intact inside the kept suffix rather than being dropped.
    edges = [0, *candidate_cuts, len(items)]
    seg_tokens = [
        estimate_messages_tokens(items[edges[idx] : edges[idx + 1]])
        for idx in range(len(edges) - 1)
    ]

    if force and sum(seg_tokens) <= effective_keep:
        return candidate_cuts[-1]

    cut_edge_idx = len(seg_tokens) - 1
    suffix_tokens = seg_tokens[cut_edge_idx]
    for idx in range(len(seg_tokens) - 2, 0, -1):
        candidate_total = suffix_tokens + seg_tokens[idx]
        if candidate_total > effective_keep:
            break
        suffix_tokens = candidate_total
        cut_edge_idx = idx
    return edges[cut_edge_idx]


def _truncate_for_budget(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    marker = f"\n...[truncated {omitted} chars]..."
    if len(marker) >= limit:
        return text[:limit]
    return text[: limit - len(marker)] + marker


def _render_single_item(item: dict[str, Any], per_item_cap: int) -> str:
    role = str(item.get("role", "unknown"))
    header = f"[{role}]"
    if role == "tool":
        tc_id = item.get("tool_call_id")
        if isinstance(tc_id, str) and tc_id:
            header = f"[tool tool_call_id={tc_id}]"

    lines: list[str] = [header]
    tool_calls = item.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            fn_dict = fn if isinstance(fn, dict) else {}
            name = fn_dict.get("name", "")
            raw_args = fn_dict.get("arguments", "")
            args_str = (
                raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            )
            lines.append(f"Tool call: {name}({_truncate_for_budget(args_str, per_item_cap)})")

    content = item.get("content")
    if isinstance(content, str) and content:
        lines.append(_truncate_for_budget(content, per_item_cap))
    return "\n".join(lines)


def _render_summary_prompt(
    previous_summary: str | None,
    new_items: Sequence[dict[str, Any]],
    *,
    focus: str | None,
    context_window: int | None,
) -> str:
    total_budget = (
        min(_DEFAULT_SUMMARY_MAX_CHARS, max(2_000, int(context_window * 2.0)))
        if context_window is not None
        else _DEFAULT_SUMMARY_MAX_CHARS
    )

    sections: list[str] = []
    fixed_chars = 128

    if previous_summary is not None:
        prev_cap = max(500, total_budget // 2)
        prev_body = _truncate_for_budget(previous_summary, prev_cap)
        prev_block = f"<previous-summary>\n{prev_body}\n</previous-summary>"
        sections.append(prev_block)
        fixed_chars += len(prev_block)

    focus_block: str | None = None
    if focus is not None:
        focus_body = _truncate_for_budget(focus, max(200, total_budget // 8))
        focus_block = f"<focus>\n{focus_body}\n</focus>"
        fixed_chars += len(focus_block)

    msg_budget = max(500, total_budget - fixed_chars)
    per_item_cap = max(500, min(8_000, max(500, msg_budget // 3)))

    kept_reversed: list[str] = []
    used = 0
    omitted_count = 0

    for idx in range(len(new_items) - 1, -1, -1):
        item = new_items[idx]
        if not isinstance(item, dict):
            continue
        rendered = _render_single_item(item, per_item_cap)
        sep_cost = 2 if kept_reversed else 0
        if used + sep_cost + len(rendered) <= msg_budget:
            kept_reversed.append(rendered)
            used += sep_cost + len(rendered)
        elif not kept_reversed:
            kept_reversed.append(_truncate_for_budget(rendered, msg_budget))
            used = len(kept_reversed[0])
            omitted_count = idx
            break
        else:
            omitted_count = idx + 1
            break

    kept_blocks = list(reversed(kept_reversed))
    conv_parts: list[str] = []
    if omitted_count > 0:
        conv_parts.append(
            f"[... {omitted_count} earlier messages omitted due to summary input budget ...]"
        )
    conv_parts.extend(kept_blocks)
    conv_body = "\n\n".join(conv_parts) if conv_parts else "(no new messages)"
    sections.append(f"<conversation-to-summarize>\n{conv_body}\n</conversation-to-summarize>")

    if focus_block is not None:
        sections.append(focus_block)

    return "\n\n".join(sections)


def _run_summary_compaction(
    items: list[dict[str, Any]],
    *,
    effective_before: int,
    context_window: int | None,
    keep_recent_tokens: int,
    output_dir: Path | None,
    provider: Provider,
    focus: str | None,
) -> CompactionResult | None:
    normalized_focus = focus.strip() if isinstance(focus, str) else None
    if normalized_focus == "":
        normalized_focus = None

    cut_idx = _select_split_index(
        items,
        keep_recent_tokens=keep_recent_tokens,
        context_window=context_window,
        force=True,
    )
    if cut_idx is None:
        return None

    prefix = items[:cut_idx]
    suffix = items[cut_idx:]

    previous_summary = _extract_previous_summary(prefix[0])
    if previous_summary is not None and cut_idx == 1:
        next_cuts = [b for b in find_safe_turn_boundaries(items) if cut_idx < b < len(items)]
        if next_cuts:
            cut_idx = next_cuts[0]
            prefix = items[:cut_idx]
            suffix = items[cut_idx:]

    new_prefix_items = prefix[1:] if previous_summary is not None else prefix
    if previous_summary is not None and not new_prefix_items and normalized_focus is None:
        return None

    prompt_text = _render_summary_prompt(
        previous_summary,
        new_prefix_items,
        focus=normalized_focus,
        context_window=context_window,
    )
    response = provider.chat(
        _SUMMARY_SYSTEM_PROMPT,
        [Message(role="user", content=prompt_text)],
        [],
    )
    raw_content = response.message.content
    if not isinstance(raw_content, str):
        return None
    normalized_summary = _normalize_summary_text(raw_content)
    if normalized_summary is None:
        return None

    kind = "manual" if normalized_focus is not None else "summary"
    archived_path: Path | None = None
    if output_dir is not None:
        seq = _next_seq(output_dir, _COMPACTION_ARCHIVE_FILE_RE)
        archived_path = output_dir / f"compaction-{seq:04d}.json"
        archive_payload = {
            "archived_at": datetime.now(UTC).isoformat(),
            "kind": kind,
            "focus": normalized_focus,
            "item_count": len(prefix),
            "items": copy.deepcopy(prefix),
        }
        atomic_write_bytes(
            archived_path,
            (json.dumps(archive_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )

    if archived_path is not None:
        summary_content = (
            f"[Previous conversation summary (archived history: {archived_path.as_posix()})]\n"
            f"{normalized_summary}"
        )
    else:
        summary_content = normalized_summary

    summary_message: dict[str, Any] = {"role": "user", "content": summary_content}
    new_items: list[dict[str, Any]] = [summary_message, *copy.deepcopy(suffix)]
    after_tokens = estimate_messages_tokens(new_items)
    return CompactionResult(
        new_items=new_items,
        kind=kind,
        before_tokens=effective_before,
        after_tokens=after_tokens,
        archived_path=archived_path,
        usage=response.usage,
    )


class PassThroughStrategy:
    """Context strategy for freehand mode: skips auto-compaction, supports forced compact."""

    name = "pass_through"

    def __init__(
        self,
        *,
        output_dir: Path | None = None,
        keep_recent_tokens: int = 20_000,
    ) -> None:
        self._output_dir = output_dir
        self._keep_recent_tokens = require_int(
            keep_recent_tokens, "PassThroughStrategy.keep_recent_tokens", min_value=1
        )

    def maybe_compact(
        self,
        items: list[dict[str, Any]],
        *,
        context_tokens: int,
        context_window: int | None,
        provider: Provider,
        force: bool = False,
        focus: str | None = None,
    ) -> CompactionResult | None:
        if not force or not items:
            return None
        effective_window = _normalize_context_window(context_window)
        estimated_before = estimate_messages_tokens(items)
        effective_before = context_tokens if context_tokens > 0 else estimated_before
        return _run_summary_compaction(
            items,
            effective_before=effective_before,
            context_window=effective_window,
            keep_recent_tokens=self._keep_recent_tokens,
            output_dir=self._output_dir,
            provider=provider,
            focus=focus,
        )


class BatchThresholdStrategy:
    """Two-stage compaction strategy: Step A tool folding followed by Step B rolling summary."""

    name = "batch_threshold"

    def __init__(
        self,
        *,
        output_dir: Path | None = None,
        trigger_ratio: float = 0.80,
        reserve_tokens: int = 16_000,
        micro_safe_ratio: float = 0.55,
        keep_recent_tokens: int = 20_000,
        min_tool_chars: int = 2_000,
    ) -> None:
        self._output_dir = output_dir
        self._trigger_ratio = require_finite_float(
            trigger_ratio, "BatchThresholdStrategy.trigger_ratio", min_value=0.0, max_value=1.0
        )
        if self._trigger_ratio <= 0.0:
            raise ValueError(
                f"BatchThresholdStrategy.trigger_ratio must be > 0.0, got {trigger_ratio!r}"
            )
        self._reserve_tokens = require_int(
            reserve_tokens, "BatchThresholdStrategy.reserve_tokens", min_value=0
        )
        self._micro_safe_ratio = require_finite_float(
            micro_safe_ratio,
            "BatchThresholdStrategy.micro_safe_ratio",
            min_value=0.0,
            max_value=self._trigger_ratio,
        )
        if self._micro_safe_ratio <= 0.0:
            raise ValueError(
                f"BatchThresholdStrategy.micro_safe_ratio must be > 0.0, got {micro_safe_ratio!r}"
            )
        self._keep_recent_tokens = require_int(
            keep_recent_tokens, "BatchThresholdStrategy.keep_recent_tokens", min_value=1
        )
        self._min_tool_chars = require_int(
            min_tool_chars, "BatchThresholdStrategy.min_tool_chars", min_value=1
        )

    def _try_micro_compaction(
        self,
        items: list[dict[str, Any]],
        *,
        estimated_before: int,
        effective_before: int,
        context_window: int,
        micro_safe_target: int,
    ) -> CompactionResult | None:
        cut_idx = _select_split_index(
            items,
            keep_recent_tokens=self._keep_recent_tokens,
            context_window=context_window,
            force=False,
        )
        if cut_idx is None:
            return None

        candidate_items = copy.deepcopy(items)
        pending_spills: list[tuple[Path, bytes]] = []
        next_spill_seq: int | None = None
        folded_count = 0

        for idx in range(cut_idx):
            msg = candidate_items[idx]
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            if content.startswith(_COMPACTED_TOOL_PREFIX):
                continue
            if len(content) < self._min_tool_chars:
                continue

            match = _TRUNCATE_MIDDLE_PATH_RE.search(content)
            if match is not None:
                reused_path = Path(match.group(1).strip()).as_posix()
                replacement = (
                    f"{_COMPACTED_TOOL_PREFIX}({len(content)} chars); full output: {reused_path}]"
                )
            elif self._output_dir is not None:
                if next_spill_seq is None:
                    next_spill_seq = _next_seq(self._output_dir, _SPILLED_TOOL_FILE_RE)
                spill_path = self._output_dir / f"tool-spilled-{next_spill_seq:04d}.txt"
                next_spill_seq += 1
                pending_spills.append((spill_path, content.encode("utf-8")))
                replacement = (
                    f"{_COMPACTED_TOOL_PREFIX}({len(content)} chars); "
                    f"full output: {spill_path.as_posix()}]"
                )
            else:
                replacement = (
                    f"{_COMPACTED_TOOL_PREFIX}({len(content)} chars); full output not persisted]"
                )

            msg["content"] = replacement
            folded_count += 1

        if folded_count == 0:
            return None

        estimated_after = estimate_messages_tokens(candidate_items)
        saved_tokens = max(0, estimated_before - estimated_after)
        projected_after = max(estimated_after, effective_before - saved_tokens)
        if projected_after > micro_safe_target:
            return None

        for spill_path, payload in pending_spills:
            atomic_write_bytes(spill_path, payload)

        return CompactionResult(
            new_items=candidate_items,
            kind="micro",
            before_tokens=effective_before,
            after_tokens=projected_after,
            archived_path=None,
            usage=None,
        )

    def maybe_compact(
        self,
        items: list[dict[str, Any]],
        *,
        context_tokens: int,
        context_window: int | None,
        provider: Provider,
        force: bool = False,
        focus: str | None = None,
    ) -> CompactionResult | None:
        if not items:
            return None

        effective_window = _normalize_context_window(context_window)
        estimated_before = estimate_messages_tokens(items)
        effective_before = context_tokens if context_tokens > 0 else estimated_before

        if not force:
            if effective_window is None:
                return None
            if effective_window > self._reserve_tokens:
                trigger_threshold = min(
                    int(effective_window * self._trigger_ratio),
                    effective_window - self._reserve_tokens,
                )
            else:
                trigger_threshold = int(effective_window * self._trigger_ratio)
            if effective_before < trigger_threshold:
                return None

            scaled_safe = int(trigger_threshold * (self._micro_safe_ratio / self._trigger_ratio))
            micro_safe_target = min(
                int(effective_window * self._micro_safe_ratio),
                scaled_safe,
                max(0, trigger_threshold - 1),
            )
            micro_result = self._try_micro_compaction(
                items,
                estimated_before=estimated_before,
                effective_before=effective_before,
                context_window=effective_window,
                micro_safe_target=micro_safe_target,
            )
            if micro_result is not None:
                return micro_result

        return _run_summary_compaction(
            items,
            effective_before=effective_before,
            context_window=effective_window,
            keep_recent_tokens=self._keep_recent_tokens,
            output_dir=self._output_dir,
            provider=provider,
            focus=focus,
        )
