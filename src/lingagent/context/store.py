"""File-backed TranscriptStore with hot-edit sync, rollback, orphan repair, and session fork."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Any

from lingagent.core.io import atomic_write_bytes, paths_overlap
from lingagent.core.types import InvalidTranscriptError, Message, require_int

_INTERRUPTED_TOOL_CONTENT = "[Interrupted before tool finished]"
_MISSING_FILE_SHA = "__MISSING__"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialize_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _parse_transcript_bytes(raw: bytes) -> list[dict[str, Any]]:
    """Strictly parse UTF-8 transcript JSON bytes and validate every message entry."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidTranscriptError(f"Transcript file is not valid UTF-8: {exc}") from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidTranscriptError(f"Transcript file is not valid JSON: {exc}") from exc

    if not isinstance(data, dict) or "items" not in data or not isinstance(data["items"], list):
        raise InvalidTranscriptError('Transcript JSON must be an object with a list "items" field.')

    raw_items: list[Any] = data["items"]
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise InvalidTranscriptError(
                f"Transcript item at index {idx} must be a dict, got {type(item).__name__}."
            )
        try:
            Message.from_dict(item)
        except ValueError as exc:
            raise InvalidTranscriptError(f"Invalid transcript item at index {idx}: {exc}") from exc

    return copy.deepcopy(raw_items)


def _is_tool_message(item: object) -> bool:
    return isinstance(item, dict) and item.get("role") == "tool"


def _validate_session_dirs(source_session_dir: Path, target_session_dir: Path) -> tuple[Path, Path]:
    src = source_session_dir.resolve(strict=False)
    dst = target_session_dir.resolve(strict=False)
    if paths_overlap(src, dst):
        raise ValueError(
            f"target_session_dir ({dst}) must not equal or overlap with source_session_dir ({src})."
        )
    return src, dst


def read_transcript_items(session_dir: Path) -> list[dict[str, Any]]:
    """Read and validate transcript.json without mutating disk or store sync state."""
    transcript_path = session_dir.resolve(strict=False) / "transcript.json"
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript not found: {transcript_path.as_posix()}")
    return _parse_transcript_bytes(transcript_path.read_bytes())


def find_safe_turn_boundaries(items: Sequence[dict[str, Any]]) -> list[int]:
    """Return split indices that never sever an assistant(tool_calls) from its tool results.

    Safe boundaries always include ``0``, end indices of complete tool-call atomic
    segments, and single-message boundaries that are not immediately followed by a
    ``role == "tool"`` message. Unclosed trailing ``assistant(tool_calls)`` segments
    do not produce a trailing boundary at ``len(items)``.
    """
    boundaries: list[int] = [0]
    n = len(items)
    i = 0

    while i < n:
        item = items[i]
        tool_calls = item.get("tool_calls") if isinstance(item, dict) else None
        if (
            isinstance(item, dict)
            and item.get("role") == "assistant"
            and isinstance(tool_calls, list)
            and len(tool_calls) > 0
        ):
            required_ids: set[str] = set()
            for tc in tool_calls:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id != "":
                        required_ids.add(tc_id)

            j = i + 1
            seen_ids: set[str] = set()
            while j < n and _is_tool_message(items[j]):
                tool_item = items[j]
                tc_id = tool_item.get("tool_call_id")
                if isinstance(tc_id, str):
                    seen_ids.add(tc_id)
                j += 1

            if required_ids.issubset(seen_ids):
                boundaries.append(j)
            i = j
            continue

        if _is_tool_message(item):
            # Group stray/orphan tool messages so subsequent turns remain splittable
            # without ever cutting immediately before a tool message.
            j = i + 1
            while j < n and _is_tool_message(items[j]):
                j += 1
            boundaries.append(j)
            i = j
            continue

        j = i + 1
        if j == n or not _is_tool_message(items[j]):
            boundaries.append(j)
        i = j

    return boundaries


def repair_orphan_tool_calls(items: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Return a deep-copied list with synthetic tool results for unclosed tool_calls."""
    repaired_items: list[dict[str, Any]] = [copy.deepcopy(item) for item in items]
    repaired = 0
    i = 0

    while i < len(repaired_items):
        item = repaired_items[i]
        if not isinstance(item, dict):
            i += 1
            continue
        tool_calls = item.get("tool_calls")
        if item.get("role") != "assistant" or not isinstance(tool_calls, list) or not tool_calls:
            i += 1
            continue

        j = i + 1
        existing_ids: set[str] = set()
        while j < len(repaired_items) and _is_tool_message(repaired_items[j]):
            tc_id = repaired_items[j].get("tool_call_id")
            if isinstance(tc_id, str):
                existing_ids.add(tc_id)
            j += 1

        missing: list[dict[str, Any]] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id")
            if isinstance(tc_id, str) and tc_id and tc_id not in existing_ids:
                existing_ids.add(tc_id)
                missing.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": _INTERRUPTED_TOOL_CONTENT,
                    }
                )

        if missing:
            repaired_items[j:j] = missing
            repaired += len(missing)
        i = j + len(missing)

    return repaired_items, repaired


class FileTranscriptStore:
    """File-backed TranscriptStore supporting hot-editing, tail merge, and rollback."""

    def __init__(self, session_dir: Path) -> None:
        self._session_dir = session_dir.resolve(strict=False)
        self._transcript_path = self._session_dir / "transcript.json"
        self._state_dir = self._session_dir / ".state"
        self._last_good_path = self._state_dir / "transcript.last_good.json"

        self._items: list[dict[str, Any]]
        self._saved_len: int
        self._saved_sha: str
        self._edited_pending: bool
        self._disk_corrupt: bool
        self._corrupt_error: str | None

        if not self._transcript_path.exists():
            self._items = []
            self._saved_len = 0
            self._edited_pending = False
            self._disk_corrupt = False
            self._corrupt_error = None
            data = _serialize_json_bytes({"items": []})
            atomic_write_bytes(self._transcript_path, data)
            self._saved_sha = _sha256_bytes(data)
        else:
            raw = self._transcript_path.read_bytes()
            self._saved_sha = _sha256_bytes(raw)
            try:
                parsed = _parse_transcript_bytes(raw)
            except InvalidTranscriptError as exc:
                # Defer raising until load() so AgentLoop can roll back to last_good on --resume.
                self._items = []
                self._saved_len = 0
                self._edited_pending = True
                self._disk_corrupt = True
                self._corrupt_error = str(exc)
            else:
                self._items = parsed
                self._saved_len = len(parsed)
                self._edited_pending = False
                self._disk_corrupt = False
                self._corrupt_error = None

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    @property
    def transcript_path(self) -> Path:
        return self._transcript_path

    @property
    def last_good_path(self) -> Path:
        return self._last_good_path

    @property
    def edited_pending(self) -> bool:
        return self._edited_pending

    @property
    def disk_corrupt(self) -> bool:
        return self._disk_corrupt

    def _write_transcript(self, items: list[dict[str, Any]]) -> str:
        data = _serialize_json_bytes({"items": items})
        atomic_write_bytes(self._transcript_path, data)
        return _sha256_bytes(data)

    def load(self) -> list[dict[str, Any]]:
        """Return a deep copy of in-memory synced items, or raise if disk is corrupt."""
        if self._disk_corrupt:
            raise InvalidTranscriptError(self._corrupt_error or "Transcript on disk is corrupt.")
        return copy.deepcopy(self._items)

    def sync_external_edits(self) -> bool:
        """Detect external disk edits by SHA256, merge unsaved tail, or flag corruption."""
        try:
            raw = self._transcript_path.read_bytes()
        except FileNotFoundError:
            if self._saved_sha == _MISSING_FILE_SHA:
                return False
            self._saved_sha = _MISSING_FILE_SHA
            self._disk_corrupt = True
            self._edited_pending = True
            self._corrupt_error = f"Transcript file missing: {self._transcript_path.as_posix()}"
            return True

        disk_sha = _sha256_bytes(raw)
        if disk_sha == self._saved_sha:
            return False

        try:
            disk_items = _parse_transcript_bytes(raw)
        except InvalidTranscriptError as exc:
            self._saved_sha = disk_sha
            self._disk_corrupt = True
            self._edited_pending = True
            self._corrupt_error = str(exc)
            return True

        tail = copy.deepcopy(self._items[self._saved_len :])
        merged = disk_items + tail
        new_sha = self._write_transcript(merged) if tail else disk_sha
        self._items = merged
        self._saved_sha = new_sha
        self._saved_len = len(merged)
        self._disk_corrupt = False
        self._corrupt_error = None
        self._edited_pending = True
        return True

    def repair_orphans(self) -> int:
        """Repair unclosed tool_calls if the disk transcript is not corrupt."""
        if self._disk_corrupt:
            return 0
        repaired_items, count = repair_orphan_tool_calls(self._items)
        if count == 0:
            return 0
        new_sha = self._write_transcript(repaired_items)
        self._items = repaired_items
        self._saved_sha = new_sha
        self._saved_len = len(repaired_items)
        return count

    def append(self, items: list[dict[str, Any]]) -> None:
        """Append messages while preserving pending-edit state and corrupt disk contents."""
        if not items:
            return
        cloned = copy.deepcopy(items)
        if self._disk_corrupt:
            self._items.extend(cloned)
            return
        updated = self._items + cloned
        new_sha = self._write_transcript(updated)
        self._items = updated
        self._saved_sha = new_sha
        self._saved_len = len(updated)

    def apply_replacement(self, new_items: list[dict[str, Any]]) -> None:
        """Atomically replace transcript contents with a new compacted/edited list."""
        copied = copy.deepcopy(new_items)
        new_sha = self._write_transcript(copied)
        self._items = copied
        self._saved_sha = new_sha
        self._saved_len = len(copied)
        self._disk_corrupt = False
        self._corrupt_error = None

    def commit_good(self) -> None:
        """Persist current valid transcript as rollback snapshot and clear pending flags."""
        if self._disk_corrupt:
            raise InvalidTranscriptError(
                self._corrupt_error or "Cannot commit_good while transcript on disk is corrupt."
            )
        data = _serialize_json_bytes({"items": self._items})
        atomic_write_bytes(self._last_good_path, data)
        self._edited_pending = False
        self._disk_corrupt = False
        self._corrupt_error = None

    def rollback_to_last_good(self) -> bool:
        """Restore transcript.json from .state/transcript.last_good.json when dirty/corrupt."""
        if not (self._edited_pending or self._disk_corrupt):
            return False
        if not self._last_good_path.exists():
            return False
        try:
            raw = self._last_good_path.read_bytes()
            restored_items = _parse_transcript_bytes(raw)
        except (OSError, InvalidTranscriptError):
            return False

        self._saved_sha = self._write_transcript(restored_items)
        self._items = restored_items
        self._saved_len = len(restored_items)
        self._edited_pending = False
        self._disk_corrupt = False
        self._corrupt_error = None
        return True


def clone_session(source_session_dir: Path, target_session_dir: Path) -> Path:
    """Validate source transcript.json and copy its raw bytes atomically to a new session."""
    src, dst = _validate_session_dirs(source_session_dir, target_session_dir)
    src_transcript = src / "transcript.json"
    if not src_transcript.exists():
        raise FileNotFoundError(f"Source transcript not found: {src_transcript.as_posix()}")

    raw = src_transcript.read_bytes()
    _parse_transcript_bytes(raw)

    dst_transcript = dst / "transcript.json"
    if dst_transcript.exists():
        raise FileExistsError(f"Target transcript already exists: {dst_transcript.as_posix()}")

    atomic_write_bytes(dst_transcript, raw)
    return dst


def fork_session(source_session_dir: Path, target_session_dir: Path, *, cut_index: int) -> Path:
    """Fork a session at a safe turn boundary, writing .state/meta.json and transcript.json."""
    src, dst = _validate_session_dirs(source_session_dir, target_session_dir)
    items = read_transcript_items(src)
    validated_cut = require_int(cut_index, "cut_index", min_value=0)
    boundaries = find_safe_turn_boundaries(items)
    if validated_cut not in boundaries:
        raise ValueError(
            f"cut_index {validated_cut} is not a safe turn boundary; valid boundaries: {boundaries}"
        )

    dst_transcript = dst / "transcript.json"
    dst_meta = dst / ".state" / "meta.json"
    if dst_transcript.exists():
        raise FileExistsError(f"Target transcript already exists: {dst_transcript.as_posix()}")
    if dst_meta.exists():
        raise FileExistsError(f"Target metadata already exists: {dst_meta.as_posix()}")

    meta = {
        "parent_session_id": src.name,
        "fork_cut_index": validated_cut,
        "created_at": datetime.now(UTC).isoformat(),
    }
    atomic_write_bytes(dst_meta, _serialize_json_bytes(meta))
    atomic_write_bytes(dst_transcript, _serialize_json_bytes({"items": items[:validated_cut]}))
    return dst
