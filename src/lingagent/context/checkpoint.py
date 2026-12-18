"""Conversation checkpoint storage under session_dir/.state/checkpoints."""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

from lingagent.core.io import atomic_write_bytes
from lingagent.core.types import InvalidTranscriptError, Message, require_int

_MAX_LABEL_CHARS = 120
_UTF8_BOM = b"\xef\xbb\xbf"


def _normalize_label(raw: str) -> str:
    collapsed = " ".join(raw.split())
    if not collapsed:
        return "(checkpoint)"
    if len(collapsed) > _MAX_LABEL_CHARS:
        return collapsed[: _MAX_LABEL_CHARS - 3] + "..."
    return collapsed


def _validate_items(items: Sequence[Any]) -> list[dict[str, Any]]:
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise InvalidTranscriptError(
                f"Checkpoint item at index {idx} must be a dict, got {type(item).__name__}."
            )
        try:
            Message.from_dict(item)
        except ValueError as exc:
            raise InvalidTranscriptError(f"Invalid checkpoint item at index {idx}: {exc}") from exc
        validated.append(copy.deepcopy(item))
    return validated


def _parse_json_object(raw: bytes, *, label: str) -> dict[str, Any]:
    if raw.startswith(_UTF8_BOM):
        raise ValueError(f"{label} must be UTF-8 without BOM.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return data


def _serialize_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


@dataclass(frozen=True)
class CheckpointRecord:
    """Metadata entry linking a conversation snapshot to an optional shadow Git tree."""

    id: str
    created_at: str
    label: str
    message_count: int
    workspace_tree: str | None = None
    workspace_commit: str | None = None
    is_pre_rewind: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "label": self.label,
            "message_count": self.message_count,
            "workspace_tree": self.workspace_tree,
            "workspace_commit": self.workspace_commit,
            "is_pre_rewind": self.is_pre_rewind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointRecord:
        cp_id = data.get("id")
        created_at = data.get("created_at")
        label = data.get("label")
        if not isinstance(cp_id, str) or not cp_id:
            raise ValueError("CheckpointRecord 'id' must be a non-empty string.")
        if not isinstance(created_at, str) or not created_at:
            raise ValueError("CheckpointRecord 'created_at' must be a non-empty string.")
        if not isinstance(label, str) or not label:
            raise ValueError("CheckpointRecord 'label' must be a non-empty string.")

        msg_count = require_int(data.get("message_count"), "message_count", min_value=0)
        ws_tree = data.get("workspace_tree")
        if ws_tree is not None and not isinstance(ws_tree, str):
            raise ValueError("CheckpointRecord 'workspace_tree' must be a string or null.")
        ws_commit = data.get("workspace_commit")
        if ws_commit is not None and not isinstance(ws_commit, str):
            raise ValueError("CheckpointRecord 'workspace_commit' must be a string or null.")
        is_pre_rewind = data.get("is_pre_rewind", False)
        if not isinstance(is_pre_rewind, bool):
            raise ValueError("CheckpointRecord 'is_pre_rewind' must be a bool.")

        return cls(
            id=cp_id,
            created_at=created_at,
            label=label,
            message_count=msg_count,
            workspace_tree=ws_tree,
            workspace_commit=ws_commit,
            is_pre_rewind=is_pre_rewind,
        )


def _normalize_checkpoint_lookup(raw_id: str) -> str:
    stripped = raw_id.strip()
    if stripped.startswith("#"):
        stripped = stripped[1:].strip()
    if stripped.isdigit():
        num = int(stripped)
        if num >= 1:
            return f"cp-{num:04d}"
    return stripped


class CheckpointStore:
    """Persist indexed full conversation snapshots in session_dir/.state/checkpoints."""

    def __init__(self, session_dir: Path) -> None:
        self._session_dir = session_dir.resolve(strict=False)
        self._dir = self._session_dir / ".state" / "checkpoints"
        self._index_path = self._dir / "index.json"

    @property
    def checkpoint_dir(self) -> Path:
        """Directory holding checkpoint index and snapshot payloads."""
        return self._dir

    def _read_index(self) -> tuple[int, list[CheckpointRecord]]:
        if not self._index_path.exists():
            return 1, []
        data = _parse_json_object(self._index_path.read_bytes(), label="Checkpoint index")
        next_seq = require_int(data.get("next_seq", 1), "next_seq", min_value=1)
        raw_records = data.get("records", [])
        if not isinstance(raw_records, list):
            raise ValueError("Checkpoint index 'records' must be a list.")
        records: list[CheckpointRecord] = []
        for entry in raw_records:
            if not isinstance(entry, dict):
                raise ValueError("Checkpoint record must be a JSON object.")
            records.append(CheckpointRecord.from_dict(entry))
        return next_seq, records

    def save(
        self,
        items: Sequence[dict[str, Any]],
        *,
        label: str,
        workspace_tree: str | None = None,
        workspace_commit: str | None = None,
    ) -> CheckpointRecord:
        """Persist a validated message snapshot and append its metadata record.

        New records are never marked ``is_pre_rewind``: rewind is one-shot and no
        longer creates addressable undo checkpoints (issue #55). The field is kept
        on :class:`CheckpointRecord` only so legacy indexes still parse.
        """
        validated = _validate_items(items)
        next_seq, records = self._read_index()
        cp_id = f"cp-{next_seq:04d}"
        record = CheckpointRecord(
            id=cp_id,
            created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            label=_normalize_label(label),
            message_count=len(validated),
            workspace_tree=workspace_tree,
            workspace_commit=workspace_commit,
        )

        # Write payload before index so an interrupted write never creates dangling metadata.
        snapshot_path = self._dir / f"{cp_id}.json"
        atomic_write_bytes(snapshot_path, _serialize_json_bytes({"items": validated}))
        new_records = [*records, record]
        atomic_write_bytes(
            self._index_path,
            _serialize_json_bytes(
                {
                    "version": 1,
                    "next_seq": next_seq + 1,
                    "records": [r.to_dict() for r in new_records],
                }
            ),
        )
        return record

    def list_records(self) -> list[CheckpointRecord]:
        """Return saved checkpoint records in chronological order."""
        _, records = self._read_index()
        return records

    def get_record(self, checkpoint_id: str) -> CheckpointRecord:
        """Resolve a checkpoint record by exact id (cp-0001) or numeric shorthand (1, #1)."""
        normalized = _normalize_checkpoint_lookup(checkpoint_id)
        for record in self.list_records():
            if record.id == normalized:
                return record
        raise ValueError(f"Unknown checkpoint: {checkpoint_id!r}")

    def load_items(self, checkpoint_id: str) -> list[dict[str, Any]]:
        """Load and validate the conversation items saved under checkpoint_id."""
        record = self.get_record(checkpoint_id)
        snapshot_path = self._dir / f"{record.id}.json"
        if not snapshot_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint payload missing for {record.id}: {snapshot_path.as_posix()}"
            )
        try:
            data = _parse_json_object(snapshot_path.read_bytes(), label=f"Checkpoint {record.id}")
        except ValueError as exc:
            raise InvalidTranscriptError(str(exc)) from exc
        raw_items = data.get("items")
        if not isinstance(raw_items, list):
            raise InvalidTranscriptError(
                f"Checkpoint {record.id} must contain a list 'items' field."
            )
        return _validate_items(raw_items)

    def truncate_after(self, checkpoint_id: str) -> int:
        """Drop every record strictly after ``checkpoint_id`` and delete their payloads.

        Rewind is one-shot (issue #55): once the timeline is reverted to a target,
        the abandoned "future" checkpoints must not remain addressable, otherwise
        rewinding to one of them would silently undo the rewind. ``next_seq`` is
        preserved so ids are never reused. The index is rewritten first; payload
        files are removed afterwards, so an interrupted cleanup leaves harmless
        orphan payloads rather than dangling metadata. Returns the number of
        records removed.
        """
        target = self.get_record(checkpoint_id)
        next_seq, records = self._read_index()
        keep: list[CheckpointRecord] = []
        removed: list[CheckpointRecord] = []
        seen_target = False
        for record in records:
            if seen_target:
                removed.append(record)
            else:
                keep.append(record)
                if record.id == target.id:
                    seen_target = True
        if not removed:
            return 0
        atomic_write_bytes(
            self._index_path,
            _serialize_json_bytes(
                {
                    "version": 1,
                    "next_seq": next_seq,
                    "records": [r.to_dict() for r in keep],
                }
            ),
        )
        for record in removed:
            (self._dir / f"{record.id}.json").unlink(missing_ok=True)
        return len(removed)
