"""Content-addressed wire tracing with lossless request reconstruction and fan-out sinks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from lingagent.core.io import atomic_write_bytes
from lingagent.core.protocols import TraceSink
from lingagent.core.types import AgentEvent, LLMResponse

_BLOBS_FILE = "blobs.jsonl"
_REQUESTS_FILE = "requests.jsonl"
_RESPONSES_FILE = "responses.jsonl"
_EDITS_FILE = "edits.jsonl"
_EVENTS_FILE = "events.jsonl"


def _json_default(obj: Any) -> Any:
    """Convert Path and dataclass instances (Usage, etc.) into JSON-friendly values."""
    if isinstance(obj, Path):
        return obj.as_posix()
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_json_default
    )


def _content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    # newline="\n" keeps the logs pure LF on Windows (text mode defaults to CRLF there).
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def _read_jsonl(path: Path, *, repair_torn_tail: bool = False) -> list[dict[str, Any]]:
    """Read an append-only JSONL log, tolerating a torn final line from a crash mid-append.

    A malformed earlier line still raises: only the tail may be crash damage. With
    ``repair_torn_tail`` the valid prefix is atomically rewritten (with a trailing
    newline) so later appends cannot glue onto the damaged tail.
    """
    if not path.is_file():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    valid_end = 0
    for idx, raw in enumerate(lines):
        if not raw.strip():
            valid_end += len(raw)
            continue
        try:
            record = json.loads(raw.decode("utf-8"))
            if not isinstance(record, dict):
                raise ValueError("record is not a JSON object")
        except (UnicodeDecodeError, ValueError) as exc:
            if idx == len(lines) - 1:
                break  # Torn tail: earlier records stay valid.
            raise ValueError(f"{path.name}: corrupt record at line {idx + 1}") from exc
        records.append(record)
        valid_end += len(raw)
    if repair_torn_tail:
        if valid_end != len(data):
            atomic_write_bytes(path, data[:valid_end])
        elif data and not data.endswith(b"\n"):
            atomic_write_bytes(path, data + b"\n")
    return records


def _resolve_message_hashes(entry: dict[str, Any], requests: Sequence[dict[str, Any]]) -> list[str]:
    """Expand a prefix-incremental request entry into its full message hash sequence."""
    if "message_hashes" in entry:
        return list(entry["message_hashes"])
    by_seq = {record["seq"]: record for record in requests}
    chain: list[dict[str, Any]] = []
    visited: set[int] = set()
    cursor = entry
    while "message_hashes" not in cursor:
        seq = cursor["seq"]
        if seq in visited:
            raise ValueError(f"cyclic prev_seq chain at seq {seq}")
        visited.add(seq)
        chain.append(cursor)
        prev_seq = cursor["prev_seq"]
        if prev_seq not in by_seq:
            raise ValueError(f"prev_seq {prev_seq} not found for seq {seq}")
        cursor = by_seq[prev_seq]
    hashes = list(cursor["message_hashes"])
    for link in reversed(chain):
        hashes = hashes[: link["shared_prefix_len"]] + list(link["appended_hashes"])
    return hashes


class CallTrace:
    """Lossless wire recorder: content-addressed blobs plus prefix-incremental requests."""

    def __init__(self, trace_dir: Path) -> None:
        self._dir = trace_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        # Repair crash-damaged tails on every log before appending to it again.
        self._blob_hashes: set[str] = {
            blob["hash"] for blob in _read_jsonl(self._dir / _BLOBS_FILE, repair_torn_tail=True)
        }
        requests = _read_jsonl(self._dir / _REQUESTS_FILE, repair_torn_tail=True)
        for name in (_RESPONSES_FILE, _EDITS_FILE, _EVENTS_FILE):
            _read_jsonl(self._dir / name, repair_torn_tail=True)
        self._seq = requests[-1]["seq"] + 1 if requests else 0
        self._prev_seq: int | None = None
        self._prev_hashes: list[str] | None = None
        if requests:
            last = requests[-1]
            self._prev_seq = last["seq"]
            self._prev_hashes = _resolve_message_hashes(last, requests)

    def _store_blob(self, value: Any) -> str:
        digest = _content_hash(value)
        if digest not in self._blob_hashes:
            _append_jsonl(self._dir / _BLOBS_FILE, {"hash": digest, "value": value})
            self._blob_hashes.add(digest)
        return digest

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
        hashes = [self._store_blob(message) for message in body[messages_key]]
        top_fields = [
            [key, self._store_blob(value)] for key, value in body.items() if key != messages_key
        ]
        entry: dict[str, Any] = {
            "seq": self._seq,
            "messages_key": messages_key,
            "top_fields": top_fields,
        }
        prev = self._prev_hashes
        shared = 0
        if prev is not None:
            for old, new in zip(prev, hashes, strict=False):
                if old != new:
                    break
                shared += 1
        # The transient status line rides on the last user/tool message and moves each
        # turn, so the previous tail message legitimately differs: allow the last prev
        # message to change while everything before it stays a shared prefix.
        if prev is not None and shared > 0 and shared >= len(prev) - 1 and len(hashes) >= len(prev):
            entry["prev_seq"] = self._prev_seq
            entry["shared_prefix_len"] = shared
            entry["appended_hashes"] = hashes[shared:]
        else:
            # First request or a deeper prefix change: degrade to a full hash sequence.
            entry["message_hashes"] = hashes
        _append_jsonl(self._dir / _REQUESTS_FILE, entry)
        self._prev_seq = self._seq
        self._prev_hashes = hashes
        self._seq += 1

    def on_response(self, response: LLMResponse) -> None:
        _append_jsonl(
            self._dir / _RESPONSES_FILE,
            {
                "message": response.message.to_dict(),
                "usage": asdict(response.usage),
                "finish_reason": response.finish_reason,
                "model": response.model,
                "raw_response": response.raw_response,
            },
        )

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        _append_jsonl(
            self._dir / _EDITS_FILE,
            {"kind": kind, "before": before, "after": after, "meta": meta},
        )

    def on_event(self, event: AgentEvent) -> None:
        _append_jsonl(
            self._dir / _EVENTS_FILE,
            {
                "type": event.type,
                "turn": event.turn,
                "timestamp": event.timestamp,
                "data": event.data,
            },
        )


def reconstruct_request(trace_dir: Path, seq: int) -> dict[str, Any]:
    """Rebuild the exact wire body recorded at ``seq`` from blobs and the request index."""
    blobs = {blob["hash"]: blob["value"] for blob in _read_jsonl(trace_dir / _BLOBS_FILE)}
    requests = _read_jsonl(trace_dir / _REQUESTS_FILE)
    entry = next((record for record in requests if record["seq"] == seq), None)
    if entry is None:
        raise ValueError(f"seq {seq} not found among {len(requests)} recorded requests")
    hashes = _resolve_message_hashes(entry, requests)
    body: dict[str, Any] = {key: blobs[digest] for key, digest in entry["top_fields"]}
    body[entry["messages_key"]] = [blobs[digest] for digest in hashes]
    return body


class CompositeTraceSink:
    """Fan-out TraceSink isolating per-sink OSError so one bad sink cannot stop the others."""

    def __init__(
        self,
        sinks: Sequence[TraceSink],
        *,
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        self._sinks = tuple(sinks)
        self._on_warning = on_warning

    def _warn(self, message: str) -> None:
        if self._on_warning is not None:
            self._on_warning(message)
        else:
            sys.stderr.write(f"[trace] {message}\n")

    def _forward(self, method: str, *args: Any) -> None:
        for sink in self._sinks:
            try:
                getattr(sink, method)(*args)
            except OSError as exc:
                self._warn(f"{type(sink).__name__}.{method} failed: {exc}")

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
        self._forward("on_wire_request", body, messages_key)

    def on_response(self, response: LLMResponse) -> None:
        self._forward("on_response", response)

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        self._forward("on_edit", kind, before, after, meta)

    def on_event(self, event: AgentEvent) -> None:
        self._forward("on_event", event)
