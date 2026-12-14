"""Built-in file tools: read_file, write_file, edit_file."""

from __future__ import annotations

from typing import Any

from lingagent.core.io import atomic_write_bytes, to_display_path
from lingagent.core.protocols import ToolContext
from lingagent.core.types import CancelledError, ToolResult

_DEFAULT_READ_LIMIT = 200
_READ_BUDGET_BYTES = 256 * 1024
_BINARY_SNIFF_BYTES = 8 * 1024
_UTF8_BOM = b"\xef\xbb\xbf"
# Reverse containment in the nearest-line hint is only trusted for lines long
# enough to be meaningful; short lines like ")" or "x" would false-positive.
_MIN_SIMILAR_LINE_CHARS = 4
# Single lines longer than this (minified JS, embedded base64) are tail-truncated
# so one dirty line cannot block the whole page; bash remains the escape hatch.
_MAX_LINE_CHARS = 2000


def _check_cancel(ctx: ToolContext) -> None:
    if ctx.cancel is not None and ctx.cancel.is_set():
        raise CancelledError("File tool cancelled")


def _sniff_binary(head: bytes) -> bool:
    return b"\x00" in head


class ReadFileTool:
    """Stream a text file window with line pagination and a strict byte budget."""

    name = "read_file"
    description = (
        "Read a UTF-8 text file with line pagination (default 200 lines, 256 KB per call). "
        "Each line is prefixed with its line number and a tab; never copy these prefixes "
        "into edit_file old_text. Single lines over 2000 chars are truncated with a marker. "
        "Returns a continuation hint when more content exists. "
        "Binary and non-UTF-8 files are rejected; use bash for those."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workdir."},
            "offset": {"type": "integer", "description": "1-based first line to read (default 1)."},
            "limit": {"type": "integer", "description": "Max lines to read (default 200)."},
        },
        "required": ["path"],
    }
    max_output_chars: int | None = None

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = ctx.check_read(args["path"])
        display = to_display_path(path, ctx.workdir)
        if not path.exists():
            return ToolResult(content=f"File not found: {display}", is_error=True)
        if path.is_dir():
            return ToolResult(
                content=f"Path is a directory, not a file: {display}", is_error=True
            )
        offset = args.get("offset", 1)
        limit = args.get("limit", _DEFAULT_READ_LIMIT)
        if offset < 1 or limit < 1:
            return ToolResult(
                content="offset and limit must be >= 1 (offset is 1-based).", is_error=True
            )
        with path.open("rb") as fh:
            if _sniff_binary(fh.read(_BINARY_SNIFF_BYTES)):
                return ToolResult(
                    content=f"Binary file detected (NUL bytes): {display}. Use bash to inspect it.",
                    is_error=True,
                )
        lines: list[str] = []
        used_bytes = 0
        has_more = False
        budget_hit = False
        last_lineno = 0
        try:
            with path.open("r", encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    _check_cancel(ctx)
                    last_lineno = lineno
                    if lineno < offset:
                        continue
                    if lineno >= offset + limit:
                        has_more = True  # peeked one extra line; never scan the whole file
                        break
                    body = line.rstrip("\n")
                    newline = line[len(body) :]
                    if len(body) > _MAX_LINE_CHARS:
                        body = (
                            body[:_MAX_LINE_CHARS]
                            + f"... [truncated; full line has {len(body)} chars, use bash to view]"
                        )
                    # The budget counts rendered bytes (prefix included), so the returned
                    # page stays within 256 KB; a single rendered line can never exceed it.
                    rendered = f"{lineno}\t{body}{newline}"
                    line_bytes = len(rendered.encode("utf-8"))
                    if used_bytes + line_bytes > _READ_BUDGET_BYTES:
                        budget_hit = True
                        break
                    lines.append(rendered)
                    used_bytes += line_bytes
        except UnicodeDecodeError:
            return ToolResult(
                content=(
                    f"File is not valid UTF-8: {display}. Encoding guessing is not supported; "
                    "use bash to convert or inspect it."
                ),
                is_error=True,
            )
        if not lines:
            # Only an empty file counts as "seen" here; a beyond-EOF offset on a
            # non-empty file showed the model nothing and must not mark it fresh.
            if last_lineno == 0:
                ctx.note_file_state(path)
            return ToolResult(
                content=f"[No lines to show: offset {offset} is beyond end of file.]",
            )
        end = offset + len(lines) - 1
        content = "".join(lines)
        if has_more or budget_hit:
            content += (
                f"\n[Showing lines {offset}-{end} (more lines available). "
                f"Pass offset={end + 1} to continue reading.]"
            )
        else:
            # Window reached EOF naturally: the last visited line number is the total.
            content += f"\n[Showing lines {offset}-{end} of {last_lineno} (end of file).]"
        ctx.note_file_state(path)
        return ToolResult(content=content)


class WriteFileTool:
    """Create or fully rewrite a UTF-8 file atomically, creating parent dirs."""

    name = "write_file"
    description = (
        "Create a new file or fully rewrite an existing one (UTF-8, atomic write). "
        "Parent directories are created automatically. Existing files must be read with "
        "read_file first; rewrites are rejected if the file changed since the last read. "
        "Prefer edit_file for partial changes."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workdir."},
            "content": {"type": "string", "description": "Full file content to write."},
        },
        "required": ["path", "content"],
    }
    max_output_chars: int | None = None

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = ctx.check_write(args["path"])
        display = to_display_path(target, ctx.workdir)
        if target.is_dir():
            return ToolResult(
                content=f"Path is a directory, not a file: {display}", is_error=True
            )
        if target.exists():
            status = ctx.file_state_status(target)
            if status == "unseen":
                return ToolResult(
                    content=(
                        f"File already exists and has not been read: {display}. "
                        "Use read_file first, or edit_file for partial changes."
                    ),
                    is_error=True,
                )
            if status == "stale":
                return ToolResult(
                    content=(
                        f"File changed since it was last read: {display}. "
                        "Use read_file again to refresh before rewriting."
                    ),
                    is_error=True,
                )
        data = args["content"].encode("utf-8")
        atomic_write_bytes(target, data)
        ctx.note_file_state(target)
        return ToolResult(content=f"Wrote {len(data)} bytes to {display}")


class EditFileTool:
    """Replace an exact unique match, preserving original line endings and BOM."""

    name = "edit_file"
    description = (
        "Replace an exact text match in a UTF-8 file. old_text must match exactly once "
        "unless replace_all=true; include surrounding context lines to disambiguate. "
        "Read the file with read_file first; edits are rejected if the file changed since "
        "the last read. Never include read_file's line-number prefixes in old_text. "
        "Original line endings (CRLF/LF) and UTF-8 BOM are preserved. "
        "Binary and non-UTF-8 files are rejected."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workdir."},
            "old_text": {
                "type": "string",
                "description": "Exact text to replace (must be unique unless replace_all=true).",
            },
            "new_text": {"type": "string", "description": "Replacement text."},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of requiring a unique match.",
            },
        },
        "required": ["path", "old_text", "new_text"],
    }
    max_output_chars: int | None = None

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = ctx.check_write(args["path"])
        display = to_display_path(target, ctx.workdir)
        old_text: str = args["old_text"]
        new_text: str = args["new_text"]
        if old_text == "":
            return ToolResult(content="old_text must be non-empty.", is_error=True)
        if not target.exists():
            return ToolResult(content=f"File not found: {display}", is_error=True)
        if target.is_dir():
            return ToolResult(
                content=f"Path is a directory, not a file: {display}", is_error=True
            )
        raw = target.read_bytes()
        if _sniff_binary(raw[:_BINARY_SNIFF_BYTES]):
            return ToolResult(
                content=f"Binary file detected (NUL bytes): {display}. Use bash to modify it.",
                is_error=True,
            )
        has_bom = raw.startswith(_UTF8_BOM)
        if has_bom:
            raw = raw[len(_UTF8_BOM) :]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ToolResult(
                content=(
                    f"File is not valid UTF-8: {display}. Encoding guessing is not supported; "
                    "use bash to convert or modify it."
                ),
                is_error=True,
            )
        status = ctx.file_state_status(target)
        if status == "unseen":
            return ToolResult(
                content=(
                    f"File has not been read in this session: {display}. "
                    "Use read_file first to see its current content."
                ),
                is_error=True,
            )
        if status == "stale":
            return ToolResult(
                content=(
                    f"File changed since it was last read: {display}. "
                    "Use read_file again to refresh before editing."
                ),
                is_error=True,
            )
        replace_all: bool = args.get("replace_all", False)
        uses_crlf = "\r\n" in text
        normalized = text.replace("\r\n", "\n")
        old_n = old_text.replace("\r\n", "\n")
        new_n = new_text.replace("\r\n", "\n")
        # Compare after normalization: a CRLF-only "change" is still a no-op.
        if old_n == new_n:
            return ToolResult(
                content="new_text is identical to old_text (no change).", is_error=True
            )
        count = normalized.count(old_n)
        if count == 0:
            hint = ""
            first_line = old_n.split("\n", 1)[0].strip()
            if first_line:
                for lineno, line in enumerate(normalized.split("\n"), start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if first_line in line or (
                        len(stripped) >= _MIN_SIMILAR_LINE_CHARS and stripped in first_line
                    ):
                        hint = (
                            f" Nearest line with similar content: line {lineno} "
                            "(check indentation/whitespace)."
                        )
                        break
            return ToolResult(
                content=(
                    f"No exact match found in {display}. Read the file first to verify the "
                    f"current content.{hint}"
                ),
                is_error=True,
            )
        if count > 1 and not replace_all:
            line_numbers: list[str] = []
            start = 0
            while True:
                idx = normalized.find(old_n, start)
                if idx == -1:
                    break
                line_numbers.append(str(normalized[:idx].count("\n") + 1))
                start = idx + 1
            return ToolResult(
                content=(
                    f"Found {count} matches at lines {', '.join(line_numbers)} in {display}. "
                    "Add more surrounding context lines to make old_text unique, "
                    "or pass replace_all=true to replace every occurrence."
                ),
                is_error=True,
            )
        old_lines = max(len(old_n.splitlines()), 1)
        new_lines = len(new_n.splitlines())
        if replace_all:
            replaced = normalized.replace(old_n, new_n)
            summary = f"{count} occurrences replaced ({old_lines} -> {new_lines} lines each)"
        else:
            idx = normalized.index(old_n)
            start_line = normalized[:idx].count("\n") + 1
            replaced = normalized.replace(old_n, new_n, 1)
            end_line = start_line + old_lines - 1
            summary = f"lines {start_line}-{end_line} replaced ({old_lines} -> {new_lines} lines)"
        if uses_crlf:
            replaced = replaced.replace("\n", "\r\n")
        data = replaced.encode("utf-8")
        if has_bom:
            data = _UTF8_BOM + data
        atomic_write_bytes(target, data)
        ctx.note_file_state(target)
        return ToolResult(content=f"Edited {display}: {summary}.")
