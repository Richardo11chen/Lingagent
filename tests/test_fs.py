"""Unit tests for lingagent.tools.fs (read_file / write_file / edit_file)."""

from __future__ import annotations

import os
from pathlib import Path
import threading

import pytest

from lingagent.core.io import PathAccessError, PathPolicy
from lingagent.core.types import CancelledError
from lingagent.tools.fs import EditFileTool, ReadFileTool, WriteFileTool
from lingagent.tools.registry import ToolContext


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    workdir = tmp_path / "work"
    workdir.mkdir()
    policy = PathPolicy.from_dirs(workdir)
    return ToolContext(workdir=workdir, policy=policy, output_dir=tmp_path / "outputs")


def _write(workdir: Path, name: str, data: bytes) -> Path:
    target = workdir / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def _read(ctx: ToolContext, name: str) -> None:
    result = ReadFileTool().execute({"path": name}, ctx)
    assert not result.is_error


# --- read_file ---


def test_read_pagination_and_continuation_hint(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", "".join(f"line{i}\n" for i in range(1, 101)).encode())
    result = ReadFileTool().execute({"path": "a.txt", "offset": 10, "limit": 5}, ctx)
    assert not result.is_error
    assert result.content.startswith("10\tline10\n")
    assert "14\tline14\n" in result.content
    assert "line15" not in result.content.split("[Showing")[0]
    assert "Pass offset=15 to continue reading." in result.content


def test_read_exact_window_reports_eof_total(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\nl2\nl3\n")
    result = ReadFileTool().execute({"path": "a.txt", "offset": 2, "limit": 2}, ctx)
    assert "2\tl2\n3\tl3\n" in result.content
    assert "of 3 (end of file)" in result.content


def test_read_offset_beyond_eof(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\n")
    result = ReadFileTool().execute({"path": "a.txt", "offset": 50}, ctx)
    assert "beyond end of file" in result.content


def test_read_invalid_offset_or_limit(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\n")
    assert ReadFileTool().execute({"path": "a.txt", "offset": 0}, ctx).is_error
    assert ReadFileTool().execute({"path": "a.txt", "limit": 0}, ctx).is_error


def test_read_missing_file_and_directory(ctx: ToolContext) -> None:
    assert ReadFileTool().execute({"path": "nope.txt"}, ctx).is_error
    (ctx.workdir / "sub").mkdir()
    result = ReadFileTool().execute({"path": "sub"}, ctx)
    assert result.is_error
    assert "directory" in result.content


def test_read_rejects_binary_and_non_utf8(ctx: ToolContext) -> None:
    _write(ctx.workdir, "bin.dat", b"\x00\x01\x02")
    result = ReadFileTool().execute({"path": "bin.dat"}, ctx)
    assert result.is_error
    assert "Binary" in result.content

    _write(ctx.workdir, "gbk.txt", "中文".encode("gbk"))
    result = ReadFileTool().execute({"path": "gbk.txt"}, ctx)
    assert result.is_error
    assert "UTF-8" in result.content


def test_read_single_huge_line_truncated_not_blocked(ctx: ToolContext) -> None:
    # A 300 KB minified line used to block the whole page; now it is tail-truncated.
    _write(ctx.workdir, "min.js", b"x" * (300 * 1024) + b"\nshort tail\n")
    result = ReadFileTool().execute({"path": "min.js"}, ctx)
    assert not result.is_error
    assert "truncated; full line has 307200 chars" in result.content
    assert "2\tshort tail" in result.content
    assert len(result.content) < 4000


def test_read_budget_truncation_with_hint(ctx: ToolContext) -> None:
    line = "y" * 1023 + "\n"  # 1 KB per line
    _write(ctx.workdir, "big.log", (line * 400).encode())  # 400 KB > 256 KB budget
    result = ReadFileTool().execute({"path": "big.log", "limit": 400}, ctx)
    assert not result.is_error
    assert "more lines available" in result.content
    assert len(result.content.encode("utf-8")) <= 256 * 1024 + 200


def test_read_outside_whitelist_denied(ctx: ToolContext) -> None:
    outside = ctx.workdir.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(PathAccessError):
        ReadFileTool().execute({"path": str(outside)}, ctx)


def test_read_cancel_propagates(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\nl2\nl3\n")
    ctx.cancel = threading.Event()
    ctx.cancel.set()
    with pytest.raises(CancelledError):
        ReadFileTool().execute({"path": "a.txt"}, ctx)


# --- write_file ---


def test_write_creates_parents_and_reports_summary(ctx: ToolContext) -> None:
    result = WriteFileTool().execute({"path": "deep/dir/new.txt", "content": "héllo"}, ctx)
    assert not result.is_error
    target = ctx.workdir / "deep" / "dir" / "new.txt"
    assert target.read_text(encoding="utf-8") == "héllo"
    assert result.content == f"Wrote {len('héllo'.encode())} bytes to deep/dir/new.txt"


def test_write_outside_whitelist_denied(ctx: ToolContext) -> None:
    with pytest.raises(PathAccessError):
        WriteFileTool().execute(
            {"path": str(ctx.workdir.parent / "evil.txt"), "content": "x"}, ctx
        )


# --- edit_file ---


def test_edit_unique_match_and_line_summary(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.py", b"def f():\n    return 1\n")
    _read(ctx, "a.py")
    result = EditFileTool().execute(
        {"path": "a.py", "old_text": "return 1", "new_text": "return 2"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "a.py").read_bytes() == b"def f():\n    return 2\n"
    assert "lines 2-2 replaced (1 -> 1 lines)" in result.content


def test_edit_preserves_crlf_and_bom(ctx: ToolContext) -> None:
    _write(ctx.workdir, "win.txt", b"\xef\xbb\xbfline1\r\nline2\r\n")
    _read(ctx, "win.txt")
    result = EditFileTool().execute(
        {"path": "win.txt", "old_text": "line2", "new_text": "lineX"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "win.txt").read_bytes() == b"\xef\xbb\xbfline1\r\nlineX\r\n"


def test_edit_old_text_with_crlf_matches_crlf_file(ctx: ToolContext) -> None:
    _write(ctx.workdir, "win.txt", b"a\r\nb\r\nc\r\n")
    _read(ctx, "win.txt")
    result = EditFileTool().execute(
        {"path": "win.txt", "old_text": "a\r\nb", "new_text": "a\r\nB"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "win.txt").read_bytes() == b"a\r\nB\r\nc\r\n"


def test_edit_multiline_replacement_summary(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\nl2\nl3\nl4\n")
    _read(ctx, "a.txt")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "l2\nl3", "new_text": "x\ny\nz"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "a.txt").read_bytes() == b"l1\nx\ny\nz\nl4\n"
    assert "lines 2-3 replaced (2 -> 3 lines)" in result.content


def test_edit_not_found_with_nearest_line_hint(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.py", b"def f():\n    return 1\n")
    _read(ctx, "a.py")
    result = EditFileTool().execute(
        {"path": "a.py", "old_text": "return 1  # typo", "new_text": "x"}, ctx
    )
    assert result.is_error
    assert "No exact match" in result.content
    assert "line 2" in result.content


def test_edit_multiple_matches_reports_lines(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"dup\nmid\ndup\nend\ndup\n")
    _read(ctx, "a.txt")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "dup", "new_text": "x"}, ctx
    )
    assert result.is_error
    assert "Found 3 matches at lines 1, 3, 5" in result.content
    assert "replace_all=true" in result.content


def test_edit_noop_guards(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"content\n")
    _read(ctx, "a.txt")
    assert EditFileTool().execute(
        {"path": "a.txt", "old_text": "", "new_text": "x"}, ctx
    ).is_error
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "content", "new_text": "content"}, ctx
    )
    assert result.is_error
    assert "no change" in result.content


def test_edit_rejects_binary_non_utf8_and_missing(ctx: ToolContext) -> None:
    _write(ctx.workdir, "bin.dat", b"\x00abc")
    assert EditFileTool().execute(
        {"path": "bin.dat", "old_text": "abc", "new_text": "x"}, ctx
    ).is_error
    _write(ctx.workdir, "gbk.txt", "中文".encode("gbk"))
    result = EditFileTool().execute(
        {"path": "gbk.txt", "old_text": "x", "new_text": "y"}, ctx
    )
    assert result.is_error
    assert "UTF-8" in result.content
    assert EditFileTool().execute(
        {"path": "nope.txt", "old_text": "a", "new_text": "b"}, ctx
    ).is_error


def test_edit_outside_whitelist_denied(ctx: ToolContext) -> None:
    with pytest.raises(PathAccessError):
        EditFileTool().execute(
            {"path": str(ctx.workdir.parent / "evil.txt"), "old_text": "a", "new_text": "b"},
            ctx,
        )

def test_edit_crlf_only_change_is_noop(ctx: ToolContext) -> None:
    _write(ctx.workdir, "win.txt", b"a\r\nb\r\n")
    _read(ctx, "win.txt")
    result = EditFileTool().execute(
        {"path": "win.txt", "old_text": "a\r\nb", "new_text": "a\nb"}, ctx
    )
    assert result.is_error
    assert "no change" in result.content
    assert (ctx.workdir / "win.txt").read_bytes() == b"a\r\nb\r\n"


def test_edit_hint_ignores_short_lines(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"x\n)\nreal content line\n")
    _read(ctx, "a.txt")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "missing text", "new_text": "y"}, ctx
    )
    assert result.is_error
    assert "Nearest" not in result.content


def test_write_and_edit_reject_directory(ctx: ToolContext) -> None:
    (ctx.workdir / "sub").mkdir()
    result = WriteFileTool().execute({"path": "sub", "content": "x"}, ctx)
    assert result.is_error
    assert "directory" in result.content
    result = EditFileTool().execute({"path": "sub", "old_text": "a", "new_text": "b"}, ctx)
    assert result.is_error
    assert "directory" in result.content


# --- tier-1 evolution (issue #11): replace_all / stale-read guard ---


def test_read_long_line_between_short_lines(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"head\n" + b"z" * 5000 + b"\ntail\n")
    result = ReadFileTool().execute({"path": "a.txt"}, ctx)
    assert not result.is_error
    assert "1\thead\n" in result.content
    assert "truncated; full line has 5000 chars" in result.content
    assert "3\ttail\n" in result.content


def test_edit_replace_all_replaces_every_occurrence(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"dup\nmid\ndup\nend\ndup\n")
    _read(ctx, "a.txt")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "dup", "new_text": "x", "replace_all": True}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "a.txt").read_bytes() == b"x\nmid\nx\nend\nx\n"
    assert "3 occurrences replaced" in result.content


def test_edit_replace_all_still_requires_a_match(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"content\n")
    _read(ctx, "a.txt")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "missing", "new_text": "x", "replace_all": True}, ctx
    )
    assert result.is_error
    assert "No exact match" in result.content


def test_edit_replace_all_preserves_crlf_and_bom(ctx: ToolContext) -> None:
    _write(ctx.workdir, "win.txt", b"\xef\xbb\xbfdup\r\ndup\r\n")
    _read(ctx, "win.txt")
    result = EditFileTool().execute(
        {"path": "win.txt", "old_text": "dup", "new_text": "x", "replace_all": True}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "win.txt").read_bytes() == b"\xef\xbb\xbfx\r\nx\r\n"


def test_edit_requires_prior_read(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"content\n")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "content", "new_text": "x"}, ctx
    )
    assert result.is_error
    assert "has not been read" in result.content
    assert (ctx.workdir / "a.txt").read_bytes() == b"content\n"


def test_edit_rejects_stale_file_until_reread(ctx: ToolContext) -> None:
    target = _write(ctx.workdir, "a.txt", b"v1\n")
    _read(ctx, "a.txt")
    # Simulate bash / an external process rewriting the file behind the model's back.
    target.write_bytes(b"v2 changed\n")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "v1", "new_text": "x"}, ctx
    )
    assert result.is_error
    assert "changed since it was last read" in result.content
    _read(ctx, "a.txt")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "v2 changed", "new_text": "v3"}, ctx
    )
    assert not result.is_error


def test_edit_stale_even_when_size_unchanged(ctx: ToolContext) -> None:
    target = _write(ctx.workdir, "a.txt", b"aaaa\n")
    _read(ctx, "a.txt")
    before_mtime_ns = target.stat().st_mtime_ns
    target.write_bytes(b"bbbb\n")  # same size; mtime_ns must still catch it
    # Advance mtime explicitly: coarse clock ticks (Linux 1-4ms, NTFS ~15.6ms)
    # could otherwise land both writes in the same tick and flake the test.
    os.utime(target, ns=(target.stat().st_atime_ns, before_mtime_ns + 1_000_000))
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "aaaa", "new_text": "x"}, ctx
    )
    assert result.is_error
    assert "changed since" in result.content


def test_successive_edits_stay_fresh(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"one two\n")
    _read(ctx, "a.txt")
    assert not EditFileTool().execute(
        {"path": "a.txt", "old_text": "one", "new_text": "1"}, ctx
    ).is_error
    assert not EditFileTool().execute(
        {"path": "a.txt", "old_text": "two", "new_text": "2"}, ctx
    ).is_error
    assert (ctx.workdir / "a.txt").read_bytes() == b"1 2\n"


def test_write_existing_file_requires_prior_read(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"content\n")
    result = WriteFileTool().execute({"path": "a.txt", "content": "blind overwrite"}, ctx)
    assert result.is_error
    assert "has not been read" in result.content
    assert (ctx.workdir / "a.txt").read_bytes() == b"content\n"


def test_write_rejects_stale_file(ctx: ToolContext) -> None:
    target = _write(ctx.workdir, "a.txt", b"v1\n")
    _read(ctx, "a.txt")
    before_mtime_ns = target.stat().st_mtime_ns
    target.write_bytes(b"v2\n")  # same size; force a distinct mtime to avoid clock-tick flakes
    os.utime(target, ns=(target.stat().st_atime_ns, before_mtime_ns + 1_000_000))
    result = WriteFileTool().execute({"path": "a.txt", "content": "rewrite"}, ctx)
    assert result.is_error
    assert "changed since" in result.content


def test_write_then_edit_without_reread(ctx: ToolContext) -> None:
    assert not WriteFileTool().execute({"path": "new.txt", "content": "hello\n"}, ctx).is_error
    result = EditFileTool().execute(
        {"path": "new.txt", "old_text": "hello", "new_text": "world"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "new.txt").read_bytes() == b"world\n"


def test_read_beyond_eof_does_not_mark_seen(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\nl2\n")
    result = ReadFileTool().execute({"path": "a.txt", "offset": 99}, ctx)
    assert not result.is_error
    assert "beyond end of file" in result.content
    edit = EditFileTool().execute({"path": "a.txt", "old_text": "l1", "new_text": "x"}, ctx)
    assert edit.is_error
    assert "has not been read" in edit.content


def test_read_empty_file_marks_seen(ctx: ToolContext) -> None:
    _write(ctx.workdir, "empty.txt", b"")
    assert not ReadFileTool().execute({"path": "empty.txt"}, ctx).is_error
    assert not WriteFileTool().execute({"path": "empty.txt", "content": "x"}, ctx).is_error
