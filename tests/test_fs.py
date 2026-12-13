"""Unit tests for lingagent.tools.fs (read_file / write_file / edit_file)."""

from __future__ import annotations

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


# --- read_file ---


def test_read_pagination_and_continuation_hint(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", "".join(f"line{i}\n" for i in range(1, 101)).encode())
    result = ReadFileTool().execute({"path": "a.txt", "offset": 10, "limit": 5}, ctx)
    assert not result.is_error
    assert result.content.startswith("line10\n")
    assert "line14\n" in result.content
    assert "line15" not in result.content.split("[Showing")[0]
    assert "Pass offset=15 to continue reading." in result.content


def test_read_exact_window_reports_eof_total(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\nl2\nl3\n")
    result = ReadFileTool().execute({"path": "a.txt", "offset": 2, "limit": 2}, ctx)
    assert "l2\nl3\n" in result.content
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


def test_read_first_line_exceeds_budget(ctx: ToolContext) -> None:
    _write(ctx.workdir, "min.js", b"x" * (300 * 1024) + b"\n")
    result = ReadFileTool().execute({"path": "min.js"}, ctx)
    assert result.is_error
    assert "256 KB" in result.content
    assert "bash" in result.content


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
    result = EditFileTool().execute(
        {"path": "a.py", "old_text": "return 1", "new_text": "return 2"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "a.py").read_bytes() == b"def f():\n    return 2\n"
    assert "lines 2-2 replaced (1 -> 1 lines)" in result.content


def test_edit_preserves_crlf_and_bom(ctx: ToolContext) -> None:
    _write(ctx.workdir, "win.txt", b"\xef\xbb\xbfline1\r\nline2\r\n")
    result = EditFileTool().execute(
        {"path": "win.txt", "old_text": "line2", "new_text": "lineX"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "win.txt").read_bytes() == b"\xef\xbb\xbfline1\r\nlineX\r\n"


def test_edit_old_text_with_crlf_matches_crlf_file(ctx: ToolContext) -> None:
    _write(ctx.workdir, "win.txt", b"a\r\nb\r\nc\r\n")
    result = EditFileTool().execute(
        {"path": "win.txt", "old_text": "a\r\nb", "new_text": "a\r\nB"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "win.txt").read_bytes() == b"a\r\nB\r\nc\r\n"


def test_edit_multiline_replacement_summary(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"l1\nl2\nl3\nl4\n")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "l2\nl3", "new_text": "x\ny\nz"}, ctx
    )
    assert not result.is_error
    assert (ctx.workdir / "a.txt").read_bytes() == b"l1\nx\ny\nz\nl4\n"
    assert "lines 2-3 replaced (2 -> 3 lines)" in result.content


def test_edit_not_found_with_nearest_line_hint(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.py", b"def f():\n    return 1\n")
    result = EditFileTool().execute(
        {"path": "a.py", "old_text": "return 1  # typo", "new_text": "x"}, ctx
    )
    assert result.is_error
    assert "No exact match" in result.content
    assert "line 2" in result.content


def test_edit_multiple_matches_reports_lines(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"dup\nmid\ndup\nend\ndup\n")
    result = EditFileTool().execute(
        {"path": "a.txt", "old_text": "dup", "new_text": "x"}, ctx
    )
    assert result.is_error
    assert "Found 3 matches at lines 1, 3, 5" in result.content


def test_edit_noop_guards(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"content\n")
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
    result = EditFileTool().execute(
        {"path": "win.txt", "old_text": "a\r\nb", "new_text": "a\nb"}, ctx
    )
    assert result.is_error
    assert "no change" in result.content
    assert (ctx.workdir / "win.txt").read_bytes() == b"a\r\nb\r\n"


def test_edit_hint_ignores_short_lines(ctx: ToolContext) -> None:
    _write(ctx.workdir, "a.txt", b"x\n)\nreal content line\n")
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
