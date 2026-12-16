"""Unit tests for lingagent.core.io."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat

import pytest

import lingagent.core.io as io_mod
from lingagent.core.io import (
    PathAccessError,
    PathPolicy,
    atomic_write_bytes,
    normalize_msys_path,
    paths_overlap,
    resolve_path,
    to_display_path,
    truncate_middle,
)
from lingagent.core.types import LingAgentError


def test_normalize_msys_path() -> None:
    assert normalize_msys_path("/d/project/a.py", is_windows=True) == r"D:\project\a.py"
    assert normalize_msys_path("/c", is_windows=True) == "C:\\"
    assert normalize_msys_path("/c/", is_windows=True) == "C:\\"
    assert normalize_msys_path("/dev/null", is_windows=True) == "/dev/null"
    assert normalize_msys_path("/d/project/a.py", is_windows=False) == "/d/project/a.py"


def test_resolve_path_and_display_path(tmp_path: Path) -> None:
    workdir = tmp_path / "repo"
    workdir.mkdir()
    nested = workdir / "src" / "app.py"
    assert resolve_path("src/app.py", workdir) == nested.resolve(strict=False)
    assert to_display_path(nested, workdir) == "src/app.py"

    outside = tmp_path / "other" / "file.txt"
    assert to_display_path(outside, workdir) == outside.resolve(strict=False).as_posix()

    if os.name == "nt":
        assert resolve_path("/d/project/a.py", workdir, is_windows=True) == Path(
            r"D:\project\a.py"
        ).resolve(strict=False)
    else:
        assert normalize_msys_path("/d/project/a.py", is_windows=True) == r"D:\project\a.py"


def test_path_policy_traversal_and_whitelist(tmp_path: Path) -> None:
    workdir = tmp_path / "workdir"
    output_dir = tmp_path / "log" / "outputs"
    session_dir = tmp_path / ".state"
    workdir.mkdir()
    output_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    policy = PathPolicy.from_dirs(
        workdir,
        output_dir=output_dir,
        session_dir=session_dir,
        expose_transcript_path=True,
    )

    # Inside workdir: readable and writable
    assert policy.check_read("src/a.py") == (workdir / "src" / "a.py").resolve(strict=False)
    assert policy.check_write("src/a.py") == (workdir / "src" / "a.py").resolve(strict=False)

    # Path traversal blocked
    with pytest.raises(PathAccessError) as exc_info:
        policy.check_read("../outside.txt")
    assert isinstance(exc_info.value, PermissionError)
    assert isinstance(exc_info.value, LingAgentError)
    # The model-facing message must identify the denied path, not just the type.
    assert "../outside.txt" in str(exc_info.value)

    with pytest.raises(PathAccessError) as exc_info:
        policy.check_write("../outside.txt")
    assert "../outside.txt" in str(exc_info.value)

    # output_dir is readable, not writable
    out_log = output_dir / "cmd_0001.log"
    assert policy.check_read(out_log) == out_log.resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy.check_write(out_log)

    # expose_transcript_path=True grants R/W ONLY to transcript.json;
    # .state/ and sibling files in session_dir stay completely invisible (unreadable & unwritable)
    transcript = session_dir / "transcript.json"
    last_good = session_dir / ".state" / "transcript.last_good.json"
    sibling = session_dir / "other.json"
    assert policy.check_read(transcript) == transcript.resolve(strict=False)
    assert policy.check_write(transcript) == transcript.resolve(strict=False)
    for hidden in (last_good, sibling):
        with pytest.raises(PathAccessError):
            policy.check_read(hidden)
        with pytest.raises(PathAccessError):
            policy.check_write(hidden)


def test_path_policy_rejects_overlapping_runtime_dirs(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    workdir = parent / "workdir"
    workdir.mkdir(parents=True)

    # output_dir inside workdir, equal to workdir, or containing workdir
    for bad_output in (workdir / "log" / "outputs", workdir, parent):
        with pytest.raises(ValueError, match="output_dir"):
            PathPolicy.from_dirs(workdir, output_dir=bad_output)
        with pytest.raises(ValueError, match="output_dir"):
            PathPolicy.from_dirs(workdir, output_dir=bad_output, allow_outside_workdir=True)

    # session_dir inside workdir, equal to workdir, or containing workdir
    for bad_session in (workdir / ".state", workdir, parent):
        with pytest.raises(ValueError, match="session_dir"):
            PathPolicy.from_dirs(workdir, session_dir=bad_session)
        with pytest.raises(ValueError, match="session_dir"):
            PathPolicy.from_dirs(workdir, session_dir=bad_session, allow_outside_workdir=True)

    # output_dir must not equal/contain session_dir or overlap session_dir/.state
    runtime = tmp_path / "runtime"
    session_dir = runtime / "s1"
    for allow_outside in (False, True):
        for bad_output in (
            session_dir,
            runtime,
            session_dir / ".state",
            session_dir / ".state" / "sub",
        ):
            with pytest.raises(ValueError, match="output_dir"):
                PathPolicy.from_dirs(
                    workdir,
                    output_dir=bad_output,
                    session_dir=session_dir,
                    allow_outside_workdir=allow_outside,
                )

    with pytest.raises(ValueError, match="session_dir"):
        PathPolicy.from_dirs(workdir, expose_transcript_path=True)


def test_path_policy_output_under_session_dir(tmp_path: Path) -> None:
    workdir = tmp_path / "workdir"
    session_dir = tmp_path / "sessions" / "s1"
    output_dir = session_dir / "log" / "outputs"
    workdir.mkdir()
    output_dir.mkdir(parents=True)

    out_log = output_dir / "cmd_0001.log"
    transcript = session_dir / "transcript.json"
    last_good = session_dir / ".state" / "transcript.last_good.json"

    # expose_transcript_path=False: output_dir readable only; session_dir hidden
    policy_hidden = PathPolicy.from_dirs(
        workdir,
        output_dir=output_dir,
        session_dir=session_dir,
        expose_transcript_path=False,
    )
    assert policy_hidden.check_read(out_log) == out_log.resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy_hidden.check_write(out_log)
    for hidden in (transcript, last_good):
        with pytest.raises(PathAccessError):
            policy_hidden.check_read(hidden)
        with pytest.raises(PathAccessError):
            policy_hidden.check_write(hidden)

    # expose_transcript_path=True: transcript.json R/W; output_dir R-only; .state hidden
    policy_exposed = PathPolicy.from_dirs(
        workdir,
        output_dir=output_dir,
        session_dir=session_dir,
        expose_transcript_path=True,
    )
    assert policy_exposed.check_read(out_log) == out_log.resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy_exposed.check_write(out_log)
    assert policy_exposed.check_read(transcript) == transcript.resolve(strict=False)
    assert policy_exposed.check_write(transcript) == transcript.resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy_exposed.check_read(last_good)
    with pytest.raises(PathAccessError):
        policy_exposed.check_write(last_good)


def test_path_policy_prefix_collision_and_msys_input(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work2 = tmp_path / "work2"
    work.mkdir()
    work2.mkdir()
    sibling_file = work2 / "secret.txt"
    sibling_file.write_text("nope", encoding="utf-8")

    policy = PathPolicy.from_dirs(work)
    with pytest.raises(PathAccessError):
        policy.check_read(sibling_file)
    with pytest.raises(PathAccessError):
        policy.check_write(sibling_file)

    # Direct MSYS2 path passed into PathPolicy.check_read / check_write
    if os.name == "nt":
        drive = work.drive.rstrip(":").lower()
        tail = work.as_posix().split(":", 1)[1]
        msys_target = f"/{drive}{tail}/inside.py"
        assert policy.check_read(msys_target) == (work / "inside.py").resolve(strict=False)
        assert policy.check_write(msys_target) == (work / "inside.py").resolve(strict=False)
        msys_outside = f"/{drive}{work2.as_posix().split(':', 1)[1]}/secret.txt"
        with pytest.raises(PathAccessError):
            policy.check_read(msys_outside)
    else:
        assert normalize_msys_path("/d/outside/file.py", is_windows=True) == r"D:\outside\file.py"
        with pytest.raises(PathAccessError):
            policy.check_read("/outside/file.py")
        with pytest.raises(PathAccessError):
            policy.check_write("/outside/file.py")


def test_path_policy_direct_constructor_resolves_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "repo"
    workdir.mkdir()
    monkeypatch.chdir(tmp_path)

    policy = PathPolicy(
        workdir=Path("repo"),
        allowed_read_roots=(Path("."), Path("../output")),
        allowed_write_roots=(Path("."),),
        allowed_write_files=frozenset({Path("../session/transcript.json")}),
    )
    assert policy.workdir == workdir.resolve(strict=False)
    assert policy.allowed_read_roots[0] == workdir.resolve(strict=False)
    assert policy.allowed_read_roots[1] == (tmp_path / "output").resolve(strict=False)
    assert policy.check_write("src/app.py") == (workdir / "src" / "app.py").resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy.check_write(tmp_path / "output" / "run.log")
    assert policy.check_read(tmp_path / "session" / "transcript.json") == (
        tmp_path / "session" / "transcript.json"
    ).resolve(strict=False)
    assert policy.check_write(tmp_path / "session" / "transcript.json") == (
        tmp_path / "session" / "transcript.json"
    ).resolve(strict=False)

    # Read-only policy pattern (e.g. Stage 4 /btw): allowed_write_roots=() blocks all writes
    readonly = PathPolicy(
        workdir=Path("repo"),
        allowed_read_roots=(Path("."),),
        allowed_write_roots=(),
    )
    assert readonly.check_read("src/app.py") == (workdir / "src" / "app.py").resolve(strict=False)
    with pytest.raises(PathAccessError):
        readonly.check_write("src/app.py")


def test_path_policy_allow_outside_workdir(tmp_path: Path) -> None:
    workdir = tmp_path / "workdir"
    outside = tmp_path / "outside.txt"
    workdir.mkdir()
    policy = PathPolicy.from_dirs(workdir, allow_outside_workdir=True)
    assert policy.check_read(outside) == outside.resolve(strict=False)
    assert policy.check_write(outside) == outside.resolve(strict=False)


def test_path_policy_real_symlink_escape_blocked(tmp_path: Path) -> None:
    workdir = tmp_path / "workdir"
    outside_dir = tmp_path / "outside_dir"
    workdir.mkdir()
    outside_dir.mkdir()
    secret = outside_dir / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    policy = PathPolicy.from_dirs(workdir)
    link_file = workdir / "escape_file.txt"
    link_dir = workdir / "escape_dir"
    try:
        link_file.symlink_to(secret)
        link_dir.symlink_to(outside_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"OS symlink creation unavailable: {exc}")

    with pytest.raises(PathAccessError):
        policy.check_read("escape_file.txt")
    with pytest.raises(PathAccessError):
        policy.check_write("escape_file.txt")
    with pytest.raises(PathAccessError):
        policy.check_write("escape_dir/new_leaf.txt")


def test_path_policy_resolved_escape_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "workdir"
    outside_dir = tmp_path / "outside_dir"
    workdir.mkdir()
    outside_dir.mkdir()
    secret = outside_dir / "secret.txt"

    policy = PathPolicy.from_dirs(workdir)
    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "escape_file.txt":
            return secret
        if self.name == "new_leaf.txt" and self.parent.name == "escape_dir":
            return outside_dir / "new_leaf.txt"
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(PathAccessError):
        policy.check_read("escape_file.txt")
    with pytest.raises(PathAccessError):
        policy.check_write("escape_file.txt")
    with pytest.raises(PathAccessError):
        policy.check_write("escape_dir/new_leaf.txt")


def test_atomic_write_bytes_and_tmp_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "file.txt"
    atomic_write_bytes(target, b"hello")
    assert target.read_bytes() == b"hello"
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []

    # Overwrite calls shutil.copymode when target exists
    copymode_calls: list[tuple[Path, Path]] = []
    orig_copymode = shutil.copymode

    def spy_copymode(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        copymode_calls.append((Path(src), Path(dst)))
        orig_copymode(src, dst)

    monkeypatch.setattr(io_mod.shutil, "copymode", spy_copymode)
    atomic_write_bytes(target, b"updated")
    assert target.read_bytes() == b"updated"
    assert len(copymode_calls) == 1
    assert copymode_calls[0][0] == target
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []

    # Failure during replace cleans up temp file
    def boom_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(io_mod.os, "replace", boom_replace)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_bytes(target, b"wont_land")
    assert target.read_bytes() == b"updated"
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_atomic_write_bytes_windows_permission_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "locked.txt"
    target.write_bytes(b"old")

    monkeypatch.setattr(io_mod.os, "name", "nt")
    sleep_calls: list[float] = []
    monkeypatch.setattr(io_mod.time, "sleep", lambda s: sleep_calls.append(s))

    orig_replace = os.replace
    attempts = 0

    def flaky_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("antivirus lock")
        orig_replace(src, dst)

    monkeypatch.setattr(io_mod.os, "replace", flaky_replace)
    atomic_write_bytes(target, b"new")
    assert target.read_bytes() == b"new"
    assert attempts == 3
    assert sleep_calls == [0.05, 0.05]

    # Permanent PermissionError stops after 3 retries (4 total attempts) and cleans .tmp
    attempts = 0
    sleep_calls.clear()

    def always_locked(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal attempts
        attempts += 1
        raise PermissionError("still locked")

    monkeypatch.setattr(io_mod.os, "replace", always_locked)
    with pytest.raises(PermissionError, match="still locked"):
        atomic_write_bytes(target, b"fail")
    assert attempts == 4
    assert len(sleep_calls) == 3
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_atomic_write_bytes_non_windows_no_retry_on_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "posix_locked.txt"
    monkeypatch.setattr(io_mod.os, "name", "posix")
    sleep_calls: list[float] = []
    monkeypatch.setattr(io_mod.time, "sleep", lambda s: sleep_calls.append(s))

    attempts = 0

    def deny_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal attempts
        attempts += 1
        raise PermissionError("eacces")

    monkeypatch.setattr(io_mod.os, "replace", deny_replace)
    with pytest.raises(PermissionError, match="eacces"):
        atomic_write_bytes(target, b"data")
    assert attempts == 1
    assert sleep_calls == []
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bit check")
def test_atomic_write_bytes_preserves_posix_exec_mode(tmp_path: Path) -> None:
    script = tmp_path / "deploy.sh"
    script.write_bytes(b"#!/bin/sh\necho 1\n")
    script.chmod(0o755)
    atomic_write_bytes(script, b"#!/bin/sh\necho 2\n")
    mode = stat.S_IMODE(script.stat().st_mode)
    assert mode & stat.S_IXUSR


def test_truncate_middle_passthrough_and_budget() -> None:
    assert truncate_middle("short", 100) == "short"
    assert truncate_middle("exact", 5) == "exact"
    assert truncate_middle("anything", 0) == "anything"

    content = "H" * 5000 + "M" * 5000 + "T" * 5000
    result = truncate_middle(content, 1000)
    assert len(result) <= 1000
    assert result.startswith("H")
    assert result.endswith("T")
    # reported omitted count must equal the real removed amount
    match = re.search(r"\n\n\[\.\.\. (\d+) characters truncated.*? \.\.\.\]\n\n", result, re.DOTALL)
    assert match is not None
    reported = int(match.group(1))
    marker_len = match.end() - match.start()
    assert reported == len(content) - (len(result) - marker_len)


def test_truncate_middle_full_path_hint_and_tiny_budget() -> None:
    content = "x" * 10_000
    full = Path("log/outputs/output-0001.log")
    result = truncate_middle(content, 500, full_path=full)
    assert len(result) <= 500
    assert full.as_posix() in result
    # The full-path branch must keep the truthful omitted count too.
    match = re.search(r"\n\n\[\.\.\. (\d+) characters truncated.*? \.\.\.\]\n\n", result, re.DOTALL)
    assert match is not None
    reported = int(match.group(1))
    marker_len = match.end() - match.start()
    assert reported == len(content) - (len(result) - marker_len)

    tiny = truncate_middle(content, 10, full_path=full)
    assert tiny == content[:7] + "..."
    assert len(tiny) == 10

    four = truncate_middle(content, 4, full_path=full)
    assert four == content[:1] + "..."

    three = truncate_middle(content, 3, full_path=full)
    assert three == content[:3]


def test_paths_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = tmp_path / "workspace"
    child = parent / "nested" / "sub"
    sibling = tmp_path / "other"
    foo = tmp_path / "foo"
    foo2 = tmp_path / "foo2"

    # Identical and parent/child bidirectional checks (works on non-existent paths too).
    assert paths_overlap(parent, parent)
    assert paths_overlap(parent, child)
    assert paths_overlap(child, parent)

    # Prefix collision and siblings must not count as overlapping.
    assert not paths_overlap(foo, foo2)
    assert not paths_overlap(parent, sibling)

    # Relative paths and ".." segments are resolved relative to CWD.
    parent.mkdir(parents=True)
    sibling.mkdir()
    monkeypatch.chdir(parent)
    assert paths_overlap(Path("."), Path("nested/leaf"))
    assert paths_overlap(Path("nested/.."), parent)
    assert not paths_overlap(Path("."), Path("../other"))
    assert paths_overlap(Path("../other"), sibling)


def test_paths_overlap_symlink(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    sibling = tmp_path / "sibling"
    child.mkdir(parents=True)
    sibling.mkdir()

    link_dir = tmp_path / "link_to_child"
    try:
        link_dir.symlink_to(child, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"OS symlink creation unavailable: {exc}")

    assert paths_overlap(link_dir, parent)
    assert paths_overlap(parent, link_dir)
    assert not paths_overlap(link_dir, sibling)
