"""Unit tests for lingagent.core.io."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat

import pytest

import lingagent.core.io as io_mod
from lingagent.core.io import (
    PathAccessError,
    PathPolicy,
    atomic_write_bytes,
    normalize_msys_path,
    resolve_path,
    to_display_path,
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

    with pytest.raises(PathAccessError):
        policy.check_write("../outside.txt")

    # output_dir is readable, not writable
    out_log = output_dir / "cmd_0001.log"
    assert policy.check_read(out_log) == out_log.resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy.check_write(out_log)

    # expose_transcript_path=True allows ONLY transcript.json, protecting last_good
    transcript = session_dir / "transcript.json"
    last_good = session_dir / "transcript.last_good.json"
    assert policy.check_read(transcript) == transcript.resolve(strict=False)
    assert policy.check_write(transcript) == transcript.resolve(strict=False)
    assert policy.check_read(last_good) == last_good.resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy.check_write(last_good)


def test_path_policy_nested_dirs_and_expose_false(tmp_path: Path) -> None:
    workdir = tmp_path / "workdir"
    output_dir = workdir / "log" / "outputs"
    session_dir = workdir / ".state"
    workdir.mkdir()
    output_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    policy_exposed = PathPolicy.from_dirs(
        workdir,
        output_dir=output_dir,
        session_dir=session_dir,
        expose_transcript_path=True,
    )
    assert policy_exposed.check_read(output_dir / "a.log") == (output_dir / "a.log").resolve(
        strict=False
    )
    with pytest.raises(PathAccessError):
        policy_exposed.check_write(output_dir / "a.log")
    assert policy_exposed.check_write(session_dir / "transcript.json") == (
        session_dir / "transcript.json"
    ).resolve(strict=False)
    with pytest.raises(PathAccessError):
        policy_exposed.check_write(session_dir / "transcript.last_good.json")

    # expose_transcript_path=False blocks transcript.json & last_good for BOTH read and write
    # whether session_dir is external or nested inside workdir
    ext_session = tmp_path / "ext_session"
    ext_session.mkdir()
    policy_hidden_ext = PathPolicy.from_dirs(
        workdir,
        output_dir=output_dir,
        session_dir=ext_session,
        expose_transcript_path=False,
    )
    with pytest.raises(PathAccessError):
        policy_hidden_ext.check_read(ext_session / "transcript.json")
    with pytest.raises(PathAccessError):
        policy_hidden_ext.check_write(ext_session / "transcript.json")

    policy_hidden_nested = PathPolicy.from_dirs(
        workdir,
        output_dir=output_dir,
        session_dir=session_dir,
        expose_transcript_path=False,
    )
    with pytest.raises(PathAccessError):
        policy_hidden_nested.check_read(session_dir / "transcript.json")
    with pytest.raises(PathAccessError):
        policy_hidden_nested.check_read(session_dir / "transcript.last_good.json")
    with pytest.raises(PathAccessError):
        policy_hidden_nested.check_write(session_dir / "transcript.json")
    with pytest.raises(PathAccessError):
        policy_hidden_nested.check_write(session_dir / "transcript.last_good.json")
    assert policy_hidden_nested.check_read("normal.py") == (workdir / "normal.py").resolve(
        strict=False
    )
    assert policy_hidden_nested.check_write("normal.py") == (workdir / "normal.py").resolve(
        strict=False
    )

    # Same workdir as output/session dir must not lock out workdir writes
    policy_same = PathPolicy.from_dirs(workdir, output_dir=workdir, session_dir=workdir)
    assert policy_same.check_write("normal.py") == (workdir / "normal.py").resolve(strict=False)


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


def test_path_policy_output_dir_inside_hidden_session_dir(tmp_path: Path) -> None:
    workdir = tmp_path / "workdir"
    workdir.mkdir()

    for session_dir in (tmp_path / "sessions" / "s1", workdir / ".session"):
        output_dir = session_dir / "log" / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        policy = PathPolicy.from_dirs(
            workdir,
            output_dir=output_dir,
            session_dir=session_dir,
            expose_transcript_path=False,
        )

        # output_dir must remain readable even when nested under hidden session_dir
        out_log = output_dir / "cmd_0001.log"
        assert policy.check_read(out_log) == out_log.resolve(strict=False)
        with pytest.raises(PathAccessError):
            policy.check_write(out_log)

        # session_dir transcript files must remain unreadable and unwritable
        for protected in (
            session_dir / "transcript.json",
            session_dir / ".state" / "transcript.last_good.json",
        ):
            with pytest.raises(PathAccessError):
                policy.check_read(protected)
            with pytest.raises(PathAccessError):
                policy.check_write(protected)


def test_path_policy_direct_constructor_resolves_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "repo"
    workdir.mkdir()
    monkeypatch.chdir(tmp_path)

    policy = PathPolicy(
        workdir=Path("repo"),
        allowed_read_roots=(Path("."), Path("output/../output")),
        allowed_write_roots=(Path("."),),
        allowed_write_files=frozenset({Path("../session/transcript.json")}),
        protected_write_roots=(Path("output"),),
    )
    assert policy.workdir == workdir.resolve(strict=False)
    assert policy.allowed_read_roots[0] == workdir.resolve(strict=False)
    assert policy.allowed_read_roots[1] == (workdir / "output").resolve(strict=False)
    assert policy.check_write("src/app.py") == (workdir / "src" / "app.py").resolve(
        strict=False
    )
    with pytest.raises(PathAccessError):
        policy.check_write("output/run.log")
    assert policy.check_write(tmp_path / "session" / "transcript.json") == (
        tmp_path / "session" / "transcript.json"
    ).resolve(strict=False)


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
