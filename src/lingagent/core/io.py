"""Cross-platform atomic file writes, path normalization, and dual read/write whitelists."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import time
import uuid

from lingagent.core.types import LingAgentError

_MSYS_PATH_RE = re.compile(r"^/([a-zA-Z])(/.*)?$")
_WIN_REPLACE_RETRIES = 3
_WIN_REPLACE_DELAY_S = 0.05


class PathAccessError(LingAgentError, PermissionError):
    """Raised when a path violates the configured read/write whitelist."""


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes to target while preserving existing file mode."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    replaced = False
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()

        if target.exists():
            shutil.copymode(target, tmp)

        max_attempts = 1 + _WIN_REPLACE_RETRIES if os.name == "nt" else 1
        for attempt in range(max_attempts):
            try:
                os.replace(tmp, target)
                replaced = True
                break
            except PermissionError:
                if os.name != "nt" or attempt >= max_attempts - 1:
                    raise
                time.sleep(_WIN_REPLACE_DELAY_S)
    finally:
        if not replaced:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def normalize_msys_path(raw: str, *, is_windows: bool | None = None) -> str:
    """Convert Git Bash / MSYS2 drive paths (/d/foo) to Windows paths (D:\\foo)."""
    use_windows = os.name == "nt" if is_windows is None else is_windows
    if not use_windows:
        return raw
    match = _MSYS_PATH_RE.match(raw)
    if match is None:
        return raw
    drive = match.group(1).upper()
    rest = match.group(2) or ""
    if rest in ("", "/"):
        return f"{drive}:\\"
    return f"{drive}:{rest.replace('/', '\\')}"


def resolve_path(
    raw_path: str | Path,
    workdir: Path,
    *,
    is_windows: bool | None = None,
) -> Path:
    """Normalize MSYS2 syntax, anchor relative paths to workdir, and resolve symlinks."""
    raw = raw_path if isinstance(raw_path, str) else raw_path.as_posix()
    normalized = normalize_msys_path(raw, is_windows=is_windows)
    candidate = Path(normalized)
    if not candidate.is_absolute():
        candidate = workdir / candidate
    return candidate.resolve(strict=False)


def to_display_path(path: Path, workdir: Path) -> str:
    """Return a relative POSIX path if under workdir, otherwise an absolute POSIX path."""
    resolved_path = path.resolve(strict=False)
    resolved_workdir = workdir.resolve(strict=False)
    try:
        return resolved_path.relative_to(resolved_workdir).as_posix()
    except ValueError:
        return resolved_path.as_posix()


def truncate_middle(content: str, max_chars: int, *, full_path: Path | None = None) -> str:
    """Keep head and tail of oversized text, replacing the middle with a marker.

    The marker (including the full-output path hint) counts against max_chars so
    the returned string never exceeds the budget.
    """
    if max_chars <= 0 or len(content) <= max_chars:
        return content

    def build_marker(omitted: int) -> str:
        marker = f"\n\n[... {omitted} characters truncated"
        if full_path is not None:
            marker += f"; full output: {full_path.as_posix()}"
        return marker + " ...]\n\n"

    omitted = len(content) - max_chars
    while True:  # marker length depends on digit count of omitted; converges in <=2 passes
        marker = build_marker(omitted)
        if len(marker) >= max_chars:
            if max_chars >= 4:
                return content[: max_chars - 3] + "..."
            return content[:max_chars]
        available = max_chars - len(marker)
        actual = len(content) - available
        if actual == omitted:
            break
        omitted = actual
    head = available // 2
    tail = available - head
    tail_text = content[-tail:] if tail > 0 else ""
    return content[:head] + marker + tail_text


def paths_overlap(a: Path, b: Path) -> bool:
    """Return True if two paths are equal or one is nested inside the other.

    Both paths are normalized via ``Path.resolve(strict=False)`` relative to the
    current working directory. Callers comparing paths relative to a custom base
    directory (such as ``workdir`` or a sessions root) should resolve them first
    with ``resolve_path()``.
    """
    ra = a.resolve(strict=False)
    rb = b.resolve(strict=False)
    return ra.is_relative_to(rb) or rb.is_relative_to(ra)


@dataclass(frozen=True)
class PathPolicy:
    """Minimal read/write whitelist guard against accidental out-of-workspace edits.

    ``workdir`` is resolved relative to the current working directory; relative
    entries in ``allowed_read_roots``, ``allowed_write_roots``, and
    ``allowed_write_files`` are resolved relative to ``workdir``.
    """

    workdir: Path
    allowed_read_roots: tuple[Path, ...]
    allowed_write_roots: tuple[Path, ...]
    allowed_write_files: frozenset[Path] = frozenset()
    allow_outside_workdir: bool = False

    def __post_init__(self) -> None:
        resolved_workdir = self.workdir.resolve(strict=False)
        object.__setattr__(self, "workdir", resolved_workdir)
        object.__setattr__(
            self,
            "allowed_read_roots",
            tuple(resolve_path(p, resolved_workdir) for p in self.allowed_read_roots),
        )
        object.__setattr__(
            self,
            "allowed_write_roots",
            tuple(resolve_path(p, resolved_workdir) for p in self.allowed_write_roots),
        )
        object.__setattr__(
            self,
            "allowed_write_files",
            frozenset(resolve_path(p, resolved_workdir) for p in self.allowed_write_files),
        )

    @classmethod
    def from_dirs(
        cls,
        workdir: Path,
        *,
        output_dir: Path | None = None,
        session_dir: Path | None = None,
        expose_transcript_path: bool = False,
        allow_outside_workdir: bool = False,
    ) -> PathPolicy:
        """Build standard dual read/write policy for a physically separated workspace."""
        if expose_transcript_path and session_dir is None:
            raise ValueError("expose_transcript_path=True requires session_dir.")

        resolved_workdir = workdir.resolve(strict=False)
        read_roots: list[Path] = [resolved_workdir]
        write_files: set[Path] = set()
        resolved_output: Path | None = None
        resolved_session: Path | None = None

        if output_dir is not None:
            resolved_output = resolve_path(output_dir, resolved_workdir)
            if paths_overlap(resolved_output, resolved_workdir):
                raise ValueError(
                    f"output_dir ({resolved_output}) must not overlap with "
                    f"workdir ({resolved_workdir})."
                )
            read_roots.append(resolved_output)

        if session_dir is not None:
            resolved_session = resolve_path(session_dir, resolved_workdir)
            if paths_overlap(resolved_session, resolved_workdir):
                raise ValueError(
                    f"session_dir ({resolved_session}) must not overlap with "
                    f"workdir ({resolved_workdir})."
                )
            if expose_transcript_path:
                write_files.add((resolved_session / "transcript.json").resolve(strict=False))

        if resolved_output is not None and resolved_session is not None:
            if resolved_session.is_relative_to(resolved_output):
                raise ValueError(
                    f"output_dir ({resolved_output}) must not equal or contain "
                    f"session_dir ({resolved_session})."
                )
            state_dir = (resolved_session / ".state").resolve(strict=False)
            if paths_overlap(resolved_output, state_dir):
                raise ValueError(
                    f"output_dir ({resolved_output}) must not overlap with "
                    f"session state dir ({state_dir})."
                )

        return cls(
            workdir=resolved_workdir,
            allowed_read_roots=tuple(read_roots),
            allowed_write_roots=(resolved_workdir,),
            allowed_write_files=frozenset(write_files),
            allow_outside_workdir=allow_outside_workdir,
        )

    def check_read(self, raw_path: str | Path) -> Path:
        """Resolve raw_path and verify it is permitted for reading."""
        resolved = resolve_path(raw_path, self.workdir)
        if (
            self.allow_outside_workdir
            or resolved in self.allowed_write_files
            or any(resolved.is_relative_to(root) for root in self.allowed_read_roots)
        ):
            return resolved
        raise PathAccessError(
            f"Read access denied for '{raw_path}' (resolved to '{resolved}'): "
            "outside allowed read roots."
        )

    def check_write(self, raw_path: str | Path) -> Path:
        """Resolve raw_path and verify it is permitted for writing."""
        resolved = resolve_path(raw_path, self.workdir)
        if (
            self.allow_outside_workdir
            or resolved in self.allowed_write_files
            or any(resolved.is_relative_to(root) for root in self.allowed_write_roots)
        ):
            return resolved
        raise PathAccessError(
            f"Write access denied for '{raw_path}' (resolved to '{resolved}'): "
            "outside allowed write roots."
        )
