"""Shadow Git workspace checkpointing and safe restore (zero dependency on context/)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

from lingagent.core.types import LingAgentError, require_finite_float

_DEFAULT_GIT_TIMEOUT_S = 30.0
_GITLINK_MODE = "160000"


class GitCheckpointError(LingAgentError):
    """Raised when a shadow Git snapshot or workspace restore fails."""


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Immutable reference to a shadow Git tree and commit snapshot."""

    tree_sha: str
    commit_sha: str
    ref_name: str


@dataclass(frozen=True)
class WorkspaceRestoreResult:
    """Summary of a workspace restore operation, including pre-rewind safety snapshot."""

    pre_rewind_snapshot: WorkspaceSnapshot
    restored_paths: tuple[str, ...]
    deleted_paths: tuple[str, ...]
    skipped_gitlinks: tuple[str, ...]


def _build_private_ref(session_dir: Path) -> str:
    """Build a Git-safe, collision-free private ref name tied to resolved session_dir."""
    resolved = session_dir.resolve(strict=False)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", resolved.name).strip("-")[:40] or "session"
    hash8 = hashlib.sha256(resolved.as_posix().encode("utf-8")).hexdigest()[:8]
    return f"refs/lingagent/checkpoints/{safe_name}-{hash8}"


class GitShadowStore:
    """Maintain shadow Git workspace snapshots on a private ref without touching HEAD/index."""

    def __init__(
        self,
        workdir: Path,
        *,
        session_dir: Path,
        timeout_s: float = _DEFAULT_GIT_TIMEOUT_S,
        git_executable: str | None = None,
    ) -> None:
        eff_timeout = require_finite_float(timeout_s, "timeout_s")
        if eff_timeout <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")

        self._workdir = workdir.resolve(strict=False)
        self._ref_name = _build_private_ref(session_dir)
        self._timeout_s = eff_timeout
        self._git = git_executable or shutil.which("git")
        self._repo_root: Path | None = None
        self._rel_prefix: str = ""
        self._probe_repo()

    @property
    def is_git_repo(self) -> bool:
        """Whether workdir resides inside a reachable Git repository worktree."""
        return self._repo_root is not None

    @property
    def repo_root(self) -> Path | None:
        """Resolved Git worktree root, or None outside a Git repository."""
        return self._repo_root

    @property
    def rel_prefix(self) -> str:
        """POSIX path of workdir relative to repo_root (empty string when equal)."""
        return self._rel_prefix

    @property
    def ref_name(self) -> str:
        """Private Git ref holding the checkpoint commit chain."""
        return self._ref_name

    def _probe_repo(self) -> None:
        if self._git is None or not self._workdir.is_dir():
            return
        try:
            top = self._run_git(
                ["rev-parse", "--show-toplevel"],
                cwd=self._workdir,
                check=False,
            )
            if top.returncode != 0:
                return
            root_raw = top.stdout.decode("utf-8", errors="replace").strip()
            if not root_raw:
                return
            repo_root = Path(root_raw).resolve(strict=False)

            prefix_proc = self._run_git(
                ["rev-parse", "--show-prefix"],
                cwd=self._workdir,
                check=False,
            )
            if prefix_proc.returncode != 0:
                return
            rel_prefix = prefix_proc.stdout.decode("utf-8", errors="replace").strip().strip("/")
            self._repo_root = repo_root
            self._rel_prefix = rel_prefix
        except GitCheckpointError:
            self._repo_root = None
            self._rel_prefix = ""

    def _git_env(self, *, index_path: Path | None = None) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.upper().endswith("_API_KEY")
            and key not in ("GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE")
        }
        env["GIT_AUTHOR_NAME"] = "lingagent"
        env["GIT_AUTHOR_EMAIL"] = "lingagent@local"
        env["GIT_COMMITTER_NAME"] = "lingagent"
        env["GIT_COMMITTER_EMAIL"] = "lingagent@local"
        env["GIT_TERMINAL_PROMPT"] = "0"
        if index_path is not None:
            env["GIT_INDEX_FILE"] = str(index_path)
        return env

    def _run_git(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        index_path: Path | None = None,
        input_bytes: bytes | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        if self._git is None:
            raise GitCheckpointError("git executable was not found on PATH.")
        cmd = [self._git, *args]
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=self._git_env(index_path=index_path),
                input=input_bytes,
                capture_output=True,
                timeout=self._timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitCheckpointError(
                f"Git command timed out after {self._timeout_s:g}s: {' '.join(args)}"
            ) from exc
        except OSError as exc:
            raise GitCheckpointError(f"Failed to execute git ({' '.join(args)}): {exc}") from exc

        if check and proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            detail = f": {stderr}" if stderr else f" (exit {proc.returncode})"
            raise GitCheckpointError(f"Git command failed ({' '.join(args)}){detail}")
        return proc

    def _validate_target_path(self, rel_posix: str) -> Path:
        if not rel_posix or rel_posix.startswith("/"):
            raise GitCheckpointError(f"Unsafe relative path from git diff-tree: {rel_posix!r}")
        pure = PurePosixPath(rel_posix)
        if ".." in pure.parts:
            raise GitCheckpointError(f"Path traversal in git diff-tree entry: {rel_posix!r}")

        if self._rel_prefix:
            prefix_parts = PurePosixPath(self._rel_prefix).parts
            if pure.parts[: len(prefix_parts)] != prefix_parts:
                raise GitCheckpointError(
                    f"Refusing to touch path outside workdir scope ({self._rel_prefix}): "
                    f"{rel_posix!r}"
                )
            sub_parts = pure.parts[len(prefix_parts) :]
        else:
            sub_parts = pure.parts

        if not sub_parts:
            raise GitCheckpointError(f"Refusing to delete/overwrite workdir root: {rel_posix!r}")
        candidate = self._workdir.joinpath(*sub_parts)
        if not candidate.parent.resolve(strict=False).is_relative_to(self._workdir):
            raise GitCheckpointError(
                f"Target path escapes workdir boundary ({self._workdir}): {candidate}"
            )
        return candidate

    def _prune_empty_parents(self, start_dir: Path) -> None:
        cur = start_dir
        while cur != self._workdir and cur.is_relative_to(self._workdir):
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent

    def snapshot(self, message: str = "lingagent checkpoint") -> WorkspaceSnapshot | None:
        """Capture workdir state (respecting .gitignore) into the private checkpoint ref."""
        if self._repo_root is None:
            return None

        with tempfile.TemporaryDirectory(prefix="lingagent-git-idx-") as tmpdir:
            # Never pre-create a 0-byte index file; Git fails with "smaller than expected".
            index_path = Path(tmpdir) / "index"
            has_head = (
                self._run_git(
                    ["rev-parse", "--verify", "--quiet", "HEAD"],
                    cwd=self._repo_root,
                    check=False,
                ).returncode
                == 0
            )
            if has_head:
                self._run_git(["read-tree", "HEAD"], cwd=self._repo_root, index_path=index_path)
            else:
                self._run_git(["read-tree", "--empty"], cwd=self._repo_root, index_path=index_path)

            pathspec = self._rel_prefix if self._rel_prefix else "."
            self._run_git(
                ["add", "-A", "--", pathspec],
                cwd=self._repo_root,
                index_path=index_path,
            )
            tree_sha = (
                self._run_git(["write-tree"], cwd=self._repo_root, index_path=index_path)
                .stdout.decode("utf-8")
                .strip()
            )

        prev_proc = self._run_git(
            ["rev-parse", "--verify", "--quiet", self._ref_name],
            cwd=self._repo_root,
            check=False,
        )
        commit_args = ["commit-tree", tree_sha]
        if prev_proc.returncode == 0:
            prev_commit = prev_proc.stdout.decode("utf-8").strip()
            if prev_commit:
                commit_args.extend(["-p", prev_commit])
        commit_args.extend(["-m", message or "lingagent checkpoint"])

        commit_sha = self._run_git(commit_args, cwd=self._repo_root).stdout.decode("utf-8").strip()
        self._run_git(["update-ref", self._ref_name, commit_sha], cwd=self._repo_root)
        return WorkspaceSnapshot(tree_sha=tree_sha, commit_sha=commit_sha, ref_name=self._ref_name)

    def restore(
        self,
        target_tree_sha: str,
        *,
        pre_rewind_message: str = "lingagent pre-rewind",
    ) -> WorkspaceRestoreResult:
        """Restore scoped workdir files to target_tree_sha after taking a pre-rewind snapshot."""
        if self._repo_root is None:
            raise GitCheckpointError("Workspace is not inside a Git repository.")

        verify_tree = self._run_git(
            ["rev-parse", "--verify", "--quiet", f"{target_tree_sha}^{{tree}}"],
            cwd=self._repo_root,
            check=False,
        )
        if verify_tree.returncode != 0:
            raise GitCheckpointError(f"Unknown checkpoint tree object: {target_tree_sha}")

        pre_rewind = self.snapshot(message=pre_rewind_message)
        if pre_rewind is None:
            raise GitCheckpointError("Failed to capture pre-rewind snapshot.")

        diff_args = [
            "diff-tree",
            "-r",
            "--raw",
            "--no-renames",
            "-z",
            pre_rewind.tree_sha,
            target_tree_sha,
        ]
        if self._rel_prefix:
            diff_args.extend(["--", self._rel_prefix])
        diff_proc = self._run_git(diff_args, cwd=self._repo_root)

        tokens = diff_proc.stdout.rstrip(b"\0").split(b"\0") if diff_proc.stdout else []
        if len(tokens) % 2 != 0:
            raise GitCheckpointError("Unexpected NUL-delimited output from git diff-tree.")

        to_delete: list[tuple[str, Path]] = []
        to_checkout: list[str] = []
        skipped_gitlinks: list[str] = []

        for idx in range(0, len(tokens), 2):
            meta_line = tokens[idx].decode("utf-8", errors="replace")
            rel_posix = tokens[idx + 1].decode("utf-8", errors="strict")
            parts = meta_line.lstrip(":").split()
            if len(parts) < 5:
                raise GitCheckpointError(f"Malformed git diff-tree entry: {meta_line!r}")
            old_mode, new_mode, status = parts[0], parts[1], parts[4][0]

            if old_mode == _GITLINK_MODE or new_mode == _GITLINK_MODE:
                skipped_gitlinks.append(rel_posix)
                continue

            abs_path = self._validate_target_path(rel_posix)
            if status == "D":
                to_delete.append((rel_posix, abs_path))
            elif status == "T":
                to_delete.append((rel_posix, abs_path))
                to_checkout.append(rel_posix)
            elif status in ("A", "M"):
                to_checkout.append(rel_posix)

        for rel_posix, abs_path in sorted(
            to_delete,
            key=lambda item: len(PurePosixPath(item[0]).parts),
            reverse=True,
        ):
            try:
                if abs_path.is_symlink() or abs_path.is_file():
                    abs_path.unlink(missing_ok=True)
                elif abs_path.is_dir():
                    shutil.rmtree(abs_path)
            except OSError as exc:
                raise GitCheckpointError(
                    f"Failed to remove path during restore ({rel_posix}): {exc}"
                ) from exc
            self._prune_empty_parents(abs_path.parent)

        if to_checkout:
            with tempfile.TemporaryDirectory(prefix="lingagent-git-restore-") as tmpdir:
                index_path = Path(tmpdir) / "index"
                self._run_git(
                    ["read-tree", target_tree_sha],
                    cwd=self._repo_root,
                    index_path=index_path,
                )
                payload = b"\0".join(path.encode("utf-8") for path in to_checkout) + b"\0"
                self._run_git(
                    ["checkout-index", "-f", "--stdin", "-z"],
                    cwd=self._repo_root,
                    index_path=index_path,
                    input_bytes=payload,
                )

        checkout_set = set(to_checkout)
        deleted_only = tuple(rel for rel, _ in to_delete if rel not in checkout_set)
        return WorkspaceRestoreResult(
            pre_rewind_snapshot=pre_rewind,
            restored_paths=tuple(to_checkout),
            deleted_paths=deleted_only,
            skipped_gitlinks=tuple(skipped_gitlinks),
        )
