"""Offline tests for GitShadowStore, CheckpointStore, and AgentRuntime.rewind()."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

import httpx
import pytest

from lingagent.context import CheckpointStore, FileTranscriptStore
from lingagent.core.io import atomic_write_bytes
from lingagent.core.types import InvalidTranscriptError, ShellRunResult
from lingagent.providers import OpenAIChatProvider, ProviderRegistry
from lingagent.runtime import RuntimeConfig, create_runtime
from lingagent.tools import (
    GitCheckpointError,
    GitShadowStore,
    ReadFileTool,
    ToolContext,
    ToolRegistry,
    WriteFileTool,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path, *, initial_commit: bool = True) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    if initial_commit:
        (repo / "README.md").write_text("init\n", encoding="utf-8")
        _git(repo, "add", "README.md")
        _git(repo, "commit", "-m", "initial commit")


class _FakeShellBackend:
    os_name = "posix"

    def run(
        self,
        command: str,
        *,
        cwd: Path,
        output_file: Path,
        timeout_s: int,
        cancel: threading.Event | None = None,
        redact_env_keys: set[str] | None = None,
    ) -> ShellRunResult:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("ok\n", encoding="utf-8")
        return ShellRunResult(exit_code=0, output_file=output_file, output_preview="ok\n")


def _sse_response(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> httpx.Response:
    delta: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = [
            {"index": idx, "id": tc["id"], "type": "function", "function": tc["function"]}
            for idx, tc in enumerate(tool_calls)
        ]
    finish = "tool_calls" if tool_calls else "stop"
    usage = {"prompt_tokens": 25, "completion_tokens": 5, "total_tokens": 30}
    chunks = [
        f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': finish}]})}\n\n",
        f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n",
        "data: [DONE]\n\n",
    ]
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content="".join(chunks).encode("utf-8"),
    )


def _mock_registry(handler: Any) -> ProviderRegistry:
    transport = httpx.MockTransport(handler)
    reg = ProviderRegistry()
    reg.register("openai", lambda **kwargs: OpenAIChatProvider(transport=transport, **kwargs))
    return reg


def _make_runtime_cfg(home: Path, workdir: Path, sess_dir: Path, trace_dir: Path) -> RuntimeConfig:
    return RuntimeConfig(
        profile="assisted",
        provider="openai",
        model="gpt-rewind",
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        vendor=None,
        timeout_s=30.0,
        max_turns=10,
        context_window=8000,
        tool_output_max_chars=40_000,
        bash_max_timeout_s=600,
        allow_outside_workdir=False,
        workdir=workdir,
        session_dir=sess_dir,
        trace_dir=trace_dir,
        stream=True,
    )


def test_git_shadow_unborn_head_and_empty_repo(tmp_path: Path) -> None:
    repo = tmp_path / "unborn"
    sess = tmp_path / "sess"
    sess.mkdir()
    _init_git_repo(repo, initial_commit=False)

    store = GitShadowStore(repo, session_dir=sess)
    assert store.is_git_repo
    assert store.rel_prefix == ""

    # Snapshot when HEAD does not exist and zero files exist yet.
    snap0 = store.snapshot("empty unborn")
    assert snap0 is not None
    assert _git(repo, "rev-parse", "--verify", store.ref_name) == snap0.commit_sha
    assert _git(repo, "status", "--porcelain") == ""

    # Create untracked files, snapshot again, then restore back to empty snap0.
    (repo / "src").mkdir()
    (repo / "src" / "main.py").write_text("print(1)\n", encoding="utf-8")
    snap1 = store.snapshot("added main")
    assert snap1 is not None and snap1.tree_sha != snap0.tree_sha

    (repo / "src" / "extra.py").write_text("print(2)\n", encoding="utf-8")
    res = store.restore(snap0.tree_sha, pre_rewind_message="before empty")
    assert not (repo / "src" / "main.py").exists()
    assert not (repo / "src" / "extra.py").exists()
    assert not (repo / "src").exists()
    assert res.pre_rewind_snapshot.tree_sha != snap0.tree_sha
    assert _git(repo, "status", "--porcelain") == ""

    # Restore forward to snap1 using commit-tree parent chain.
    store.restore(snap1.tree_sha)
    assert (repo / "src" / "main.py").read_text(encoding="utf-8") == "print(1)\n"
    assert not (repo / "src" / "extra.py").exists()


def test_git_shadow_subdir_scoping_ignores_sibling_changes_and_preserves_gitignore(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "monorepo"
    _init_git_repo(repo, initial_commit=False)
    api_dir = repo / "apps" / "api"
    web_dir = repo / "apps" / "web"
    api_dir.mkdir(parents=True)
    web_dir.mkdir(parents=True)
    (repo / ".gitignore").write_text("*.bin\nignored_dir/\n", encoding="utf-8")
    (api_dir / "app.py").write_text("v = 1\n", encoding="utf-8")
    (web_dir / "index.ts").write_text("const v = 1;\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "apps/api/app.py", "apps/web/index.ts")
    _git(repo, "commit", "-m", "monorepo init")

    sess = tmp_path / "sess-api"
    sess.mkdir()
    store = GitShadowStore(api_dir, session_dir=sess)
    assert store.is_git_repo
    assert store.rel_prefix == "apps/api"

    # Ignored artifacts inside apps/api MUST survive rewind.
    (api_dir / "ignored_dir").mkdir()
    (api_dir / "ignored_dir" / "cache.txt").write_text("keep me", encoding="utf-8")
    (api_dir / "build.bin").write_bytes(b"\x00\x01")
    # Unrelated user staged change in real .git/index must not be wiped.
    (api_dir / "staged.txt").write_text("staged-content\n", encoding="utf-8")
    _git(repo, "add", "apps/api/staged.txt")

    snap0 = store.snapshot("baseline api")
    assert snap0 is not None
    assert _git(repo, "diff", "--cached", "--name-only") == "apps/api/staged.txt"

    # External edit in apps/web + edit/add in apps/api.
    (web_dir / "index.ts").write_text("const v = 999;\n", encoding="utf-8")
    (web_dir / "new_web.ts").write_text("export {};\n", encoding="utf-8")
    _git(repo, "add", "apps/web/new_web.ts")
    _git(repo, "commit", "-m", "web updated externally", "--", "apps/web/new_web.ts")

    (api_dir / "app.py").write_text("v = 2\n", encoding="utf-8")
    (api_dir / "sub" / "added.py").parent.mkdir()
    (api_dir / "sub" / "added.py").write_text("extra\n", encoding="utf-8")

    res = store.restore(snap0.tree_sha)
    assert (api_dir / "app.py").read_text(encoding="utf-8") == "v = 1\n"
    assert not (api_dir / "sub").exists()
    assert (api_dir / "ignored_dir" / "cache.txt").read_text(encoding="utf-8") == "keep me"
    assert (api_dir / "build.bin").read_bytes() == b"\x00\x01"
    assert _git(repo, "diff", "--cached", "--name-only") == "apps/api/staged.txt"
    # Sibling directory apps/web is completely untouched!
    assert (web_dir / "index.ts").read_text(encoding="utf-8") == "const v = 999;\n"
    assert (web_dir / "new_web.ts").read_text(encoding="utf-8") == "export {};\n"
    assert res.deleted_paths == ("apps/api/sub/added.py",)
    # User HEAD still points to "web updated externally".
    assert _git(repo, "log", "-1", "--pretty=%s") == "web updated externally"


def test_git_shadow_type_switches_mtime_permissions_and_gitlinks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    sess = tmp_path / "sess"
    sess.mkdir()

    unchanged = repo / "unchanged.txt"
    unchanged.write_text("static\n", encoding="utf-8")
    target = repo / "swap"
    target.write_text("plain file\n", encoding="utf-8")

    script_file = repo / "run.sh"
    script_file.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    if os.name != "nt":
        script_file.chmod(0o755)

    # Nested sub-repository creates a 160000 gitlink entry in Git trees.
    sub_repo = repo / "vendor_sub"
    _init_git_repo(sub_repo)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add files and subrepo")

    store = GitShadowStore(repo, session_dir=sess)
    snap_file = store.snapshot("swap is file")
    assert snap_file is not None
    unchanged_mtime_before = unchanged.stat().st_mtime_ns

    # Switch swap from file -> directory with nested file and advance subrepo.
    target.unlink()
    target.mkdir()
    (target / "nested.txt").write_text("nested dir\n", encoding="utf-8")
    (sub_repo / "sub.txt").write_text("v2\n", encoding="utf-8")
    _git(sub_repo, "add", "sub.txt")
    _git(sub_repo, "commit", "-m", "sub update")
    snap_dir = store.snapshot("swap is dir")
    assert snap_dir is not None

    time.sleep(0.02)
    res1 = store.restore(snap_file.tree_sha)
    assert target.is_file()
    assert target.read_text(encoding="utf-8") == "plain file\n"
    assert unchanged.stat().st_mtime_ns == unchanged_mtime_before
    assert "vendor_sub" in res1.skipped_gitlinks
    if os.name != "nt":
        assert (script_file.stat().st_mode & 0o111) == 0o111

    # Switch back: file -> directory
    store.restore(snap_dir.tree_sha)
    assert target.is_dir()
    assert (target / "nested.txt").read_text(encoding="utf-8") == "nested dir\n"


def test_git_shadow_symlink_preservation_and_delete_error_wrapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo_err"
    _init_git_repo(repo)
    sess = tmp_path / "sess_err"
    sess.mkdir()
    store = GitShadowStore(repo, session_dir=sess)
    snap0 = store.snapshot("base")
    assert snap0 is not None
    extra = repo / "locked.txt"
    extra.write_text("locked\n", encoding="utf-8")

    orig_unlink = Path.unlink

    def deny_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == "locked.txt":
            raise PermissionError("file in use")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", deny_unlink)
    with pytest.raises(GitCheckpointError, match="Failed to remove path during restore"):
        store.restore(snap0.tree_sha)
    monkeypatch.undo()

    # Restore cleanly so extra is gone, then test symlinks (skip on unprivileged Windows).
    store.restore(snap0.tree_sha)
    target_txt = repo / "README.md"
    assert target_txt.exists()
    sym = repo / "sym"
    try:
        sym.symlink_to("README.md")
    except OSError:
        pytest.skip("symlinks require elevated privilege on this platform")
    _git(repo, "config", "core.symlinks", "true")
    snap_sym = store.snapshot("with symlink")
    assert snap_sym is not None
    sym.unlink()
    sym.write_text("regular override\n", encoding="utf-8")
    store.restore(snap_sym.tree_sha)
    assert sym.is_symlink()


def test_git_shadow_ref_sanitization_collision_avoidance_and_non_git_degradation(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    s1 = tmp_path / "a" / "my..bad session dir"
    s2 = tmp_path / "b" / "my..bad session dir"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)

    st1 = GitShadowStore(repo, session_dir=s1)
    st1_again = GitShadowStore(repo, session_dir=s1)
    st2 = GitShadowStore(repo, session_dir=s2)
    assert st1.ref_name == st1_again.ref_name
    assert st1.ref_name != st2.ref_name
    assert st1.snapshot("safe ref") is not None
    assert st2.snapshot("second ref") is not None
    assert _git(repo, "check-ref-format", st1.ref_name) == ""
    assert _git(repo, "check-ref-format", st2.ref_name) == ""

    # Non-Git directory degrades cleanly.
    plain = tmp_path / "plain"
    plain.mkdir()
    plain_store = GitShadowStore(plain, session_dir=s1)
    assert not plain_store.is_git_repo
    assert plain_store.snapshot("noop") is None
    with pytest.raises(GitCheckpointError, match="not inside a Git repository"):
        plain_store.restore("deadbeef")


def test_checkpoint_store_crud_validation_and_compaction_survival(tmp_path: Path) -> None:
    sess = tmp_path / "sess"
    sess.mkdir()
    cp_store = CheckpointStore(sess)
    assert cp_store.list_records() == []

    rec1 = cp_store.save(
        [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}],
        label="  First   checkpoint  ",
        workspace_tree="tree1",
        workspace_commit="commit1",
    )
    assert rec1.id == "cp-0001"
    assert rec1.label == "First checkpoint"
    assert rec1.message_count == 2
    assert cp_store.get_record("1") == rec1
    assert cp_store.get_record("#1") == rec1
    assert cp_store.get_record("cp-0001") == rec1
    assert cp_store.load_items("1")[1]["content"] == "a1"

    with pytest.raises(ValueError, match="Unknown checkpoint"):
        cp_store.get_record("99")
    with pytest.raises(InvalidTranscriptError):
        cp_store.save(["bad-item"], label="bad")  # type: ignore[list-item]


def test_seam_runtime_rewind_modes_undo_split_brain_guard_and_corrupt_rescue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workdir = tmp_path / "repo"
    _init_git_repo(workdir)
    code_file = workdir / "module.py"
    code_file.write_text("VERSION = 1\n", encoding="utf-8")
    _git(workdir, "add", "module.py")
    _git(workdir, "commit", "-m", "module v1")

    sess = tmp_path / "sess"
    trace = tmp_path / "trace"
    cfg = _make_runtime_cfg(home, workdir, sess, trace)

    turn_num = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn_num
        turn_num += 1
        if turn_num == 1:
            return _sse_response(content="Ack v1")
        if turn_num == 2:
            return _sse_response(
                tool_calls=[
                    {
                        "id": "call_read",
                        "function": {"name": "read_file", "arguments": '{"path": "module.py"}'},
                    },
                    {
                        "id": "call_write",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "module.py", "content": "VERSION = 2\n"}
                            ),
                        },
                    },
                ]
            )
        return _sse_response(content="Updated to v2")

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=_FakeShellBackend,
    ) as rt:
        # Turn 1 + checkpoint before Turn 2.
        assert rt.agent.run("Check initial").status == "completed"
        cp1 = rt.create_checkpoint(label="Before upgrading to v2")
        assert cp1.id == "cp-0001"
        assert cp1.workspace_tree is not None

        assert rt.agent.run("Upgrade module.py to v2").status == "completed"
        assert code_file.read_text(encoding="utf-8") == "VERSION = 2\n"
        assert rt.agent.last_prompt_tokens == 25
        assert rt._tool_ctx is not None
        assert rt._tool_ctx.file_state_status(code_file) == "fresh"

        # If git restore fails during mode="both", chat history & file states stay untouched!
        assert rt._git_shadow is not None

        def boom(*_args: Any, **_kwargs: Any) -> Any:
            raise GitCheckpointError("simulated disk lock")

        monkeypatch.setattr(rt._git_shadow, "restore", boom)
        before_fail_items = rt.agent.store.load()
        with pytest.raises(GitCheckpointError, match="simulated disk lock"):
            rt.rewind(cp1.id, mode="both")
        assert rt.agent.store.load() == before_fail_items
        assert rt._tool_ctx.file_state_status(code_file) == "fresh"
        monkeypatch.undo()

        # Real rewind (mode="both") resets code, chat, file states, and last_prompt_tokens.
        records_before = rt.list_checkpoints()
        rw = rt.rewind(cp1.id, mode="both")
        assert rw.code_reverted and rw.chat_reverted
        # One-shot: the deprecated undo field is always None (issue #55), and no
        # new addressable checkpoint is created.
        assert rw.pre_rewind_checkpoint is None
        assert rt.list_checkpoints() == records_before
        assert code_file.read_text(encoding="utf-8") == "VERSION = 1\n"
        assert [m["content"] for m in rt.agent.store.load()] == ["Check initial", "Ack v1"]
        assert rt._tool_ctx.file_state_status(code_file) == "unseen"
        assert rt.agent.last_prompt_tokens == 0

        # Writing to module.py after rewind via ToolRegistry must demand read_file again!
        reg = ToolRegistry([ReadFileTool(), WriteFileTool()])
        assert isinstance(rt._tool_ctx, ToolContext)
        blocked = reg.dispatch(
            "write_file",
            {"path": "module.py", "content": "VERSION = 99\n"},
            rt._tool_ctx,
        )
        assert blocked.is_error and "read_file" in blocked.content

        # One-shot: the rewind itself cannot be undone. No pre-rewind checkpoint
        # was registered, so targeting a future/unknown id fails and state stays
        # reverted (issue #55).
        with pytest.raises(ValueError, match="Unknown checkpoint"):
            rt.rewind("cp-9999", mode="both")
        assert code_file.read_text(encoding="utf-8") == "VERSION = 1\n"
        assert rt.agent.store.load()[-1]["content"] == "Ack v1"

        # Corrupt disk transcript.json is rescued by rewind and updates last_good.
        atomic_write_bytes(rt.session_dir / "transcript.json", b"{corrupt json")
        assert isinstance(rt.agent.store, FileTranscriptStore)
        assert rt.agent.store.sync_external_edits() is True
        rescue = rt.rewind(cp1.id, mode="both")
        assert rescue.chat_reverted and rescue.code_reverted
        assert code_file.read_text(encoding="utf-8") == "VERSION = 1\n"
        assert [m["content"] for m in rt.agent.store.load()] == ["Check initial", "Ack v1"]
        assert json.loads(
            (rt.session_dir / ".state" / "transcript.last_good.json").read_text("utf-8")
        )["items"] == [
            {"role": "user", "content": "Check initial"},
            {"role": "assistant", "content": "Ack v1"},
        ]

        # RunSummaryCollector.transcript_edits only counts external_edit, NOT rewind!
        assert rt.agent.run("after rewind").status == "completed"
        summary = json.loads((rt.trace_dir / "run_summary.json").read_text(encoding="utf-8"))
        assert summary["transcript_edits"] == 0

    # Non-Git workspace graceful degradation.
    plain_dir = tmp_path / "plain_work"
    plain_dir.mkdir()
    cfg_plain = _make_runtime_cfg(home, plain_dir, tmp_path / "s_plain", tmp_path / "t_plain")
    with create_runtime(
        cfg_plain,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(lambda req: _sse_response(content="plain ok")),
        shell_backend_factory=_FakeShellBackend,
    ) as rt_plain:
        turn_num = 99
        rt_plain.agent.run("p1")
        cp_plain = rt_plain.create_checkpoint(label="after p1")
        assert cp_plain.workspace_tree is None
        rt_plain.agent.run("p2")
        res_plain = rt_plain.rewind(cp_plain.id, mode="both")
        assert res_plain.chat_reverted and not res_plain.code_reverted
        assert res_plain.note is not None and "not a Git repository" in res_plain.note
        with pytest.raises(GitCheckpointError, match="not a Git repository"):
            rt_plain.rewind(cp_plain.id, mode="code")


def test_checkpoint_store_truncate_after_preserves_seq_and_legacy_compat(tmp_path: Path) -> None:
    """Issue #55: truncate_after drops the future timeline, keeps next_seq monotonic,
    and legacy is_pre_rewind records still parse/load without crashing."""
    sess = tmp_path / "sess"
    sess.mkdir()
    store = CheckpointStore(sess)

    def items(text: str) -> list[dict[str, Any]]:
        return [{"role": "user", "content": text}]

    cp1 = store.save(items("a"), label="a")
    cp2 = store.save(items("b"), label="b")
    cp3 = store.save(items("c"), label="c")
    assert [cp1.id, cp2.id, cp3.id] == ["cp-0001", "cp-0002", "cp-0003"]

    # Truncate everything strictly after cp1; payloads removed, index rewritten.
    assert store.truncate_after(cp1.id) == 2
    assert [r.id for r in store.list_records()] == ["cp-0001"]
    assert not (store.checkpoint_dir / "cp-0002.json").exists()
    assert not (store.checkpoint_dir / "cp-0003.json").exists()
    assert (store.checkpoint_dir / "cp-0001.json").is_file()

    # next_seq preserved: the next save is cp-0004, never reusing cp-0002/0003.
    cp4 = store.save(items("d"), label="d")
    assert cp4.id == "cp-0004"
    assert store.truncate_after(cp4.id) == 0  # nothing after the latest
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        store.truncate_after("cp-9999")

    # Legacy index containing a pre-rewind record must still read cleanly.
    legacy = {
        "version": 1,
        "next_seq": 5,
        "records": [
            cp4.to_dict(),
            {
                "id": "cp-0005",
                "created_at": "2026-12-17T00:00:00Z",
                "label": "pre-rewind (before cp-0001)",
                "message_count": 1,
                "workspace_tree": None,
                "workspace_commit": None,
                "is_pre_rewind": True,
            },
        ],
    }
    atomic_write_bytes(
        store.checkpoint_dir / "index.json",
        (json.dumps(legacy) + "\n").encode("utf-8"),
    )
    atomic_write_bytes(
        store.checkpoint_dir / "cp-0005.json",
        (json.dumps({"items": items("legacy")}) + "\n").encode("utf-8"),
    )
    records = store.list_records()
    assert records[-1].is_pre_rewind is True
    assert store.get_record("cp-0005").is_pre_rewind is True
    assert store.load_items("cp-0005") == items("legacy")


def test_rewind_one_shot_truncates_future_checkpoints(tmp_path: Path) -> None:
    """Issue #55: a successful rewind invalidates checkpoints created after the
    target so the rewind cannot be undone by jumping back to a 'future' record."""
    home = tmp_path / "home"
    home.mkdir()
    workdir = tmp_path / "repo"
    _init_git_repo(workdir)
    code_file = workdir / "module.py"
    code_file.write_text("VERSION = 1\n", encoding="utf-8")
    _git(workdir, "add", "module.py")
    _git(workdir, "commit", "-m", "v1")

    sess = tmp_path / "sess"
    trace = tmp_path / "trace"
    cfg = _make_runtime_cfg(home, workdir, sess, trace)

    def handler(req: httpx.Request) -> httpx.Response:
        return _sse_response(content="ok")

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=_FakeShellBackend,
    ) as rt:
        rt.agent.run("seed")
        cp1 = rt.create_checkpoint(label="v1")
        code_file.write_text("VERSION = 2\n", encoding="utf-8")
        _git(workdir, "add", "module.py")
        _git(workdir, "commit", "-m", "v2")
        rt.agent.run("upgrade")
        cp2 = rt.create_checkpoint(label="v2")
        assert [r.id for r in rt.list_checkpoints()] == [cp1.id, cp2.id]

        rw = rt.rewind(cp1.id, mode="both")
        assert rw.chat_reverted and rw.code_reverted
        # The future checkpoint cp2 is gone; only the target survives.
        assert [r.id for r in rt.list_checkpoints()] == [cp1.id]
        assert not (rt.session_dir / ".state" / "checkpoints" / f"{cp2.id}.json").exists()
        assert code_file.read_text(encoding="utf-8") == "VERSION = 1\n"
        # Undoing the rewind by targeting the removed future record fails.
        with pytest.raises(ValueError, match="Unknown checkpoint"):
            rt.rewind(cp2.id, mode="both")
        # next_seq preserved: a fresh checkpoint is cp-0003, not a reused cp-0002.
        cp3 = rt.create_checkpoint(label="after rewind")
        assert cp3.id == "cp-0003"
