"""Unit tests for lingagent.tools.bash (fake backend units + real smoke test)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import pytest

from lingagent.core.io import PathPolicy
from lingagent.core.types import CancelledError, ShellRunResult, ToolResult
from lingagent.tools.bash import BashTool
from lingagent.tools.registry import ToolContext, ToolRegistry
from lingagent.tools.shell import ShellBackendError, create_shell_backend


class FakeBackend:
    def __init__(
        self,
        os_name: str = "posix",
        exit_code: int | None = 0,
        preview: str = "ok",
        timed_out: bool = False,
        cancelled: bool = False,
        output_limit_exceeded: bool = False,
    ) -> None:
        self.os_name = os_name
        self.exit_code = exit_code
        self.preview = preview
        self.timed_out = timed_out
        self.cancelled = cancelled
        self.output_limit_exceeded = output_limit_exceeded
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "command": command,
                "cwd": cwd,
                "output_file": output_file,
                "timeout_s": timeout_s,
                "cancel": cancel,
                "redact_env_keys": redact_env_keys,
            }
        )
        # Simulate the real backend's direct-to-disk capture.
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(self.preview, encoding="utf-8")
        return ShellRunResult(
            exit_code=self.exit_code,
            output_file=output_file,
            output_preview=self.preview,
            timed_out=self.timed_out,
            cancelled=self.cancelled,
            output_limit_exceeded=self.output_limit_exceeded,
        )


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    workdir = tmp_path / "work"
    workdir.mkdir()
    policy = PathPolicy.from_dirs(workdir)
    return ToolContext(
        workdir=workdir,
        policy=policy,
        output_dir=tmp_path / "outputs",
        tool_output_max_chars=1000,
    )


def test_description_adapts_to_os() -> None:
    windows = BashTool(FakeBackend(os_name="windows")).description
    posix = BashTool(FakeBackend(os_name="posix")).description
    assert "Git Bash" in windows
    assert "trap" in windows
    # Honest caveat: force-kill on timeout/cancel may skip EXIT traps.
    assert "force-killed" in windows
    assert "EXIT traps" in windows
    assert "nohup" in posix
    assert "Git Bash" not in posix


def test_timeout_default_and_validation(ctx: ToolContext) -> None:
    backend = FakeBackend()
    tool = BashTool(backend)
    assert "max 600" in tool.parameters["properties"]["timeout_s"]["description"]
    assert not tool.execute({"command": "true"}, ctx).is_error
    assert backend.calls[0]["timeout_s"] == 120

    tool.execute({"command": "true", "timeout_s": 30}, ctx)
    assert backend.calls[1]["timeout_s"] == 30

    for bad in (0, -1, 601):
        result = tool.execute({"command": "true", "timeout_s": bad}, ctx)
        assert result.is_error
        assert "between 1 and 600" in result.content
    assert len(backend.calls) == 2  # invalid timeouts never reach the backend
    assert len(list(ctx.output_dir.iterdir())) == 2


def test_timeout_unbounded_max_timeout_none(ctx: ToolContext) -> None:
    backend = FakeBackend()
    tool = BashTool(backend, default_timeout_s=90, max_timeout_s=None)
    desc = tool.parameters["properties"]["timeout_s"]["description"]
    assert "default 90" in desc
    assert "max" not in desc

    res = tool.execute({"command": "true", "timeout_s": 3600}, ctx)
    assert not res.is_error
    assert backend.calls[0]["timeout_s"] == 3600

    for bad in (0, -5):
        err = tool.execute({"command": "true", "timeout_s": bad}, ctx)
        assert err.is_error
        assert "at least 1 second" in err.content
    assert len(backend.calls) == 1
    assert len(list(ctx.output_dir.iterdir())) == 1


def test_bash_tool_init_validation_and_instance_isolation() -> None:
    backend = FakeBackend()
    for kwargs in (
        {"default_timeout_s": 0},
        {"default_timeout_s": True},
        {"default_timeout_s": 1.5},
        {"max_timeout_s": 0},
        {"max_timeout_s": -1},
        {"max_timeout_s": True},
        {"max_timeout_s": 1.5},
        {"default_timeout_s": 200, "max_timeout_s": 100},
        # A bare str is an Iterable[str] of characters: must be rejected, not shredded.
        {"redact_env_keys": "MY_SECRET"},
        {"redact_env_keys": b"MY_SECRET"},
        {"redact_env_keys": [""]},
        {"redact_env_keys": ["  "]},
        {"redact_env_keys": [123]},
    ):
        with pytest.raises(ValueError):
            BashTool(backend, **kwargs)  # type: ignore[arg-type]

    # Any non-str iterable of non-empty strings works, including generators.
    tool = BashTool(backend, redact_env_keys=(k for k in ("MY_SECRET", " GH_TOKEN ")))
    assert tool._redact_env_keys == frozenset({"MY_SECRET", "GH_TOKEN"})

    assisted = BashTool(backend, max_timeout_s=600)
    freehand = BashTool(backend, max_timeout_s=None)
    assert assisted.parameters is not freehand.parameters
    assert "max 600" in assisted.parameters["properties"]["timeout_s"]["description"]
    assert "max" not in freehand.parameters["properties"]["timeout_s"]["description"]

    assisted.parameters["properties"]["timeout_s"]["description"] = "mutated"
    assert "mutated" not in freehand.parameters["properties"]["timeout_s"]["description"]


def test_exit_code_semantics_without_heuristics(ctx: ToolContext) -> None:
    tool = BashTool(FakeBackend(exit_code=0, preview="out"))
    result = tool.execute({"command": "true"}, ctx)
    assert not result.is_error
    assert result.content == "out"
    assert result.output_file is not None

    # grep-style exit 1 must be an error like any other non-zero code
    tool = BashTool(FakeBackend(exit_code=1, preview=""))
    result = tool.execute({"command": "grep x file"}, ctx)
    assert result.is_error
    assert "Command exited with code 1" in result.content


def test_timeout_result_is_error_text(ctx: ToolContext) -> None:
    tool = BashTool(FakeBackend(exit_code=137, timed_out=True))
    result = tool.execute({"command": "sleep 999", "timeout_s": 30}, ctx)
    assert result.is_error
    assert "timed out after 30s" in result.content


def test_cancelled_raises_cancelled_error(ctx: ToolContext) -> None:
    tool = BashTool(FakeBackend(exit_code=None, cancelled=True))
    with pytest.raises(CancelledError):
        tool.execute({"command": "sleep 999"}, ctx)


def test_api_key_env_forwarded_for_redaction(ctx: ToolContext) -> None:
    backend = FakeBackend()
    ctx.api_key_env = "MY_PROVIDER_KEY"
    BashTool(backend).execute({"command": "true"}, ctx)
    assert backend.calls[0]["redact_env_keys"] == {"MY_PROVIDER_KEY"}

    ctx.api_key_env = None
    BashTool(backend).execute({"command": "true"}, ctx)
    assert backend.calls[1]["redact_env_keys"] is None

    # Configured keys are additive: union with api_key_env, never a replacement.
    ctx.api_key_env = "MY_PROVIDER_KEY"
    tool = BashTool(backend, redact_env_keys=["GH_TOKEN", "MY_SECRET"])
    tool.execute({"command": "true"}, ctx)
    assert backend.calls[2]["redact_env_keys"] == {"MY_PROVIDER_KEY", "GH_TOKEN", "MY_SECRET"}

    ctx.api_key_env = None
    tool.execute({"command": "true"}, ctx)
    assert backend.calls[3]["redact_env_keys"] == {"GH_TOKEN", "MY_SECRET"}

    # Empty configuration keeps the legacy None passthrough.
    BashTool(backend, redact_env_keys=[]).execute({"command": "true"}, ctx)
    assert backend.calls[4]["redact_env_keys"] is None


def test_registry_integration_no_double_spill(ctx: ToolContext) -> None:
    backend = FakeBackend(preview="z" * 5000)
    registry = ToolRegistry([BashTool(backend)])
    result = registry.dispatch("bash", {"command": "yes"}, ctx)
    assert len(result.content) <= 1000
    assert result.output_file is not None
    assert result.output_file == ctx.output_dir / "output-0001.log"
    assert result.output_file.read_text(encoding="utf-8") == "z" * 5000
    assert list(ctx.output_dir.iterdir()) == [result.output_file]


def test_real_backend_smoke(ctx: ToolContext) -> None:
    try:
        backend = create_shell_backend()
    except ShellBackendError as exc:
        pytest.skip(f"shell unavailable: {exc}")
    registry = ToolRegistry([BashTool(backend)])
    result = registry.dispatch("bash", {"command": "echo smoke-ok"}, ctx)
    assert not result.is_error
    assert "smoke-ok" in result.content


def test_output_limit_result_is_error_text(ctx: ToolContext) -> None:
    tool = BashTool(FakeBackend(exit_code=137, preview="spam", output_limit_exceeded=True))
    result = tool.execute({"command": "yes"}, ctx)
    assert result.is_error
    assert "exceeded the size limit" in result.content
    assert "head or tail" in result.content
    assert result.output_file is not None


def test_output_limit_does_not_raise_cancelled(ctx: ToolContext) -> None:
    tool = BashTool(FakeBackend(exit_code=137, output_limit_exceeded=True))
    result = tool.execute({"command": "yes"}, ctx)
    assert isinstance(result, ToolResult)
    assert result.is_error
    assert "timed out" not in result.content
