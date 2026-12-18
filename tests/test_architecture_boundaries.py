"""AST-based architecture boundary checks enforcing ARCHITECTURE.md invariants."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "lingagent"
PACKAGE_SRC_ROOT = SRC_ROOT.parent
EXTENSION_PACKAGES = ("tools", "providers", "context", "trace")
ENTRY_PACKAGES = ("cli", "tui", "web")
SHARED_ENTRY_MODULES = ("runtime",)


def _is_subpackage(module_name: str, target_prefix: str) -> bool:
    return module_name == target_prefix or module_name.startswith(f"{target_prefix}.")


def _extract_imported_modules_from_source(
    source: str,
    py_file: Path,
    package_src_root: Path = PACKAGE_SRC_ROOT,
) -> list[str]:
    tree = ast.parse(source, filename=str(py_file))
    pkg_parts = py_file.relative_to(package_src_root).parent.parts
    imports: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                up = node.level - 1
                assert up <= len(pkg_parts), (
                    f"Relative import level {node.level} escapes source root in {py_file}"
                )
                anchor = pkg_parts[: len(pkg_parts) - up]
                base_parts = list(anchor)
                if node.module:
                    base_parts.extend(node.module.split("."))
                base = ".".join(base_parts)

            for alias in node.names:
                if alias.name == "*":
                    if base:
                        imports.append(base)
                else:
                    imports.append(f"{base}.{alias.name}" if base else alias.name)
    return imports


def _extract_imported_modules(py_file: Path) -> list[str]:
    return _extract_imported_modules_from_source(py_file.read_text(encoding="utf-8"), py_file)


def test_core_only_imports_stdlib_and_core() -> None:
    core_dir = SRC_ROOT / "core"
    for py_file in core_dir.rglob("*.py"):
        for mod in _extract_imported_modules(py_file):
            top_level = mod.split(".", 1)[0]
            assert top_level in sys.stdlib_module_names or _is_subpackage(mod, "lingagent.core"), (
                f"{py_file} must only import stdlib or lingagent.core.*, got {mod}"
            )


def test_core_types_only_imports_stdlib() -> None:
    types_file = SRC_ROOT / "core" / "types.py"
    for mod in _extract_imported_modules(types_file):
        top_level = mod.split(".", 1)[0]
        assert top_level in sys.stdlib_module_names, (
            f"core/types.py must only import stdlib, got {mod}"
        )


def test_core_protocols_only_imports_stdlib_and_core_types() -> None:
    protocols_file = SRC_ROOT / "core" / "protocols.py"
    for mod in _extract_imported_modules(protocols_file):
        top_level = mod.split(".", 1)[0]
        assert top_level in sys.stdlib_module_names or _is_subpackage(
            mod, "lingagent.core.types"
        ), f"core/protocols.py must only import stdlib or lingagent.core.types, got {mod}"


def test_extension_packages_do_not_cross_import() -> None:
    for pkg in EXTENSION_PACKAGES:
        pkg_dir = SRC_ROOT / pkg
        if not pkg_dir.exists():
            continue
        forbidden_targets = tuple(
            f"lingagent.{other}"
            for other in (*EXTENSION_PACKAGES, *ENTRY_PACKAGES, *SHARED_ENTRY_MODULES)
            if other != pkg
        )
        for py_file in pkg_dir.rglob("*.py"):
            for mod in _extract_imported_modules(py_file):
                assert not any(_is_subpackage(mod, target) for target in forbidden_targets), (
                    f"{py_file} must not import {mod}"
                )


def test_import_extractor_catches_relative_top_level_and_third_party() -> None:
    core_types = SRC_ROOT / "core" / "types.py"
    sample = "\n".join(
        [
            "from ..tools import registry",
            "from .. import tui",
            "from .. import runtime",
            "from . import io",
            "from lingagent import tools, web",
            "from lingagent import runtime",
            "import httpx",
        ]
    )
    extracted = _extract_imported_modules_from_source(sample, core_types)
    assert "lingagent.tools.registry" in extracted
    assert "lingagent.tui" in extracted
    assert "lingagent.runtime" in extracted
    assert "lingagent.core.io" in extracted
    assert "lingagent.tools" in extracted
    assert "lingagent.web" in extracted
    assert "httpx" in extracted


def test_public_facade_exports_importable() -> None:
    import lingagent

    assert hasattr(lingagent, "__all__")
    assert len(lingagent.__all__) > 0
    for symbol in lingagent.__all__:
        assert hasattr(lingagent, symbol), f"Missing exported symbol: {symbol}"


def test_textual_imports_confined_to_tui_implementation() -> None:
    # Zero-textual cold start: only tui/ implementation modules may import
    # textual; tui/__init__.py itself must stay import-light (lazy run_tui).
    tui_dir = SRC_ROOT / "tui"
    for py_file in SRC_ROOT.rglob("*.py"):
        if tui_dir.exists() and py_file.is_relative_to(tui_dir) and py_file.name != "__init__.py":
            continue
        for mod in _extract_imported_modules(py_file):
            assert mod.split(".", 1)[0] != "textual", (
                f"{py_file} must not import textual outside tui/ implementation modules (got {mod})"
            )


def test_tui_does_not_import_cli() -> None:
    tui_dir = SRC_ROOT / "tui"
    if not tui_dir.exists():
        return
    for py_file in tui_dir.rglob("*.py"):
        for mod in _extract_imported_modules(py_file):
            assert not _is_subpackage(mod, "lingagent.cli"), (
                f"{py_file} must not reverse-import the CLI entry layer (got {mod})"
            )


_COLD_START_CODE = """
import importlib.abc
import io
import json
import sys
from pathlib import Path


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "textual" or fullname.startswith("textual."):
            raise ImportError("blocked: " + fullname)
        return None


sys.meta_path.insert(0, _Blocker())

import httpx
import lingagent
import lingagent.tui
from lingagent.cli.main import main
from lingagent.providers import OpenAIChatProvider, ProviderRegistry

assert callable(lingagent.tui.run_tui)  # lazy entry imports fine without textual

root = Path(sys.argv[1])
work = root / "work"
work.mkdir()


def handler(req):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "model": "gpt-test",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


transport = httpx.MockTransport(handler)
registry = ProviderRegistry()
registry.register("openai", lambda **kw: OpenAIChatProvider(transport=transport, **kw))


class _StubBackend:
    os_name = "posix"

    def run(self, command, *, cwd, output_file, timeout_s, cancel=None,
            redact_env_keys=None):
        raise AssertionError("shell must not run in this probe")


env = {"OPENAI_API_KEY": "sk-test"}
factory = lambda: _StubBackend()
results = {}

home_cli = root / "home_cli"
results["cli"] = main(
    ["--cli", "--model", "gpt-test", "--workdir", str(work)], env=env, home=home_cli,
    out=io.StringIO(), err=io.StringIO(), input_fn=lambda _: "/exit",
    provider_registry=registry, shell_backend_factory=factory,
)

home_prompt = root / "home_prompt"
results["prompt"] = main(
    ["--model", "gpt-test", "--no-stream", "-p", "hi", "--workdir", str(work)],
    env=env, home=home_prompt,
    out=io.StringIO(), err=io.StringIO(),
    provider_registry=registry, shell_backend_factory=factory,
)

home_default = root / "home_default"
results["default"] = main(
    ["--model", "gpt-test", "--workdir", str(work)], env=env, home=home_default,
    out=io.StringIO(), err=io.StringIO(), input_fn=lambda _: "/exit",
    provider_registry=registry, shell_backend_factory=factory, is_tty=lambda: True,
)

home_guard = root / "home_guard"
err = io.StringIO()
results["tui_guard"] = main(
    ["--tui", "--model", "gpt-test", "--workdir", str(work)], env=env, home=home_guard,
    out=io.StringIO(), err=err, is_tty=lambda: True,
)
results["hint"] = err.getvalue()
results["residue"] = (home_guard / ".lingagent").exists()
print(json.dumps(results))
"""


def test_clean_subprocess_without_textual_still_routes(tmp_path: Path) -> None:
    # A meta_path blocker proves the whole package imports and all plain modes
    # (including the default route) work with textual absent; --tui must fail
    # fast with the CLI-only hint and leave zero session/trace residue behind.
    proc = subprocess.run(
        [sys.executable, "-c", _COLD_START_CODE, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    results = json.loads(proc.stdout.strip().splitlines()[-1])
    assert results["cli"] == 0
    assert results["prompt"] == 0
    assert results["default"] == 0
    assert results["tui_guard"] == 2
    assert "CLI-only release" in results["hint"]
    assert results["residue"] is False
