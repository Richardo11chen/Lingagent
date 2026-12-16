"""AST-based architecture boundary checks enforcing ARCHITECTURE.md invariants."""

from __future__ import annotations

import ast
from pathlib import Path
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
