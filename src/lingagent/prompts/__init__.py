"""Built-in system prompt loader backed by importlib.resources."""

from __future__ import annotations

from importlib import resources

__all__ = ["load_prompt"]


def load_prompt(name: str) -> str:
    """Load a built-in prompt template by filename from the lingagent.prompts package."""
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Invalid prompt name: {name!r}")
    resource = resources.files("lingagent.prompts").joinpath(name)
    if not resource.is_file():
        raise FileNotFoundError(f"Prompt template not found: {name!r}")
    return resource.read_text(encoding="utf-8")
