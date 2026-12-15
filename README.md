# lingagent

Minimal, cross-platform Python 3.12+ Agent Harness with a stable core and orthogonal extension packages.

面向 Python 3.12+、原生兼容 Windows / Linux 的轻量级 Agent Harness，采用“稳定内核 + 按扩展轴分包 + 独立接入层”架构。

## Core Principles

- **Stable core (`core/`)**: Data models, `typing.Protocol` interfaces, atomic/cross-platform IO, and a single `Profile`-driven `AgentLoop` with zero reverse imports.
- **Orthogonal extensions**: `tools/`, `providers/`, `context/`, and `trace/` never cross-import each other.
- **Cross-platform by default**: Pure `pathlib.Path` + UTF-8/LF/BOM preservation + real Git Bash (`bash -c`) on Windows and `/bin/bash -lc` on POSIX.
- **Minimal runtime dependencies**: Only `httpx>=0.28` in core dependencies.

## Roadmap & Status

- **Stage 1** (`core/` foundations + built-in `tools/`): Completed
- **Stage 2** (`providers/openai_chat.py`, `core/agent.py`, `cli/main.py`): Completed
- **Stage 3** (`context/`, `trace/`, dual-mode `assisted` & `freehand` CLI): In progress (`v0.3.0` milestone)
- **Stage 4** (streaming, multimodal, `tui/` / `web/`, `/rewind`, `/btw`): Planned

## Development

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run rumdl check .
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
```

## Documentation

- [ARCHITECTURE.md](https://github.com/Richardo11chen/Lingagent/blob/main/ARCHITECTURE.md) — Sole architectural contract
- [Stage 1 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage1-implementation-spec.md)
- [Stage 2 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage2-implementation-spec.md)
- [Stage 3 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage3-implementation-spec.md)
- [Stage 4 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage4-implementation-spec.md)
