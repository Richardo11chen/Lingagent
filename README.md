# lingagent

[![PyPI](https://img.shields.io/pypi/v/lingagent)](https://pypi.org/project/lingagent/)
[![CI](https://github.com/Richardo11chen/Lingagent/actions/workflows/ci.yml/badge.svg)](https://github.com/Richardo11chen/Lingagent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Minimal, cross-platform Python 3.12+ Agent Harness with a stable core and orthogonal extension packages.

面向 Python 3.12+、原生兼容 Windows / Linux 的轻量级 Agent Harness：LLM 决策、harness 派发工具，
带权限门禁、思考强度档位、会话回退与完整调用追踪。唯一运行依赖 `httpx>=0.28`。

> **TUI 为可选功能**：0.3.0 曾以 CLI-only 发布；Textual TUI 现已恢复为可选 `[tui]` extra，
> 随 0.4.0 分发（`pip install lingagent[tui]`，见下文「TUI 状态」）。核心运行依赖仍仅 `httpx`。

## 安装

需要 Python 3.12+。Windows 上 bash 工具依赖 [Git Bash](https://git-scm.com/downloads)（随 Git for Windows 安装）。

```bash
# 推荐：隔离环境 + 全局命令
uv tool install lingagent

# 等价方式
pip install lingagent
pipx install lingagent

# 附带可选 Textual TUI（额外安装 textual）
pip install "lingagent[tui]"
uv tool install "lingagent[tui]"

# 升级
uv tool upgrade lingagent
```

## 快速上手

```bash
# 1. 设置 API key 与模型（OpenAI 或兼容端点）
export OPENAI_API_KEY=sk-...          # PowerShell: $env:OPENAI_API_KEY = "sk-..."
export LINGAGENT_MODEL=gpt-5          # PowerShell: $env:LINGAGENT_MODEL = "gpt-5"

# 2. 交互式 REPL（默认 assisted 档）
lingagent

# 3. 单条指令跑完即退（适合脚本 / headless）
lingagent -p "给 README 加一个目录"
```

`lingagent --help` 列出全部旗标；模型必填（`--model` / `LINGAGENT_MODEL` / TOML 三选一）。

## 执行档：assisted 与 freehand

- **`assisted`（默认）**：逐步协作，上下文按 `batch_threshold` 策略自动压缩，
  bash 命令超时上限 600s。适合日常中小任务与中档模型。

- **`freehand`**：面向长任务的自主执行档，亮点：
  - **status line 驱动的记忆自管理**：wire-only 状态行（`turn` / `tokens` / `cum` /
    `elapsed`）只临时附在请求末尾，让模型实时自知步数预算与上下文占用；
    配合 freehand 提示词「Manage context deliberately」约束，模型自主决定何时
    收敛总结、只保留目标/决策/路径/发现，而不是被 harness 盲目自动截断。
    状态行不落盘、不污染 system prompt；
  - **完整历史不自动压缩**（`pass_through` 上下文策略），长任务脉络不丢失，
    需要时手动 `/compact`；
  - **模型可见自身 transcript 路径**，长任务中可回读自己的完整历史；
  - **bash 超时无上限**（assisted 为 600s），长构建/测试不被拦腰截断；
  - 安全网不减：检查点 + `/rewind` 一次性回退、权限门禁照常生效。

  **建议搭配前沿旗舰模型**：freehand 对规划能力与长上下文纪律要求高，
  中档模型建议用 assisted。

## 配置文件

两处 TOML 可选：**工作目录 `lingagent.toml`**（项目级）与 **`~/.lingagent/config.toml`**（用户级）。
优先级：**CLI 旗标 > 环境变量（`LINGAGENT_*`）> 项目 TOML > 用户 TOML > 默认值**。

```toml
# lingagent.toml 示例
profile = "assisted"
provider = "openai"                  # openai | openai-compatible | anthropic
model = "gpt-5"
# base_url = "https://api.deepseek.com"  # openai-compatible 必填
# vendor = "deepseek"                # 多厂商互切时按厂商标注（见下）
thinking_effort = "off"              # off | low | medium | high
permission_mode = "auto"             # request-review | auto | turbo
timeout_s = 120.0
max_turns = 100
# context_window = 128000
tool_output_max_chars = 40000
# bash_max_timeout_s = 600
allow_outside_workdir = false
stream = true
# redact_env_keys = ["MY_SECRET"]
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `profile` | str | `"assisted"` | 执行档：`assisted` / `freehand` |
| `provider` | str | `"openai"` | `openai` / `openai-compatible` / `anthropic` |
| `model` | str | **必填** | 模型 ID |
| `base_url` | str | 无 | API 端点；`openai-compatible` 必填 |
| `api_key_env` | str | 按 provider | 存放 key 的**环境变量名**（默认 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`）；TOML 禁止明文 `api_key` |
| `vendor` | str | provider 名 | 厂商私有字段的方言标签，跨厂商切换模型时自动隔离防 400（见下） |
| `thinking_effort` | str | `"off"` | 思考强度：`off` / `low` / `medium` / `high` |
| `permission_mode` | str | `"auto"` | 权限门禁：`request-review` / `auto` / `turbo` |
| `timeout_s` | float | `120.0` | HTTP 请求超时（秒） |
| `max_turns` | int | `100` | 单次 run 的 ReAct 步数上限 |
| `context_window` | int | 无 | 模型上下文窗口（token），供 status line 报窗口预算 |
| `tool_output_max_chars` | int | `40000` | 工具输出截断预算（≥1000），超限落盘 |
| `bash_max_timeout_s` | int | assisted `600`；freehand 无上限 | bash 命令允许的超时上限 |
| `allow_outside_workdir` | bool | `false` | 允许读写工作目录之外的文件 |
| `stream` | bool | `true` | SSE 流式输出 |
| `context_strategy` | str | 按 profile | 压缩策略：assisted=`batch_threshold`，freehand=`pass_through` |
| `redact_env_keys` | list[str] | `[]` | bash 输出中额外脱敏的环境变量名（内置脱敏列表之外追加） |

`--workdir` / `--session-dir` / `--resume` / `--trace-dir` 为 CLI-only 旗标，不进 TOML。

**`vendor` 何时填**：兼容端点的响应常带厂商私有字段（如 DeepSeek 的 `reasoning_content`）。
harness 把它们原样落盘并打上 `vendor` 标签，发包时只解包同标签字段。官方 OpenAI / Anthropic
不用填；用 `openai-compatible` 接多家不同厂商、且同一会话可能互切时，给每家配不同标签
（如 `deepseek` / `qwen`），否则旧厂商的私有字段会发给新厂商，可能报 400。

## 功能一览

- **双执行档**：`assisted` 逐步协作 / `freehand` 自主执行（详见上节）。
- **权限门禁**（`--mode` / `/mode`）：`request-review`（全部询问）、`auto`（默认：只读放行，
  写文件与 shell 单键审批）、`turbo`（全部放行，headless 无人值守用）。
  审批键位：**Enter 批准 / Esc 拒绝 / a 本会话始终允许**；Ctrl+C 取消整个 run。
  拒绝原因会回传模型继续推理；非交互终端下 auto 自动拒绝并提示改用 `--mode turbo`。
- **思考强度**（`--effort` / `/effort`）：`off`（默认）/ `low` / `medium` / `high`，
  按厂商映射（OpenAI `reasoning_effort`、Anthropic thinking budget）；`--show-thinking`
  可实时观察模型思考流。
- **会话管理**：`/rewind` 一次性回退聊天/代码（无参回最近检查点）、`/compact` 上下文压缩、
  `/clone`、`/fork`、`--resume <session-dir>` 续接历史会话。
- **只读旁路**：`/btw` 开一个不污染主会话的多轮只读问答。
- **SSE 流式输出**、跨厂商 `raw_extra` 隔离、工具输出超限落盘、完整调用追踪（trace）。

## 架构优点

- **稳定内核 + 正交扩展**：`core/` 只有数据模型、`Protocol` 接口与单一主循环，
  零反向导入；`tools/` / `providers/` / `context/` / `trace/` 四个扩展包互不交叉导入，
  任一轴都可独立替换或新增（加一个 provider 不碰工具，换一个压缩策略不碰内核）。
- **Profile 驱动，无名称分支**：内核不按 profile 名字写 if-else，行为差异全部来自
  正交能力字段（工具集、压缩策略、status line 开关等），新档位零内核改动。
- **最小依赖，无 SDK 锁定**：唯一运行依赖 `httpx>=0.28`；OpenAI / Anthropic /
  任意兼容端点都是薄适配层，协议归一化后内核只见统一接口。
- **跨平台 IO 契约**：纯 `pathlib` + UTF-8/LF/BOM 保留 + 原子写；
  Windows 走真 Git Bash，POSIX 走 `/bin/bash`，行为一致。
- **全注入式、完全离线可测**：transport / shell / 键读取器皆可注入，
  655 项测试零网络、Windows 与 Linux CI 全绿。

## REPL 指令

| 指令 | 作用 |
| --- | --- |
| `/btw [question]` | 只读多轮旁路会话 |
| `/rewind [id\|list] [--chat\|--code]` | 回退聊天/代码（无参 = 最近检查点） |
| `/compact [focus]` | 压缩上下文 |
| `/clone [target_dir]` | 克隆当前会话 |
| `/fork [idx] [target_dir]` | 列出安全分叉点 / 在指定切点分叉 |
| `/status` | 会话状态与累计 token |
| `/effort [level]` | 查询/设定思考强度 |
| `/mode [mode]` | 查询/设定权限模式 |
| `/exit` | 退出（POSIX Ctrl+D；Windows Ctrl+Z 后回车；或 2 秒内连按两次 Ctrl+C） |

## TUI 状态

实验性 Textual TUI（`src/lingagent/tui/`）以可选 `[tui]` extra 提供：`pip install "lingagent[tui]"`
（或 `uv tool install "lingagent[tui]"`）会额外安装 textual，随后 `lingagent --tui` 启动
（`--tui` 与 `--cli` 互斥）。不带 `[tui]` 的基础安装不含 textual：`import lingagent` 与 CLI 照常工作，
`--tui` 在 `create_runtime` 之前干净退出 2 并提示安装 `[tui]`，不留 session/trace 残留。
源码检出亦可 `uv sync && uv run lingagent --tui`（dev 组经 `lingagent[tui]` 带入 textual）。

## Roadmap & Status

- **Stage 1**（`core/` 底座 + 内置 `tools/`）：已完成
- **Stage 2**（`providers/openai_chat.py`、`core/agent.py`、`cli/main.py`）：已完成
- **Stage 3**（`context/`、`trace/`、assisted / freehand 双档 CLI）：已完成
- **Stage 4**：CLI 侧已完成（SSE 流式、`/rewind`、`/btw`、思考强度、权限门禁，随 0.3.0 发布）；
  TUI 以可选 `[tui]` extra 提供（`/btw` 抽屉、rewind/fork 模态、命令补全）；web / 多模态规划中

## Development

需要 Python 3.12+ 与 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync                     # dev 组经 lingagent[tui] 带入 textual，可运行 --tui 与 TUI 测试
uv run rumdl check .
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
```

架构约定见 [ARCHITECTURE.md](ARCHITECTURE.md)（唯一架构契约）：稳定内核零反向导入，
`tools/` / `providers/` / `context/` / `trace/` 四个扩展包互不交叉导入。

## Documentation

- [ARCHITECTURE.md](https://github.com/Richardo11chen/Lingagent/blob/main/ARCHITECTURE.md) — Sole architectural contract
- [Stage 1 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage1-implementation-spec.md)
- [Stage 2 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage2-implementation-spec.md)
- [Stage 3 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage3-implementation-spec.md)
- [Stage 4 Spec](https://github.com/Richardo11chen/Lingagent/blob/main/docs/stage4-implementation-spec.md)

## License

[MIT](LICENSE)
