# Stage 4 实现细则与设计备忘

> **文档定位**：[../ARCHITECTURE.md](../ARCHITECTURE.md) 是项目的**唯一架构契约**；本文档记录 Stage 4（`providers/`、`tools/`、`tui/`、`web/`）的新增能力规划与流式/多模态备忘，确保在不破坏 `core/` 的前提下按需扩展。

---

## 1. 纳入 Stage 4 的回滚与并发追问能力（`/rewind`、`/btw`）

- **架构兼容性**：两项能力均完全兼容现有架构，`core/` 无需破坏性改动，全部落在扩展包与接入层。

| 功能 | 归属模块 | 实现机制 | 关键边界 / 注意事项 |
|---|---|---|---|
| **`/rewind`** | `tools/`（`ToolHook`）+ `context/` | 每轮/写工具前用临时 `GIT_INDEX_FILE` + `git write-tree` + `git commit-tree` 写入私有 ref（如 `refs/lingagent/checkpoints/...`），并绑定该 Turn 对话快照 | 不污染用户 `git status` 与提交历史；跳过 `.gitignore` 产物；非 Git 目录降级为仅回滚对话；支持“仅恢复代码”或“代码 + `TranscriptStore.apply_replacement()` 同步回滚”；检查点索引按 [Stage 3 约束](stage3-implementation-spec.md) 存放在 `session_dir/.state/` |
| **`/btw`** | `tui/` / `web/` + `Profile` + `AgentLoop` 多实例 | 截取主会话上下文快照注入**纯内存 `TranscriptStore`**，用独立 `AgentLoop` 跑多轮只读追问，对主上下文零写入；结论可按需 `append` 晋升回主对话 | 只读双保险：`Profile(enabled_tools=["read_file", ...], expose_transcript_path=False)` + `PathPolicy(allowed_write_roots=())`；**快照截取时若主线程正执行工具，必须回退到上一完整 Turn 边界或修补末尾孤儿 `tool_call`**（复用 [Stage 3](stage3-implementation-spec.md) 纯函数），防 API 400；真正不打断主任务的并行交互由 Stage 4 异步/多线程 UI 承接 |

---

## 2. 流式输出与多模态备忘

- **`acceptingUpdates` 接收闸门模式**（吸收自 Pi）：Stage 1～3 为同步执行，无需引入；进入 Stage 4 实现流式输出与实时 TUI 进度推送时，建议在进度回调侧引入 `acceptingUpdates` 闸门，防止工具或流式调用结束后残留异步回调乱序吐事件。
- **多模态读取**：`read_file` 的图片识别/缩放能力留待 Stage 4 多模态消息协议接入后再按需扩展。
- **按需加回可选依赖分组**：落地 `tui/`、Vertex 或 LiteLLM 扩展时，在 `pyproject.toml` 同步加回 `[project.optional-dependencies]` 对应分组（`tui` / `vertex` / `litellm`）。

---

## 3. 核心契约待评估项

- **`Profile.context_strategy` 类型收窄权衡（`core/types.py`）**：
  - 当前 `Profile.context_strategy` 为裸 `str`，在接入层按字符串分派策略。
  - **权衡**：收窄为 `Literal["pass_through", "batch_threshold"]` 可让 `pyright` 静态拦截拼写错误并消除接入层不可达分支；但若 Stage 4 决定引入类似 `ProviderRegistry` 的外部可注册策略（如 `ContextStrategyRegistry`），`Literal` 会限制自定义策略扩展。
  - **决策触发条件**：与后续 `core/types.py` 契约调整窗口一并评估——若确定仅支持内置策略则收窄为 `Literal`；若开放外部策略注册则保持 `str` 并配套注册表。
