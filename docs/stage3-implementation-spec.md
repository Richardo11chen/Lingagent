# Stage 3 实现细则与设计备忘

> **文档定位**：[../ARCHITECTURE.md](../ARCHITECTURE.md) 是项目的**唯一架构契约**；本文档记录 Stage 3（`context/`、`trace/`）的新增能力规划、工程约束与设计备忘，防止后续多轮开发偏离约定。

---

## 1. 纳入 Stage 3 的会话克隆与分叉能力（`/clone`、`/fork`）

- **架构兼容性**：两项能力均完全兼容现有架构，`core/` 无需破坏性改动，落在 `context/` 与接入层。

| 功能 | 归属模块 | 实现机制 | 关键边界 / 注意事项 |
|---|---|---|---|
| **`/clone`** | `context/` + 接入层 | 原子拷贝当前 `transcript.json` 生成新 `session_id` 与独立 `.trace/<session_id>/` | 可直接用于高风险重构、`/compact` 前备份或双模式 / 多模型 A/B 对比 |
| **`/fork`** | `context/` + 接入层 | 选定历史节点，按**安全 Turn 边界**截取 `items[:cut_idx]` 生成独立新会话 | 严禁在 `assistant(tool_calls)` 与 `tool(tool_call_id)` 之间截断；可附可选 `parent_session_id` 元数据 |

---

## 2. 给 Stage 3 的工程约束（防返工）

1. **纯函数抽取与三处复用（`context/`）**：将**“安全 Turn 边界识别”**与**“孤儿 `tool_call` 修补”**抽成独立纯函数，供 `compaction`、`/fork` 以及 [Stage 4](stage4-implementation-spec.md) 的 `/btw` 快照截取三处直接复用。
2. **内部状态统一收口到 `session_dir/.state/`**：所有内部状态文件（`transcript.last_good.json`、未来 `/rewind` 检查点索引等）统一放进 `session_dir/.state/`。由于 `session_dir` 与 `workdir` 物理分离，且 [Stage 1](stage1-implementation-spec.md) `PathPolicy` 在 `expose_transcript_path=True` 时也仅单文件放行 `transcript.json`，`.state/` 目录对模型天然完全不可见（既不可读也不可写）。
3. **PyPI 发布前门面同步**：`v0.3.0` 完结准备发布 PyPI 时，在 `pyproject.toml` 补齐 `[project.urls]` 并把 `README.md` 中的相对文档链接改为绝对 GitHub URL，避免 PyPI 页面 404。
