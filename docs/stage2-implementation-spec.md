# Stage 2 实现细则与设计备忘

> **文档定位**：[../ARCHITECTURE.md](../ARCHITECTURE.md) 是项目的**唯一架构契约**；本文档记录 Stage 2（`core/agent.py`、`providers/`、`cli/`）的补充工程约束与设计备忘，防止后续多轮开发偏离约定。

---

## 1. 给 Stage 2 的前置轻量约束（不提前写功能，只防返工）

- **无全局可变状态与同进程多实例并发**：`core/agent.py`（`AgentLoop`）与 `providers/`（如 `OpenAIChatProvider`）不得依赖模块级全局可变状态（如全局会话历史、全局活跃取消标记或共享单例请求状态），确保同进程可同时创建并运行多个独立 `AgentLoop` / `Provider` 实例，为 [Stage 4](stage4-implementation-spec.md) 的 `/btw` 只读并发追问铺路。
- **加回 CLI 入口声明**：落地 `src/lingagent/cli/main.py` 时，同步在 `pyproject.toml` 加回 `[project.scripts]`（`lingagent = "lingagent.cli.main:main"`）。

---

## 2. 工具输出截断预算最小值约束（待实施）

> **状态：待实施（方案已记录，尚未修改代码）**

### 2.1 背景问题
1. Stage 1 遗留的 `Profile.tool_output_max_chars`（`core/types.py`，默认 `40_000`）与 `ToolContext.tool_output_max_chars`（`tools/registry.py`）尚未做下限校验。
2. 若配置值过小（`< len(marker)`），`core/io.py:truncate_middle()` 会静默退化为 `content[:max_chars]`，丢失截断标记与 `full_path` 提示。
3. 若配置值 `<= 0`，`tools/registry.py`（L143）会直接跳过截断逻辑，存在误填 `0` 撑爆上下文的风险。

### 2.2 建议方案（实施前需先核对 `ARCHITECTURE.md`）
1. **定义统一最小值常量**：
   - 在 `src/lingagent/core/types.py` 定义 `MIN_TOOL_OUTPUT_MAX_CHARS = 1_000`（已拍板），确保扣掉截断标记和较长 `full_path` 后仍能保留有效头尾正文；同步更新 `ARCHITECTURE.md` 与 `__all__`。
2. **在构造/注册期 Fail Fast 校验（不要放到 `truncate_middle()` 里抛错）**：
   - `Profile.__post_init__`（`core/types.py`）：校验 `tool_output_max_chars >= MIN_TOOL_OUTPUT_MAX_CHARS`，否则抛 `ValueError`（明确提示最小值与当前值）。
   - `ToolContext.__post_init__`（`tools/registry.py`）：同样校验 `tool_output_max_chars >= MIN_TOOL_OUTPUT_MAX_CHARS`。
   - `ToolRegistry.__init__`（`tools/registry.py`）：对显式设置了 `tool.max_output_chars is not None` 的工具，同样校验 `>= MIN_TOOL_OUTPUT_MAX_CHARS`（为 `None` 时沿用 `ctx.tool_output_max_chars`）。
   - 取消 `<= 0` 作为“隐式关闭截断”的开关（如后续确需关闭截断，应改为显式配置而非 `0`）。
3. **保留 `truncate_middle()` 的纯函数安全兜底**：
   - `truncate_middle()` 自身不引入下限异常（方便单元测试用小预算测算法，也防止极端超长路径崩主循环）。
   - 可选优化：当 `len(marker) >= max_chars` 且 `max_chars >= 4` 时，退化为 `content[:max_chars - 3] + "..."` 而非完全无提示硬截；`max_chars <= 3` 再退化为 `content[:max_chars]`。
4. **存量测试、文档与交付要求**：
   - `tests/test_registry.py` 中现有两处用例需同步调整：
     - `test_tool_max_output_chars_overrides_ctx`（L213，当前用 `max_output_chars=100`）；
     - `test_zero_max_chars_never_spills`（L231，当前测 `tool_output_max_chars = 0` 不落盘），应改为验证非法值（`0`、负数、小于最小值）在构造/注册期抛出 `ValueError`。
   - 同步补充 `Profile` / `ToolContext` / `ToolRegistry` 的下限校验单测；同步更新 `ARCHITECTURE.md`、`src/lingagent/core/__init__.py` 与 `src/lingagent/__init__.py` 的 `__all__`。
   - 在独立分支开发，交付前跑通 `ruff`、`pyright`、`pytest`。
