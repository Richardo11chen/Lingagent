# Stage 2 实现细则与设计备忘

> **文档定位**：[../ARCHITECTURE_DESIGN.md](../ARCHITECTURE_DESIGN.md) 是项目的**唯一架构契约**；本文档记录 Stage 2（`core/agent.py`、`providers/`、`cli/`）的补充工程约束与设计备忘，防止后续多轮开发偏离约定。

---

## 1. 给 Stage 2 的前置轻量约束（不提前写功能，只防返工）

- **无全局可变状态与同进程多实例并发**：`core/agent.py`（`AgentLoop`）与 `providers/`（如 `OpenAIChatProvider`）不得依赖模块级全局可变状态（如全局会话历史、全局活跃取消标记或共享单例请求状态），确保同进程可同时创建并运行多个独立 `AgentLoop` / `Provider` 实例，为 [Stage 4](stage4-implementation-spec.md) 的 `/btw` 只读并发追问铺路。
