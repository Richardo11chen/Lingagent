# Stage 2 实现细则与设计备忘

> **文档定位**：[../ARCHITECTURE.md](../ARCHITECTURE.md) 是项目的**唯一架构契约**；本文档记录 Stage 2（`core/agent.py`、`providers/`、`cli/`）的补充工程约束与设计备忘，防止后续多轮开发偏离约定。

---

## 1. 给 Stage 2 的前置轻量约束（不提前写功能，只防返工）

- **无全局可变状态与同进程多实例并发**：`core/agent.py`（`AgentLoop`）与 `providers/`（如 `OpenAIChatProvider`）不得依赖模块级全局可变状态（如全局会话历史、全局活跃取消标记或共享单例请求状态），确保同进程可同时创建并运行多个独立 `AgentLoop` / `Provider` 实例，为 [Stage 4](stage4-implementation-spec.md) 的 `/btw` 只读并发追问铺路。
- **加回 CLI 入口声明**：落地 `src/lingagent/cli/main.py` 时，同步在 `pyproject.toml` 加回 `[project.scripts]`（`lingagent = "lingagent.cli.main:main"`）。

---

## 2. 工具输出截断预算最小值约束（已实施 — Step 0）

> **状态：已在 `feat/s2-contracts`（Step 0）实施**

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

---

## 3. Step 0 冻结契约与 `BashTool` 超时上限配置化（已实施 — Step 0）

- **`core/types.py`**：
  - 新增 `RunStatus`、`CompactionResult`、`AgentRunResult`；
  - `Profile` 新增正交字段 `bash_max_timeout_s: int | None = 600`（`None` 表示不设硬上限），并在 `__post_init__` 对 `tool_output_max_chars`、`max_turns`、`max_cost_usd`、`bash_max_timeout_s` 做构造期 Fail Fast 校验（同时拒收 `bool`）。
- **`core/protocols.py`**：一次性冻结 `Provider`、`TraceSink`、`TranscriptStore`、`ContextStrategy` 4 个 `@runtime_checkable` Protocol（不提前创建 `context/`、`trace/` 实现目录）。
- **`tools/bash.py`**：`BashTool.__init__(backend, *, default_timeout_s=120, max_timeout_s=600)` 校验参数合法性并将 `self.parameters` 改为实例级字典，避免同进程多 Profile 实例相互污染；`execute()` 始终拦截 `timeout_s < 1`，仅当 `max_timeout_s is not None` 时拦截超上限。

---

## 4. Stage 2 核心模块待实施细则（并行线 A / 并行线 B / 收口线 C）

### 4.1 `providers/openai_chat.py`（并行线 A — 已实施）

- **`_vendor` 标签隔离**：构造参数 `vendor: str | None = None`（默认回退 `self.name`）；出站调用 `msg.to_dict(vendor=self._vendor)`；入站非标准字段打上 `"_vendor": self._vendor` 存入 `Message.raw_extra`。
- **5 种异常归一化**：`401/403 -> AuthError`、`429 -> RateLimitError(retry_after)`、`413` 或超限报错 `-> ContextOverflowError`、消息结构/配对报错 `-> InvalidTranscriptError`、`408/409/5xx` 及 `httpx.TimeoutException`/`NetworkError`/`RemoteProtocolError -> ProviderRequestError(retryable=True)`，其余 `4xx -> ProviderRequestError(retryable=False)`。
- **缓存 token 与计费**：兼容 `usage.prompt_tokens_details.cached_tokens`（OpenAI）与 `usage.prompt_cache_hit_tokens`（DeepSeek）写入 `Usage.cached_tokens`；优先读响应 `usage.cost`，否则按可选本地定价表估算，未配置时 `cost_usd = None`。
- **`ProviderRegistry`**：按名称注册工厂/预设，无全局可变会话状态，支持同进程多实例。
- **实现说明（2026-12-14）**：
  - **400/422 分流用关键词表**：超限类命中 `context_length_exceeded` / "maximum context" / "too many tokens" 等归 `ContextOverflowError`；结构类命中 `tool_call_id` / "must be followed by" / "invalid message" 等归 `InvalidTranscriptError`；**未识别的 400/422 落 `ProviderRequestError(retryable=False)`**——宁可让主循环当普通错误处理，也不误触发压缩或回滚。关键词表集中在模块级两个正则，便于按厂商报错扩充。
  - **Retry-After 解析**：支持 delta-seconds 与 HTTP-date 两种格式；非法、负值或过去时间返回 `None`，封顶由 AgentLoop 负责。
  - **wire 回调保护在 provider 侧**：`on_wire_request(body, "messages")` 在请求体拼好、发送之前调用；回调抛异常被吞掉（trace 故障不应打断真实请求）。
  - **定价形态**：极简 frozen dataclass `Pricing(input_per_mtok, output_per_mtok, cached_input_per_mtok=None)`，构造期校验有限非负（拒 bool）；响应自带 `usage.cost` 优先；cached token 按 cached 单价估算（未设则回退 input 单价）；未配定价保持 `cost_usd=None`。
  - **测试缝与追踪**：构造器留 `transport: httpx.BaseTransport | None` 注入口供 `httpx.MockTransport` 全离线测试；`LLMResponse.raw_response` 填完整响应 JSON 供 Stage 3 追踪；`close()` 释放连接池。
  - **诚实取消边界**：cancel 仅在入口检查（置位则不发请求直接抛 `CancelledError`），在途同步 post 不打断，与契约 §2.2 一致。
  - **坏响应防御**：响应非 JSON、缺 choices、message 角色非法等一律 `ProviderRequestError(retryable=False)`；模型回传的坏 JSON 工具参数由 `ToolCall.from_dict()` 记 `parse_error`，不抛异常。
  - **Registry 无模块级单例**：`default_provider_registry()` 每次返回新实例，内置 `openai` / `openai-compatible` 两个预设；重复注册与未知名称均 Fail Fast。
- **Review 修复（2026-12-14，第二轮）**：
  - **超限关键词限定状态码**：`ContextOverflowError` 只在 `413` 或 `400/422 且命中超限关键词` 时归类。此前关键词单独成立即归类，网关 `5xx/404` 响应体碰巧含 "token limit" 等词会误触发上下文压缩而非退避重试；现在与 `InvalidTranscriptError` 的状态码门槛对称。
  - **异常边界按 httpx 基类封底**：可重试组扩入 `httpx.ProxyError`（生产代理失败属瞬时故障），并新增 `except httpx.HTTPError` 兜底转 `ProviderRequestError(retryable=False)`——`DecodingError`/`TooManyRedirects`/`LocalProtocolError` 等未枚举子类不再可能击穿 AgentLoop 的 `except ProviderError` 边界。
  - **usage 数值防御分两档**：token 字段走宽松 safe-parse（非数值/NaN/负值置 0）——usage 是记账旁路，一个坏字段不应废掉整条正常回复；`usage.cost` 走严格校验（有限且非负才采纳，否则回退定价估算或 `None`）——NaN 进累计账本后比较恒 False，会让 `max_cost_usd` 预算熔断静默失效。另兼容省略 `total_tokens` 的端点（回退 prompt+completion），`cached_tokens` 裁剪到 `prompt_tokens` 上限。
  - **Retry-After 无时区日期按 UTC**：`parsedate_to_datetime` 对 asctime 等旧格式返回 naive datetime，按 HTTP 规范视为 GMT，避免按本地时区计算偏差。
  - **预设工厂允许覆盖 name**：`openai-compatible` 预设改为字典合并（`Cls(**{"name": ..., **kwargs})`），`ProviderRegistry.create` 的注册名参数改为 positional-only，调用方可传 `name=` 覆盖预设显示名而不触发关键字冲突。
  - **构造期校验与资源管理**：`base_url` 必须以 `http://`/`https://` 开头；补充 `__enter__`/`__exit__` 供接入层 `with` 释放连接池。
  - **A/B 联动冒烟测试**：真实 `AgentLoop` + `OpenAIChatProvider(MockTransport)` 跑通单轮完整路径，提前验证两条独立交付线的拼装无摩擦。

### 4.2 `core/agent.py`（并行线 B — 已实施）

- **调用形态**：同一 `AgentLoop` 实例支持多次顺序调用 `agent.run(user_input) -> AgentRunResult`，并暴露 `agent.compact(focus: str | None = None)`；Stage 2 内置 `InMemoryTranscriptStore` 作为默认 `store`（不提前建 `context/`，且不进入顶层 `lingagent.__all__`），同进程多实例完全独立并发安全。
- **`status_line` 注入位置**：仅在当轮发给 Provider 的请求视图末条 `user` / `tool` 克隆消息末尾临时附加，**绝不拼到 `system` prompt**，也不回写持久化历史，以保护 Prefix Cache。
- **`ToolCall.parse_error` 短路自愈**：循环头部先检查取消状态；若未取消且 `parse_error is not None`，跳过 `tools.dispatch()`，直接生成带 `tool_call_id` 的 `role="tool"` 错误消息并配对发射 `tool_start`/`tool_end`。
- **`commit_good()` 与热编辑同步落点**：纯文本回复在 `append([assistant])` 之后 `commit_good()`；含 `tool_calls` 轮次**仅在 `append([assistant])` 之前 `commit_good()`**（紧接检查 `max_cost_usd` 熔断，零孤儿退出），工具执行完后**先 `sync_external_edits()` 再 `append(tool_msgs)`**，且绝不在工具执行后提前 `commit_good()`。
- **`tool_ctx.cancel` 同步与清理**：`run(..., cancel=...)` 临时把有效 `cancel` 同步进 `tool_ctx.cancel` 并在 `finally` 还原；入口在 `append(user_msg)` 前先调 `repair_orphans()` 并记录 `trace.on_edit`；工具循环中途取消先 `sync_external_edits()` 再为当前及剩余未执行 `tool_call` 补齐占位消息后 `append`，绝不留孤儿。
- **重试、回滚与异常收口**：指数退避重试（默认 `max_retries=3`、`base_delay=1.0s`，尊重有限非负且封顶的 `RateLimitError.retry_after`），退避期间走 `cancel.wait(delay)`；`ContextOverflowError` 在存在 `strategy` 时单轮最多强制压缩 1 次并重试（并发热编辑优先让步）；`Message.from_dict()` 的 `ValueError` 统一转为 `InvalidTranscriptError`，在 `store.rollback_to_last_good()` 返回 `True` 时记 `trace.on_edit("rollback", ...)` 并回注反馈（`turn == 1` 同时保留 `user_input`）重试 1 次（从未 `commit_good()` 时返回 `False` 零重试终止）；`run()` 顶层捕获压缩/请求阶段的所有 `ProviderError` 发射 `error` + `run_end` 返回 `status="error"`，而外部直接调用 `agent.compact()` 遇 `ProviderError` 直接上抛。
- **预算与计费口径**：`max_turns` 按单次 `run()` 计数，`max_cost_usd` 按整会话累计 `total_cost_usd` 判定（在带 `tool_calls` 响应后触发熔断且不 append 孤儿；最终纯文本答复已付费则仍返回 `completed`）；`Usage.cost_usd` 与 `AgentRunResult.cost_usd` / `total_cost_usd` 始终保持一致（全 `None` 维持 `None`，有任意数值则累加 `float`）。
- **`AgentEvent.type` 约定**：`run_start`、`turn_start`、`retry`、`llm_response`、`tool_start`、`tool_end`、`context_compacted`、`error`、`run_end`。

### 4.3 `prompts/assisted.md` 与 `cli/main.py`（收口线 C）

- **`prompts/assisted.md`**：新增 `src/lingagent/prompts/__init__.py` 与 `assisted.md`，通过 `importlib.resources.files("lingagent.prompts")` 加载；以简洁英文说明工具使用纪律（优先 `read_file`/`edit_file`、`write_file` 仅用于新建/整文件重写、改前先读、遵循自愈报错）。
- **配置优先级**：基于标准库 `tomllib` 支持用户级（`~/.lingagent/config.toml` / `~/.lingagent/lingagent.toml`）与项目级（`<workdir>/lingagent.toml`）配置，优先级：`CLI 参数 > 环境变量 > 项目级 toml > 用户级 toml > 默认值`。
- **交互形态与目录**：支持 `-p` 单次非交互与 REPL（`/compact [focus]`、`/status`、`/help`、`/exit`）；默认 `session_dir = ~/.lingagent/sessions/<session_id>`、`output_dir = session_dir / "log" / "outputs"`（遵守物理分离不变量）。
- **工具装配约定**：组装 `BashTool` 时若 `profile.bash_max_timeout_s is not None`，自动传入 `default_timeout_s=min(120, profile.bash_max_timeout_s)` 与 `max_timeout_s=profile.bash_max_timeout_s`，防止配置 `bash_max_timeout_s < 120` 时因默认 `default_timeout_s=120` 触发 `ValueError`。
- **防误触退出语义**：运行中按 1 次 `Ctrl+C` 触发 `cancel.set()` 中断当前任务；**空闲态按 1 次 `Ctrl+C` 仅提示再次按下退出（如 2s 内连续两次才退出），避免复制文本误触；`Ctrl+D` 一次直接退出**。
