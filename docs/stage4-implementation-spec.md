# Stage 4 实现细则与双人协作契约

> **文档定位**：[../ARCHITECTURE.md](../ARCHITECTURE.md) 是项目的**唯一架构契约**；本文档锁定 Stage 4（流式底座、薄组装工厂、`ContextStrategyRegistry`、`providers/` 扩展、Wave 2 工具与接入层规划）的波次分工、模块边界、核心不变量与验收口径，确保在不破坏 `core/` 的前提下稳步扩展。

---

## 1. Wave 1 并行分工与推进顺序

Wave 1 聚焦“薄组装工厂 + 流式输出与毫秒级取消 + `ContextStrategyRegistry` + `AnthropicProvider`”，按 **Step 0 前置冻结 -> 三条并行线（A / B1 / B2）-> 轻量收口** 推进；Wave 2（`/rewind`、`grep`、`tui/`、`web/`、`/btw`、Gemini / 多模态等）待 Wave 1 收口后再按需开启。

| 阶段 / 线 | 分支名建议 | 负责文件 | 核心交付物 | 依赖 |
|---|---|---|---|---|
| **Step 0**（已在本 PR 实施） | `feat/s4-wave1-step0` | `core/types.py`、`core/protocols.py`、`core/__init__.py`、`__init__.py`、`providers/openai_chat.py`（仅补形参）、5 处测试签名与 `StreamDelta` 单测、`docs/stage4-implementation-spec.md`、`ARCHITECTURE.md` | 冻结 `StreamDelta` / `StreamDeltaKind` 与 `Provider.chat(..., on_delta=...)` 契约及 Wave 1 全量协作 Spec | 无 |
| **并行线 A**（开发者 1） | `feat/s4-streaming-runtime` | `src/lingagent/core/agent.py`、`src/lingagent/providers/openai_chat.py`、`src/lingagent/runtime.py`（新增）、`src/lingagent/cli/main.py`、`tests/test_architecture_boundaries.py`、`tests/test_agent.py`、`tests/test_openai_chat.py`、`tests/test_cli.py`、`tests/test_runtime.py` | `AgentLoop` 流式闸门与 `llm_delta` 转发、`OpenAIChatProvider` SSE 流式与取消、零 I/O 薄组装工厂 `runtime.py`、CLI 按 Turn 去重打字机输出与流式开关 | Step 0 |
| **并行线 B1**（开发者 2） | `feat/s4-context-registry` | `src/lingagent/context/__init__.py`、`tests/test_context_registry.py`（新增） | 实例级 `ContextStrategyRegistry` 与 `default_context_strategy_registry()` | Step 0 |
| **并行线 B2**（开发者 2） | `feat/s4-anthropic-provider` | `src/lingagent/providers/anthropic.py`（新增）、`src/lingagent/providers/__init__.py`、`tests/test_anthropic.py`（新增） | `AnthropicProvider`（Messages API 同步 + SSE 流式、`_vendor="anthropic"`、`thinking_blocks` 隔离、5 异常归一化）及注册 `"anthropic"` 预设 | Step 0 |
| **轻量收口** | `feat/s4-wave1-integration` | `src/lingagent/__init__.py`、`src/lingagent/runtime.py`、`tests/test_runtime.py`、`tests/test_cli.py` | 统一导出新公开符号、`runtime.py` 接入 `ContextStrategyRegistry` 与 `anthropic` 默认 `ANTHROPIC_API_KEY`、补齐两条真组件接缝联动测试 | 线 A + 线 B1 + 线 B2 |

**跨包红线提醒**：`runtime.py` 属于顶层共享组装模块（与 `cli/main.py` 协同服务接入层），`core/` 与四大扩展包（`tools/`、`providers/`、`context/`、`trace/`）**严禁反向导入 `lingagent.runtime`**；扩展包之间继续保持零互引。

---

## 2. Step 0 已冻结的流式公共契约

1. **`StreamDeltaKind` 与 `StreamDelta`（`src/lingagent/core/types.py`）**：
   - `StreamDeltaKind = Literal["text", "thinking", "tool_call_start", "tool_call_args"]`
   - `@dataclass(frozen=True) class StreamDelta`：字段 `kind: StreamDeltaKind`、`text: str = ""`、`tool_call_id: str | None = None`、`tool_name: str | None = None`。
   - 提供两个纯辅助方法：
     - `has_payload() -> bool`：仅当 `self.text != ""` 或 `self.kind == "tool_call_start"` 时返回 `True`；空增量 chunk（如仅含 `role` 或 `content=""` 的首包）返回 `False`。
     - `to_dict() -> dict[str, Any]`：序列化为精确 4 键纯 JSON 字典 `{"kind", "text", "tool_call_id", "tool_name"}`，供 `AgentEvent.data` 直接使用（绝不往 `AgentEvent.data` 塞入未序列化的 `StreamDelta` 实例，以兼容未来 SSE / 桌面端消费）。
2. **`Provider.chat()` 向后兼容扩展（`src/lingagent/core/protocols.py`）**：
   - 签名末尾新增可选关键字参数 `on_delta: Callable[[StreamDelta], None] | None = None`。
   - **仓外旧 `Provider` 实例兼容**：`AgentLoop.__init__` 通过 `inspect.signature(provider.chat)` 探测是否支持 `on_delta`（或 `**kwargs`），遇到不支持签名反射的特殊可调用对象时捕获 `(ValueError, TypeError)` 优雅降级为 `False`，保证不传 `on_delta` 时旧实现仍正常运行；通过 `ProviderRegistry` 注册的工厂约定均接受 `stream: bool = False`（或 `**kwargs`）。

---

## 3. 并行线 A 细则（流式核心 + OpenAI 流式 + 薄组装工厂 + CLI）

### 3.1 `core/agent.py`：`acceptingUpdates` 闸门、Trace 隔离与半截禁重试

1. **`acceptingUpdates` 局部闸门**：
   - 每次调用 `provider.chat()` 前建立局部闸门状态 `accepting = True`，在 `try ... finally` 中退出后必置 `accepting = False`，防止取消、异常或调用返回后残留异步回调乱序吐出 `llm_delta`。
2. **仅有效增量触发发射与重试锁定**：
   - 当且仅当 `accepting` 为 `True` 且 `delta.has_payload()` 为 `True` 时：
     - 标记 `emitted_delta = True`；
     - 调用私有 `_emit_stream_delta(delta, turn=turn)` 发射 `AgentEvent(type="llm_delta", data=delta.to_dict(), turn=turn)`。
   - **已出字不静默重试**：若在 `emitted_delta == False` 时遇到可重试的 `RateLimitError` / `ProviderRequestError` / 超时，正常按指数退避重试；一旦 `emitted_delta == True` 后发生断流或错误，**立即停止重试并上抛异常**，避免在下游界面拼出两段半截回复。
3. **`llm_delta` 绝不进入 `TraceSink`**：
   - `_emit_stream_delta()` **只转发给 `self._on_event`**，严禁调用 `self._trace.on_event()`，防止高频增量 chunk 撑爆 `events.jsonl`（完整交互仍由 `on_wire_request`、`on_response` 与 `llm_response` 事件无损记录）。

### 3.2 `providers/openai_chat.py`：SSE 流式与毫秒级取消

1. **显式开关向后兼容**：
   - `OpenAIChatProvider.__init__` 新增 `stream: bool = False`（默认 `False`，零破坏现有离线测试与非流式兼容代理）。
   - `stream=False` 保持同步 `post()` 行为（接收但忽略 `on_delta`）。
   - 当 `stream=True` 且调用方传 `on_delta=None` 时（例如 `compaction.py` 内部摘要或静默调用），**仍须走 `stream()` 分支以保留 `cancel` 毫秒级中断能力**，不可因 `on_delta is None` 退化或报错。
2. **`httpx.Client.stream("POST", ...)` 与非 200 先读盘不变量**：
   - 请求体在 `stream=True` 时携带 `"stream": True` 与 `"stream_options": {"include_usage": True}`；在发包前仍照常调用 `on_wire_request(body, "messages")`。
   - **兼容备注**：若用户接入不支持 `stream_options` 返回 400 的老旧代理，可通过配置 `stream = false` 或 CLI `--no-stream` 回退；若流式末尾未返回 `usage` chunk，返回全 0 `Usage()` 不报错。
   - **非 200 先 `response.read()`**：在 `with self._client.stream(...) as response:` 中，若 `response.status_code != 200`，**必须先执行 `response.read()` 再调用 `_translate_error(response)`**，防止抛出 `httpx.ResponseNotRead`。
3. **逐行中断边界与完整拼装**：
   - 每读取 SSE 行/event 检查 `cancel is not None and cancel.is_set()`，命中即关闭流连接并抛出 `CancelledError`；诚实边界：SSE 建连后可毫秒级中断，若首字节（TTFB）前完全无回包挂起仍受 `timeout_s` 约束（不跨线程暴力销毁共享连接池）。
   - 正确累加 `choices[0].delta` 的 `content`、`reasoning_content` / `reasoning`（按 `_vendor` 存入 `raw_extra`）、多路 `tool_calls`（按 `index` 聚合 `id` / `name` / `arguments` 分片，首次出现某个 `tool_call` 时发射 `kind="tool_call_start"`，参数片段发射 `kind="tool_call_args"`，最终复用 `ToolCall.from_dict()` 保留 `raw_arguments` 与 `parse_error` 自愈）。
   - **控制 `raw_response` 体积**：流式模式下 `LLMResponse.raw_response` 不保存全量原始 SSE chunk 列表，仅存精简汇总字典（例如 `{"stream": True, "id": ..., "model": ..., "finish_reason": ..., "usage": ...}`），避免污染 `CallTrace` 磁盘日志。

### 3.3 `src/lingagent/runtime.py`：零 I/O 薄组装工厂

1. **职责与定位**：
   - 从 `cli/main.py` 抽取非终端 I/O 的配置加载与运行态组装逻辑至 `src/lingagent/runtime.py`，供 `cli/main.py` 与未来 `tui/`、`web/`（含本地 SSE / Tauri 桌面端）共享。
   - 对外导出：`ConfigError`（从 `cli/main.py` 迁入并由 `cli/main.py` 重导出保持兼容）、`RuntimeConfig`、`AgentRuntime`、`load_toml_config`、`resolve_runtime_config`、`create_runtime`（同步纳入 `src/lingagent/__init__.py` `__all__`）。
2. **核心结构与不变量**：
   - `RuntimeConfig`：纯结构化配置（不含 CLI 专属 `-p/--prompt`），新增 `stream: bool = True`、`context_strategy: str | None = None`。
   - **延迟回填防抢占（遵守 `LESSONS.md`）**：配置合并字典在合并阶段**不预填** `api_key_env` 与 `context_strategy` 默认值；待确定最终 `provider` 与 `profile` 后，再分别回填：
     - `api_key_env`：`provider == "anthropic"` 时默认 `"ANTHROPIC_API_KEY"`，其余默认 `"OPENAI_API_KEY"`；
     - `context_strategy`：未显式指定时回填对应 Profile 预设的 `context_strategy`；
     - `bash_max_timeout_s`：沿用 Stage 3 按 Profile 回填规则。
   - **Provider 装配与校验**：`provider == "openai-compatible"` 仍强制要求 `base_url`；`"anthropic"` 不触发该限制，仅在显式提供 `base_url` 时校验 `http://` / `https://` 前缀；`create_runtime()` 向 `provider_registry.create()` 固定传递 `stream=config.stream`。
   - **预留接入层扩展参数**：`create_runtime()` 接受 `on_event`、`on_trace_warning`、`provider_registry`、`strategy_registry`、`tool_hooks: Sequence[ToolHook] | None = None`、`shell_backend_factory`，并通过 `AgentRuntime`（Context Manager，内置 `ExitStack` 管理 `provider.close()`）统一暴露 `agent`、`session_dir`、`output_dir`、`trace_dir`、`profile`、`policy`。
   - 同步在 `tests/test_architecture_boundaries.py` 增加边界断言，确保 `core/` 与四大扩展包均不导入 `lingagent.runtime`。

### 3.4 `cli/main.py`：流式渲染、按 Turn 去重与新参数

1. **CLI 新增参数（同步开放 TOML 顶层白名单 `stream`、`context_strategy`）**：
   - `--stream` / `--no-stream`（`argparse.BooleanOptionalAction`，默认由合并配置 `True` 驱动）；
   - `--context-strategy <name>`（覆盖 Profile 默认上下文策略）；
   - `--show-thinking`（仅 CLI 渲染控制 flag：开启后将 `thinking` delta 实时输出到 `stderr`；**默认关闭**，改为每个 Turn 首次收到有效 `thinking` delta 时在 `stderr` 轻打一行 `[thinking...]\n` 后静默该 Turn 后续思维链增量，防止刷屏与流穿插）。
2. **多轮正文去重与换行守卫（防吞字、防黏连）**：
   - `_EventRenderer` 维护当前 Turn 的状态标记 `streamed_text_this_turn`、`stdout_needs_newline`、`shown_thinking_notice_this_turn`、`stderr_thinking_needs_newline`，**必须在每个 `run_start` 与 `turn_start` 重置为 `False`**；
   - 收到 `llm_delta(kind="text")` 时先闭合未换行 `thinking` 状态，实时写入 `stdout` 并置 `streamed_text_this_turn = True`；
   - 在 `tool_start`、下一轮 `turn_start` 或 `run_end` 时，若 `stdout`（或 `stderr` 思维链）未以 `\n` 结尾，自动补写 `\n` 防止与 `[tool]`、提示符黏连；
   - `_print_run_result()` **仅在最终返回的那一轮 `not renderer.streamed_text_this_turn` 时**才打印 `result.final_text`，避免在 Turn 1 吐过工具前导文本、Turn 2 非流式/异常收尾时误吞最终回答。

---

## 4. 并行线 B1 细则（`ContextStrategyRegistry`）

- 落点：`src/lingagent/context/__init__.py`（不新建冗余文件，或保持与 `providers/__init__.py` 完全一致的组织方式），并在收口时导入导出至 `src/lingagent/__init__.py`。
- **与 `ProviderRegistry` 完全对称的实例级契约**：
  - `register(self, name: str, factory: Callable[..., ContextStrategy]) -> None`：重名立即抛 `ValueError`；
  - `create(self, name: str, /, **kwargs: Any) -> ContextStrategy`：`name` 为 positional-only，未知策略名抛 `ValueError` 并列出可用名称；
  - `names(self) -> list[str]`：返回排序后的注册名称列表；
  - `default_context_strategy_registry() -> ContextStrategyRegistry`：预注册 `"pass_through"`（`PassThroughStrategy`）与 `"batch_threshold"`（`BatchThresholdStrategy`）。
- 保持 `Profile.context_strategy: str` 类型不变；未在 `runtime.py` 中传 `strategy_registry` 时默认创建 `default_context_strategy_registry()`，传入自定义注册表即可零改内核完成新策略 A/B 实验。

---

## 5. 并行线 B2 细则（`providers/anthropic.py`）

1. **构造签名与预设注册**：
   - `AnthropicProvider` 对齐 `OpenAIChatProvider` 参数风格：

     ```python
     class AnthropicProvider:
         def __init__(
             self,
             *,
             api_key: str,
             model: str,
             base_url: str = "https://api.anthropic.com/v1",
             name: str = "anthropic",
             vendor: str | None = None,
             timeout_s: float = 120.0,
             max_tokens: int = 8192,
             stream: bool = False,
             transport: httpx.BaseTransport | None = None,
         ) -> None: ...
     ```

   - 构造期校验与 `OpenAIChatProvider` 一致（`max_tokens` 经 `require_int(max_tokens, "max_tokens", min_value=1)` 校验；Wave 1 `max_tokens` 暂仅作构造参数，不进 TOML/CLI）；实现 `close()` 与上下文管理器协议。

   - 在 `src/lingagent/providers/__init__.py` 的 `default_provider_registry()` 注册 `"anthropic"` 预设（并导出 `AnthropicProvider`）。
2. **必须严格遵守的 5 条 Anthropic Messages API 协议铁律**：
   1. **默认 `base_url` 与路径拼接对齐 OpenAI**：默认 `base_url="https://api.anthropic.com/v1"`，请求发往 `"/messages"`（携带 `x-api-key`、`anthropic-version: 2023-06-01`），防止用户填写中转代理 `https://proxy/v1` 时拼出 `/v1/v1/messages`。
   2. **合并连续 `user` 消息与过滤空文本块**：`compaction.py` 摘要与 `agent.py` 回滚 notice 均会产生 `role="user"` 消息；转换时必须将连续的 `user`（含 `role="tool"` 转成的 `tool_result` `user` 消息）合并为单条 `role="user"` 的 `content` blocks 列表，并过滤/不发射空 `{"type": "text", "text": ""}` block（空文本仅在无任何其他 block 时拒绝发空块或按语义兜底，避免 Anthropic API 400）。`tools` 自动将 OpenAI function schema 转换为 `{"name", "description", "input_schema"}`。若 `messages` 数组中出现 `role="system"`（例如 `freehand` 热编辑误写入），直接抛出 `InvalidTranscriptError` 触发自动回滚，绝不静默并入顶层 `system`（防止污染系统提示词与打穿 Prompt Cache）。
   3. **流式 `input_json_delta` 拼接与 `parse_error` 自愈**：流式聚合工具调用参数分片时，无参工具的空拼串 `""` 解析为 `arguments={}`；若最终拼串为非法 JSON 或非 JSON object（如数组/标量），**必须构造带 `raw_arguments` 与 `parse_error` 的 `ToolCall`**（复用 `ToolCall.from_dict()` 同一自愈语义），绝不直接抛异常崩断本轮。
   4. **`thinking` / `redacted_thinking` `_vendor` 隔离与块序**：响应中的 `thinking`（含 `signature`）与 `redacted_thinking`（含 `data`）完整保留在 `Message.raw_extra = {"_vendor": self._vendor, "thinking_blocks": [...]}` 中；回传 `assistant` 消息给 Anthropic 时从匹配 `_vendor` 的 `raw_extra` 解包并置于 `text` / `tool_use` 块之前；切回 OpenAI / DeepSeek 时自动忽略、磁盘原样保留。
   5. **SSE 两阶段 Usage 合并、缓存口径与流内错误**：
      - `message_start` 携带 `input_tokens` / `cache_read_input_tokens` / `cache_creation_input_tokens`，`message_delta` 携带最终 `output_tokens` 与 `stop_reason`：合并时**仅以非 `None` 字段覆盖**，严禁用 `message_delta` 覆盖清零 `message_start` 的输入与缓存计数；
      - Anthropic 的 `input_tokens` 不含缓存计数，为保证 `AgentLoop._last_prompt_tokens` 与 `BatchThresholdStrategy` 触发水位准确，统一映射为：
        - `prompt_tokens = input_tokens + cache_read_input_tokens + cache_creation_input_tokens`
        - `cached_tokens = cache_read_input_tokens`
        - `completion_tokens = output_tokens`
        - `total_tokens = prompt_tokens + completion_tokens`
      - HTTP 200 SSE 流内遇到 `event: error`（如 `overloaded_error` / `rate_limit_error`）必须走同一套 5 异常翻译；HTTP 529（及流内 `overloaded_error`）归为 `ProviderRequestError(status=529, retryable=True, ...)`。
3. **流式非 200 与 `raw_response` 体积守卫**：与 `OpenAIChatProvider` 一致——`stream()` 状态码非 200 时先 `response.read()` 再翻译异常；流式 `LLMResponse.raw_response` 仅保存精简汇总 dict，不存完整原始 SSE 分片列表。

---

## 6. 轻量收口与 Wave 1 验收测试清单

三条并行线合入后，收口阶段统一补齐：

1. `src/lingagent/__init__.py` 统一导出 `AnthropicProvider`、`ContextStrategyRegistry`、`default_context_strategy_registry` 与 `runtime.py` 公开符号。
2. `runtime.py` 接入 `ContextStrategyRegistry` 与 `"anthropic"` 默认 `ANTHROPIC_API_KEY` 映射。
3. **两条真组件接缝联动测试**（按 `LESSONS.md` 接缝测试准则，使用 `MockTransport` 100% 离线）：
   - `create_runtime` + `OpenAIChatProvider(stream=True, transport=MockTransport)` + `CallTrace` + `_EventRenderer`：验证真实打字机推送、多轮工具调用最终回答不吞字/不重复打印、`events.jsonl` 不含 `llm_delta`、`reconstruct_request()` 字节级无损、流中 `cancel.set()` 立即抛出 `CancelledError`。
   - `create_runtime` + `AnthropicProvider(stream=True, transport=MockTransport)` + `BatchThresholdStrategy`：验证含 `cache_read_input_tokens` + `cache_creation_input_tokens` 的 `prompt_tokens` 正确驱动压缩触发、压缩 `<summary>` 与连续 `user` 消息合并后不触犯 Anthropic 400、两阶段 SSE usage 汇总准确。

### Wave 1 验收测试清单

- [x] `OpenAIChatProvider(stream=True)` 与 `AnthropicProvider(stream=True)` 均能通过 `httpx.MockTransport` 离线测完流式文本/思维链/工具参数增量、流中 `CancelToken` 立即中断、首增量前退避重试 vs 已出字禁重试、`acceptingUpdates` 闸门与非 200 `response.read()` 异常翻译。
- [x] `AnthropicProvider` 完整测通连续 `user`/`tool_result` 合并、空 text block 过滤、`thinking_blocks` `_vendor` 隔离、两阶段 SSE usage 合并（含 cache tokens）、流内 `event: error` 与 529 重试语义、非法流式工具 JSON 的 `parse_error` 自愈。
- [x] `ContextStrategyRegistry` 对称通过重名/未知策略 Fail Fast 与自定义策略接入测试；`runtime.py` 与 `cli/main.py` 完成两条接缝联动测试且无架构越界导入。
- [x] 全量通过 `rumdl check .`、`ruff format --check .`、`ruff check .`、`pyright`、`pytest -v`。

---

## 7. Wave 2 规划备忘与已决策项

### 7.1 核心契约已决策项

- **`Profile.context_strategy`（`core/types.py`）**：已于 Stage 4 Wave 1 拍板**保留 `str` 类型**并配套 `ContextStrategyRegistry`，用于支持 A/B 记忆策略对照与外部自定义策略插拔（不收窄为 `Literal`）。
- **发版节奏**：暂缓发布独立 `v0.3.x` tag，待 Stage 4 推进到位后再统一发版。

### 7.2 纳入 Wave 2 的能力备忘（`/rewind`、`/btw`、多模态与新界面）

- **架构兼容性**：下列能力均完全兼容现有架构，`core/` 无需破坏性改动，全部落在扩展包与接入层（且 Wave 1 已在 `create_runtime()` 预留 `tool_hooks` 与纯 JSON `StreamDelta` 事件，可直接为 `/rewind` 与 `web/` / 桌面端服务）。

| 功能 | 归属模块 | 实现机制 | 关键边界 / 注意事项 |
|---|---|---|---|
| **`/rewind`** | `tools/`（`ToolHook`）+ `context/` | 每轮/写工具前用临时 `GIT_INDEX_FILE` + `git write-tree` + `git commit-tree` 写入私有 ref（如 `refs/lingagent/checkpoints/...`），并绑定该 Turn 对话快照 | 不污染用户 `git status` 与提交历史；跳过 `.gitignore` 产物；非 Git 目录降级为仅回滚对话；支持“仅恢复代码”或“代码 + `TranscriptStore.apply_replacement()` 同步回滚”；检查点索引按 [Stage 3 约束](stage3-implementation-spec.md) 存放在 `session_dir/.state/` |
| **`/btw`** | `tui/` / `web/` + `Profile` + `AgentLoop` 多实例 | 截取主会话上下文快照注入**纯内存 `TranscriptStore`**，用独立 `AgentLoop` 跑多轮只读追问，对主上下文零写入；结论可按需 `append` 晋升回主对话 | 只读双保险：`Profile(enabled_tools=["read_file", ...], expose_transcript_path=False)` + `PathPolicy(allowed_write_roots=())`；**快照截取时若主线程正执行工具，必须回退到上一完整 Turn 边界或修补末尾孤儿 `tool_call`**（复用 [Stage 3](stage3-implementation-spec.md) 纯函数），防 API 400；真正不打断主任务的并行交互由异步/多线程 UI 承接 |
| **`tui/` / `web/`（含桌面 App）** | `tui/`、`web/`（共享 `runtime.py`） | 基于 `runtime.py` 的 `create_runtime()` 共享配置与装配；`web/` 可通过本地 HTTP+SSE 承接事件流与 `ToolHook` 人工审批，天然适配浏览器或 Tauri 桌面壳 | 落地 `tui/`、Vertex 或 LiteLLM 扩展时，按需在 `pyproject.toml` 加回 `[project.optional-dependencies]`（`tui` / `vertex` / `litellm`）；`prompts/assisted.md` 等不绑定界面假定 |
| **多模态 `read_file` 与更多 Provider** | `tools/fs.py`、`providers/gemini.py` 等 | 按需扩展图片缩放/多模态内容块，或新增 `gemini.py` / `vertex.py` / `litellm.py` | 涉及 `Message.content` 多段结构变更时须先评估向后兼容并同步更新 `ARCHITECTURE.md` |

---

## 8. Wave 2 契约：`/btw` 与 `/rewind`

### 8.1 `/btw`：多轮只读旁路会话（PR 1：`feat/s4-btw`）

1. **核心 API 与提示词资产**：
   - `src/lingagent/runtime.py` 新增 `BtwSession`（Context Manager，通过 `src/lingagent/__init__.py` `__all__` 导出）及 `AgentRuntime.open_btw(*, on_event=None, max_turns=6, allow_read_file=True) -> BtwSession`。
   - 新增内置提示词 `src/lingagent/prompts/btw.md`（由 `load_prompt("btw.md")` 加载）。
2. **双保险只读与目录隔离**：
   - `Profile(name="btw", prompt_name="btw.md", enabled_tools=["read_file"] 或 [], context_strategy="pass_through", expose_transcript_path=False, enable_status_line=False, max_turns=max_turns, allow_outside_workdir=False, bash_max_timeout_s=None)`；
   - 独立只读 `PathPolicy(workdir=workdir, allowed_read_roots=(workdir, temp_output_dir, main_output_dir), allowed_write_roots=(), allowed_write_files=frozenset(), allow_outside_workdir=False)`，即使用户主会话启用了 `allow_outside_workdir=True`，旁路也绝不放行写入；同时允许读取主会话及旁路自身的截断输出日志目录。
3. **线程安全快照截取与坏盘拒入**：
   - 调用 `read_transcript_items(session_dir)`（直接原子读盘，**不消费**主 `FileTranscriptStore.sync_external_edits()` 状态）→ `find_safe_turn_boundaries(items)` 截断至 `items[:boundaries[-1]]` → `repair_orphan_tool_calls(...)` 修补历史孤儿。
   - 若磁盘 `transcript.json` 损坏，直接上抛 `InvalidTranscriptError`（CLI 打印 `[btw error]` 并拒绝进入 `btw>`，**绝不静默以空历史启动**）。
   - 使用 `InMemoryTranscriptStore`，复用 `apply_replacement(snapshot)` + `commit_good()` 预灌快照（不改动 `InMemoryTranscriptStore.__init__` 签名）。
4. **生命周期与 `AgentLoop` 隔离**：
   - `BtwSession` 内部创建独立 `AgentLoop(strategy=None, trace=None, ...)` 与独立 `TemporaryDirectory` 作为 `output_dir`，复用线程安全的主 `Provider`。
   - `BtwSession.close()` 仅清理自身 `TemporaryDirectory`，**绝不调用 `provider.close()`**；关闭后再次调用 `ask()` 抛 `RuntimeError`。
5. **CLI 多轮 `btw>` 子 REPL**：
   - `/btw` 进入 `btw>` 提示符；`/btw <question>` 立即回答首问后停留在 `btw>` 支持连续追问（共享旁路内存历史、支持流式输出与运行中 `SIGINT` 中断单轮）。
   - `/back`、`/done`、`/exit`、`/quit` 或 `Ctrl+D`（`EOFError`）仅退出 `btw>` 返回主会话 `lingagent>`；`btw>` 空闲态按 `Ctrl+C`（`KeyboardInterrupt`）输出 `Type /back or press Ctrl+D to return to main session.` 并停留在 `btw>`，**不触发**主 REPL 双 `Ctrl+C` 退出计时器。
   - `btw>` 内置 `/status`（展示旁路轮数、快照长度、旁路累计用量）与 `/help`。主会话 `transcript.json`、`CallTrace`、`run_summary.json`、`total_usage` 全程零写入、零污染。

### 8.2 `/rewind`：工作区 + 对话时间旅行（PR 2：`feat/s4-rewind`）

1. **零互引模块边界（统一单数命名）**：
   - `src/lingagent/tools/checkpoint.py`（`GitShadowStore`）：仅依赖标准库与 `core/`，严禁导入 `context/`；
   - `src/lingagent/context/checkpoint.py`（`CheckpointRecord`、`CheckpointStore`）：仅依赖标准库、`core/` 与 `context/store.py`，严禁导入 `tools/`；
   - `src/lingagent/core/agent.py` 新增极简向后兼容方法 `AgentLoop.replace_history(...)`；
   - `src/lingagent/tools/registry.py` 在具体 `ToolContext` 上新增 `clear_file_states()`；
   - `src/lingagent/runtime.py` 负责统一编排并暴露 `create_checkpoint()`、`list_checkpoints()`、`rewind(..., mode="both"|"chat"|"code")`，`src/lingagent/cli/main.py` 提供 `/rewind` REPL 命令与自动打点。
2. **影子 Git 引擎不变量（P0/P1）**：
   - **Unborn HEAD 兼容**：快照前先执行 `git rev-parse --verify HEAD`，无 HEAD 时跳过 `git read-tree HEAD`，首条 `git commit-tree` 不传 `-p`。
   - **子目录启动隔离**：`git add -A -- <rel_workdir>` 与 `git diff-tree ... -- <rel_workdir>` 必须限定在 `<rel_workdir>` 内，并在恢复路径前二次校验 `is_relative_to(workdir)`，绝不触碰 `workdir` 之外的其他仓内目录。
   - **临时索引不预建空文件**：`GIT_INDEX_FILE` 必须指向 `TemporaryDirectory` 内**尚未存在**的路径，由 Git 自行创建（禁止 `NamedTemporaryFile` 0 字节预建）。
   - **安全检出与 `.gitignore` 保护**：使用 `git diff-tree -r --raw --no-renames -z <cur_tree> <target_tree> -- <rel_workdir>`：先删除目标树不存在（`D`）或类型变更（`T`）的旧路径并清理因此变空的子目录（绝不删 `workdir` 本身，绝不触碰未跟踪的 `.gitignore` 产物）；再用临时索引 `git read-tree <target_tree>` + `git checkout-index -f --stdin -z` 检出 `A`/`M`/`T` 路径（跳过 `160000` gitlink），保留权限位与符号链接，不修改未变文件 `mtime`。
   - **私有 Ref 命名、子进程环境与降级**：ref 固定为 `refs/lingagent/checkpoints/<safe_name>-<hash8>`（`hash8 = sha256(resolved_session_dir)[:8]`，兼容 `--resume` 续链）；固定兜底 `GIT_AUTHOR_*`/`GIT_COMMITTER_*` 环境变量；Git 子进程设置超时（如 30s）；非 Git 目录优雅降级为纯对话检查点，`/rewind <id> --code` 遇无代码快照时给出清晰提示不抛未捕获异常。
3. **回滚一致性与撤销保护**：
   - `mode="both"` 严格**先执行 `git_store.restore()`**，磁盘恢复成功后再执行 `agent.replace_history()` 与 `tool_ctx.clear_file_states()`，防止代码失败而对话已回滚的状态撕裂；
   - `restore()` 产生的 `pre-rewind` 快照连同当前对话一并登记入 `CheckpointStore`（如 `pre-rewind (before cp-XXXX)`），支持一键撤销回滚；
   - `AgentLoop.replace_history(new_items, *, reason="rewind", meta=None)` 先用 `Message.from_dict()` 逐条校验 `new_items` 并经 `_safe_load_for_trace()` 采样 `before`，再顺序执行 `apply_replacement()`、`commit_good()`、重置 `_last_prompt_tokens = 0` 并调用 `trace.on_edit(reason, before, after, meta)`（`RunSummaryCollector` 仅统计 `kind == "external_edit"`，不会污染 `transcript_edits`）；
   - CLI REPL 每轮用户输入前自动经 `read_transcript_items(session_dir)` 打点（不消费 `sync_external_edits()`），若当前磁盘损坏仅写 warning 并跳过自动打点，确保 `agent.run()` 自动回滚自愈链路不受阻。

### Wave 2 验收测试清单

- [x] **PR 1（`/btw`）**：多轮 `BtwSession` 上下文连续、不污染主 `transcript.json` / `CallTrace` / `run_summary.json`、`read_transcript_items` 不消费 `sync_external_edits()`、损坏 `transcript.json` 直接拒入、`PathPolicy` 严格只读且放行 `main_output_dir` 与 `temp_output_dir`、`close()` 不关闭共享 `Provider`、`btw>` 子 REPL 的 `/back` / `Ctrl+D` / 空闲 `Ctrl+C` / 运行中取消及真实 `OpenAIChatProvider(stream=True)` 接缝测试全通过。
- [x] **PR 2（`/rewind`）**：空仓 unborn HEAD、仓内子目录作用域隔离、权限/符号链接/文件目录类型切换还原、`.gitignore` 产物保留、非 Git 目录优雅降级、`mode="both|chat|code"` 顺序原子性与 `pre-rewind` 撤销回滚、坏盘下 `/rewind` 自救与自动打点放行、不污染 `RunSummary.transcript_edits` 等测试全通过。
