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
3. **回滚一致性与一次性语义（issue #55）**：
   - `mode="both"` 严格**先执行 `git_store.restore()`**，磁盘恢复成功后再执行 `agent.replace_history()` 与 `tool_ctx.clear_file_states()`，防止代码失败而对话已回滚的状态撕裂；
   - 回滚为**一次性不可回退**：不再把 `pre-rewind` 快照登记为可寻址检查点；回滚成功后经 `CheckpointStore.truncate_after(target)` 失效目标之后的“未来”记录（保持 `next_seq` 单调、避免 id 复用），防止经回退到后续记录变相撤销回滚。`restore()` 内部仍拍 pre-rewind 影子 Git 快照作私有 ref 安全网，但不入检查点索引；`is_pre_rewind` 字段仅保留以兼容旧盘读取，CLI 无参 `/rewind` 默认回最近一次非 pre-rewind 检查点、`/rewind list` 列出全部（TUI 已对齐：无参默认最近、`/rewind list` 打开选择器，见 §9.5）；`RewindResult.pre_rewind_checkpoint` deprecated 字段已随 TUI 面板 PR 删除（issue #55/#65，公共签名变更经所有者拍板）；
   - `AgentLoop.replace_history(new_items, *, reason="rewind", meta=None)` 先用 `Message.from_dict()` 逐条校验 `new_items` 并经 `_safe_load_for_trace()` 采样 `before`，再顺序执行 `apply_replacement()`、`commit_good()`、重置 `_last_prompt_tokens = 0` 并调用 `trace.on_edit(reason, before, after, meta)`（`RunSummaryCollector` 仅统计 `kind == "external_edit"`，不会污染 `transcript_edits`）；
   - CLI REPL 每轮用户输入前自动经 `read_transcript_items(session_dir)` 打点（不消费 `sync_external_edits()`），若当前磁盘损坏仅写 warning 并跳过自动打点，确保 `agent.run()` 自动回滚自愈链路不受阻。

### Wave 2 验收测试清单

- [x] **PR 1（`/btw`）**：多轮 `BtwSession` 上下文连续、不污染主 `transcript.json` / `CallTrace` / `run_summary.json`、`read_transcript_items` 不消费 `sync_external_edits()`、损坏 `transcript.json` 直接拒入、`PathPolicy` 严格只读且放行 `main_output_dir` 与 `temp_output_dir`、`close()` 不关闭共享 `Provider`、`btw>` 子 REPL 的 `/back` / `Ctrl+D` / 空闲 `Ctrl+C` / 运行中取消及真实 `OpenAIChatProvider(stream=True)` 接缝测试全通过。
- [x] **PR 2（`/rewind`）**：空仓 unborn HEAD、仓内子目录作用域隔离、权限/符号链接/文件目录类型切换还原、`.gitignore` 产物保留、非 Git 目录优雅降级、`mode="both|chat|code"` 顺序原子性与一次性不可回退（目标后记录截断、`next_seq` 单调）、坏盘下 `/rewind` 自救与自动打点放行、不污染 `RunSummary.transcript_edits` 等测试全通过。

---

## 9. Wave 2 契约：Textual TUI 界面（`tui/`）

### 9.1 定位、技术栈与分期交付

- **技术栈**：选用 **Textual（`textual>=8.0,<9.0`）**，归属可选依赖组 `[project.optional-dependencies] tui`，核心运行依赖严格维持仅 `httpx>=0.28`，全仓懒导入。版本区间由初稿的 `>=3.0` 收紧（2026-12-17 拍板）：仓内没有 Textual 历史包袱，直接以 8.x API 为准；上界 `<9.0` 防未来 9.0 破坏性更新，`uv.lock` 锁定当前 8.2.x。
- **产品定位**：面向 SSH / 纯终端的高效开发界面，保持克制精干（聚焦流式对话、上下文水位、并发 `/btw`、交互式 `/rewind` 与 `/fork`，不堆砌复杂设置页）。
- **两期原子 PR 划分**（与 `tools/fs.py`、`tools/shell.py` 零交集）：
  - **PR 1（`feat/s4-tui-core`）**：依赖与 CI 配置、入口路由与守卫、`runtime.py` 辅助下沉、`tui/` 核心对话界面与基础斜杠命令、边界与无头离线测试（`CLIConfig` 透传修复已由 PR #50 先行合入，不在本 PR 重复）。
  - **PR 2（`feat/s4-tui-panels`）**：主任务运行中可并发打开的 `/btw` 抽屉面板、交互式 `/rewind` 与 `/fork` 模态选择器、`/` 命令补全浮层、窄屏与快捷键打磨、文档同步。

### 9.2 目录边界、依赖与 CI 护栏

1. **目录与单向依赖**：

   ```text
   src/lingagent/
   ├── runtime.py                 # 下沉 resolve_session_target() 与 summarize_fork_boundary()
   ├── cli/
   │   └── main.py                # 唯一 CLI 参数解析与入口分发；仅在 TUI 分支懒导入 lingagent.tui
   └── tui/                       # 与 cli/ 平级；严禁反向导入 lingagent.cli
       ├── __init__.py            # 仅暴露懒加载入口 run_tui()，顶层严禁 import textual
       ├── app.py                 # LingAgentTUIApp、_EventBridge、后台工作线程与生命周期清理
       ├── messages.py            # 线程安全 Textual Message 定义
       ├── widgets.py             # HeaderBar / TranscriptView / ThinkingBlock / AssistantMarkdown / ToolCard / FooterStatus / Composer
       ├── panels.py              # [PR 2] BtwDrawer / RewindModal / ForkModal / SlashCompleter
       └── app.tcss               # Textual 样式表（由 hatchling 随包打包）
   ```

2. **`runtime.py` 共享辅助导出边界**：
   - 将 `resolve_session_target()` 与 `summarize_fork_boundary()` 从 `cli/main.py` 下沉至 `src/lingagent/runtime.py`，导出在 `lingagent.runtime.__all__`，**不进入**顶层 `lingagent.__all__`（保持顶层门面仅面向 SDK）。`resolve_session_target()` 依赖时间戳目录名生成逻辑，因此 `_new_session_dir()` 作为私有 helper 一并搬入 `runtime.py`（不进 `__all__`，对外仍只导出前述两个函数）。

3. **依赖与 CI 配置**：
   - `pyproject.toml` 保持 `dependencies = ["httpx>=0.28"]` 不变，新增可选 extra，并让 dev 组经自引用带入（textual 约束单一来源）：

     ```toml
     [project.optional-dependencies]
     tui = ["textual>=8.0,<9.0"]

     [dependency-groups]
     dev = ["pytest>=8.0", "pyright>=1.1", "ruff>=0.8", "rumdl>=0.4", "lingagent[tui]"]
     ```

   - `.github/workflows/ci.yml` 用 `uv sync --frozen --python ${{ matrix.python-version }}`（dev 组经 `lingagent[tui]` 带入 textual，无需 `--extra`），保障 `pyright` 与 `tests/test_tui.py` 在 Windows / Linux CI 全量通过；无头异步测试直接用标准库 `asyncio.run(...)` 驱动 `app.run_test()`，**不新增 `pytest-asyncio` 依赖**。（0.3.0 曾 CLI-only 发布把 textual 仅留 dev 组并 hatch exclude `tui/`；TUI 恢复后 `tui/` 重新入 wheel、textual 移回 `[tui]` extra。）

4. **“零 `textual` 冷启动”双护栏**：
   - `tests/test_architecture_boundaries.py` 新增两项 AST 规则：① 除 `src/lingagent/tui/` 内部实现模块（**明确排除 `src/lingagent/tui/__init__.py` 顶层**）外，全仓禁止出现 `textual` 导入；② `src/lingagent/tui/` 严禁导入 `lingagent.cli`。
   - 新增 1 条干净子进程单测：通过 `subprocess.run([sys.executable, "-c", ...])` 先向 `sys.meta_path` 注入拦截器阻断 `textual` 导入，再执行 `import lingagent` 并验证 `main(["--cli", ...])` 与 `main(["-p", ...])` 正常工作、默认 `main([])` 返回退出码 `2` 且提示安装命令。

### 9.3 启动路由、前置守卫与 `CLIConfig` 修复

1. **启动路由矩阵（`cli/main.py`）**：`CLIConfig` 新增 CLI 专属标志 `cli_mode: bool = False`（对应 `--cli`）与 `tui_mode: bool = False`（对应 `--tui`），均不进 `RuntimeConfig`。
   - `lingagent -p "..."`（无论是否传 `--cli`）：始终走单次纯文本模式。
   - `lingagent --cli [...]`：走纯文本 CLI REPL（`--cli` 保留为兼容旗标，与 `--tui` 互斥）。
   - `lingagent [...]`（无 `-p` 且无 `--cli`/`--tui`）：默认走纯文本 REPL；`lingagent --tui` 显式启动 Textual TUI（自 0.3.0 CLI-only 发布起默认入口由 TUI 改为纯文本 REPL，TUI 转为 `--tui` opt-in）。
2. **守卫必须严格早于 `create_runtime()`**：
   - 进入 TUI 分支后，必须按顺序执行 **① 缺 `textual` 依赖守卫 → ② 非 TTY 守卫**，全部通过后再调用 `run_tui()` 内部的 `create_runtime()`，防止管道/CI 或未安装 `[tui]` 时在 `~/.lingagent/sessions/` 与 `traces/` 下残留空目录和空 `transcript.json`。
   - 缺依赖报错（`stderr` + 退出码 `2`）：`Error: TUI requires optional dependencies. Install with: pip install "lingagent[tui]" (or pass --cli for plain terminal mode).`
   - 非 TTY 报错（`stderr` + 退出码 `2`）：`Error: TUI requires an interactive terminal (TTY). Pass --cli for plain REPL or -p/--prompt for single-shot mode.`
   - `cli/main.py` 的 `main()` 新增可选注入参数 `is_tty: Callable[[], bool] | None = None` 与 `tui_runner: Callable[..., int] | None = None`，离线测试 TTY 与路由守卫时不污染全局 `sys.stdin` / `sys.stdout`。
3. **`redact_env_keys` 透传修复（已由 PR #50 先行合入，PR 1 不重复）**：
   - `cli/main.py` 的 `load_config()` 已改用 `{f.name: getattr(rt_cfg, f.name) for f in dataclasses.fields(RuntimeConfig)}` 透传所有 `RuntimeConfig` 基类字段构造 `CLIConfig`，`tests/test_cli.py` 已含回归断言与全字段结构守卫；PR 1 只需保持这些测试全绿。
4. **`run_tui()` 解耦签名与 `_EventBridge` 延迟绑定**：
   - 为保证 `tui/` 零导入 `cli/`，`run_tui()` 接收 `RuntimeConfig` 及显式标量/注入参数（严禁接收 `CLIConfig`）：

     ```python
     def run_tui(
         config: RuntimeConfig,
         *,
         show_thinking: bool = False,
         env: Mapping[str, str],
         home: Path,
         provider_registry: ProviderRegistry | None = None,
         shell_backend_factory: Callable[[], ShellBackend] | None = None,
     ) -> int: ...
     ```

   - 使用轻量 `_EventBridge` 解耦 `create_runtime()` 与 `App` 构造环依赖：`bridge = _EventBridge()` → 将 `bridge.on_event` 与 `bridge.on_trace_warning` 传给 `create_runtime(...)` → 构造 `app` 后调用 `bridge.attach(app)` → 退出前先触发所有 `cancel.set()` 并等待全部后台 worker 结束 → `bridge.detach()` → 最后退出 `with create_runtime(...)` 释放 `Provider` 连接池。

### 9.4 PR 1 细则：核心界面、事件映射与线程不变量

1. **三区布局与交互**：
   - **HeaderBar**：展示 `profile` · `provider:model` · `workdir`（超长左截断）· 状态徽章（`IDLE` / `THINKING` / `TOOL: <name>` / `COMPACTING` / `CANCELLING`）。
   - **TranscriptView（`VerticalScroll`）**：
     - `--resume` 启动回放：调用 `read_transcript_items(runtime.session_dir)` 只读加载，按 `tool_call_id` 将 `assistant(tool_calls)` 与后续 `role="tool"` 配对渲染为折叠态 `ToolCard`（未配对孤儿标 `interrupted`）；对超长历史设展示上限（如默认仅渲染最近 100 条并在顶部展示省略条数提示），防止大历史启动卡顿；若磁盘损坏则显示醒目 banner 并放行，由首轮 `agent.run()` 自动回滚自愈。
     - 智能自动滚底：仅在用户处于底部附近时随流式输出跟滚；向上翻阅时暂停，回到底部或发送新消息时恢复。
   - **FooterStatus + Composer**：
     - 底部状态条展示 `last_prompt_tokens / context_window (XX%)`（超 75% 高亮警告）、累计 tokens（`in / out / cached`）与快捷键提示；
     - 多行输入框（自定义 `TextArea`）：`Enter` 提交，**`Ctrl+J` 换行是跨平台 100% 可靠的保证**（Footer 快捷键提示优先写 `Ctrl+J`）；`Shift+Enter` 作为终端支持时的 best-effort 增强（2026-12-17 拍板：ConPTY 等传统终端对 Shift+Enter 与 Enter 发送相同回车，协议层面无法区分，因此只做代码绑定 + 无头 pilot 验证，不强求突破终端协议限制）；支持上下键输入历史回溯。
     - **键位防冲突**：主中断键为 `Esc`；`Ctrl+C` 在输入框**存在选中文本时保留复制行为**，无选区时执行运行中取消或空闲态 2 秒内双按退出；`Ctrl+T` 切换 Thinking 块默认展开/收起；`Ctrl+Q` 退出。实现前须核实 Textual 8.x 的 `App` 默认 `ctrl+c` 绑定与 `TextArea` 复制绑定链（尤其无选区时 `TextArea` 是否吞掉事件或复制整行），在 `Composer` 与 `App` 中显式接管三态语义并用无头测试锁死。
2. **完整事件契约映射（不改 `core/agent.py`）**：
   - 消费全部 11 类事件：`run_start`、`turn_start`、`llm_delta`、`llm_response`、`tool_start`、`tool_end`、`retry`、`context_compacted`、`compaction_superseded`、`error`、`run_end`。
   - **状态条快照刷新**：在 `llm_response`、`context_compacted`、`compaction_superseded`、`run_end` 及 `/rewind` 完成后，直接读取 `runtime.agent.last_prompt_tokens` 与 `runtime.agent.total_usage` 快照刷新 UI，严禁在 UI 侧手工累加。
   - **按 Turn 隔离正文与 ToolCard 索引**：每个 `turn_start` 重置当前 Turn 的 `AssistantMarkdown` 引用与 `ToolCard` 映射表（或按 `(turn, tool_call_id)` 索引，防止兼容模型跨轮复用 `"call_1"` 覆写历史卡片）；若某 Turn 未流式输出正文但 `llm_response.data["content"]` / `result.final_text` 非空，补挂对应 `AssistantMarkdown`，杜绝吞字或重复渲染。
   - `ToolCard` 仅展示 `tool_start` 的 `name` / 关键 `args` 摘要与 `tool_end` 的状态（`ok` / `error` / `cancelled`）、耗时、`content_len`、`output_file`（如有），展开查看格式化参数 JSON 与落盘路径。
3. **主会话互斥与流式节流不变量**：
   - **禁用 `exclusive=True` 抢占主会话**：Textual 的 `exclusive=True` 无法自动触发阻塞线程的 `threading.Event`，强行启动新 worker 会导致双线程并发破坏 `FileTranscriptStore`。必须使用显式状态锁位 `self._main_busy: bool`：主会话运行中拒绝新消息、`/compact`、`/rewind` 等写会话操作并弹出轻量提示，仅放行只读命令（`/status`、`/help`）及 PR 2 的并发 `/btw`。
   - **跨线程零直接操作 DOM**：工作线程内 `on_event` / `on_trace_warning` 仅通过 `_EventBridge` 调用 `app.post_message(...)`。
   - **高频 `llm_delta` 节流与异步防重入**：缓冲 `text` / `thinking` 增量，按 ~40ms 定时批量调用 `Markdown.update()`，并对异步 `update()` 加防重入标记（上一帧未完成时合并到下一 tick）；在 `turn_start` / `tool_start` / `run_end` 时立即强制 flush。
   - **自动检查点**：每轮提交给 `agent.run()` 前照旧调用 `runtime.create_checkpoint(label=line)`，异常转非阻塞 warning 放行坏盘自愈。
4. **PR 1 斜杠命令集合**：
   - 支持 `/status`、`/compact [focus]`、`/clone [target_dir]`、`/fork [idx] [target_dir]`、`/rewind [id] [--chat|--code]`、`/help`、`/exit` / `/quit`。
   - **PR 1 不注册 `/btw`**（留待 PR 2 完整接入，不留临时占位分支）。

### 9.5 PR 2 细则：并发 `/btw` 抽屉、交互面板与补全

1. **并发 `/btw` 侧边抽屉（`BtwDrawer`，快捷键 `Ctrl+B` 或 `/btw [question]`）**：
   - 独立后台线程组（不与主会话 `_main_busy` 互斥），**允许在主任务运行期间并发打开与多轮只读问答**；
   - 打开时在后台线程调用 `runtime.open_btw(on_event=...)`，坏盘直接报错并关闭抽屉；
   - 抽屉内独立流式渲染、独立 `Esc` 仅取消当前旁路回答（不触发主任务取消）、展示 `questions` / `snapshot_length` / `usage`；
   - 关闭抽屉（`/back`、空闲态 `Esc` 或关闭按钮）或退出主 TUI 时，均先取消并等待旁路 worker 结束再调用 `btw.close()`，绝不关闭共享 `Provider`，主会话零污染。
2. **交互式 `/rewind` 模态框（`RewindModal`，快捷键 `Ctrl+R` 或 `/rewind list`）**：与 CLI 的一次性语义对齐（issue #55、#65）——无参 `/rewind` 直接回滚到最近一次非 `pre-rewind` 检查点（无检查点时提示 `No checkpoints recorded yet.`），`/rewind list` 打开选择器（即旧「无参 = 列表」行为，不接受 `--chat/--code`），`/rewind <id> [--chat|--code]` 严格解析后回滚指定检查点。
   - 展示检查点列表（ID、时间、`code+chat` / `chat-only`、消息数、label）及 `Both` / `Chat only` / `Code only` 单选（无代码快照时禁用 `Code only`）；`is_pre_rewind` 仅作旧盘只读兼容，不在列表中标记。
   - 主会话运行中禁止回滚并提示；回滚为一次性不可回退（issue #55），成功后刷新对话流与状态条，不展示撤销 ID。
3. **交互式 `/fork` 模态框（`ForkModal`，无参 `/fork`）**：
   - 复用 `find_safe_turn_boundaries()` 与 `summarize_fork_boundary()` 展示安全切点列表 + 可选目标目录输入，确认后调用 `fork_session()` 并输出 `--resume` 命令。
4. **`/` 命令补全与收尾**：
   - 输入框首字符输入 `/` 弹出轻量补全列表（支持上下键 + `Tab` / `Enter`）；
   - `80x24` 窄终端下状态栏不折行错位；同步更新 `ARCHITECTURE.md` 目录树与 `README.md` 安装/启动说明。

### TUI 验收测试清单

- [x] **PR 1 — 依赖、路由与防回归**：`pyproject.toml` 核心依赖仍仅 `httpx>=0.28`；AST 边界覆盖 `tui/` 零导入 `cli/` 与仓内零越界导入 `textual`；干净子进程阻断 `textual` 后 `import lingagent`、`--cli`、`-p` 正常且默认启动返回 `2`；非 TTY 守卫在 `create_runtime()` 之前拦截（零空会话/轨迹目录残留）；`importlib.resources.files("lingagent.tui").joinpath("app.tcss").is_file()` 通过；`CLIConfig` 透传 `redact_env_keys` 回归测试（PR #50 已合入）与全部存量 `tests/test_cli.py`（补 `--cli`）全绿。
- [x] **PR 1 — 无头核心流式与状态机**：`asyncio.run(app.run_test(size=(120, 40)))` + `OpenAIChatProvider(stream=True, transport=MockTransport)` 测通流式 Markdown（含节流防重入）、Thinking 折叠块、`ToolCard`（含跨轮同 `tool_call_id` 不覆写历史卡）、多轮不吞字不重复、`compaction_superseded` 与状态条快照同步、`_main_busy` 互斥拒绝并发提交、`Esc` 中断、`Ctrl+C` 选区复制 vs 无选区中断/双按退出、`--resume` 配对回放与超长裁剪及坏盘放行、基础命令与退出时安全等待 worker 后关闭 `Provider`。
- [x] **PR 2 — 并发 `/btw` 与交互面板**：无头测试测通主任务运行中并发打开 `/btw` 抽屉完成多轮问答、独立 `Esc` 取消不干扰主任务、关闭后主会话零污染与坏盘拒入；交互式 `/rewind`（`both`/`chat`/`code` + 一次性不可回退 + 运行中拦截）与 `/fork` 模态框；`/` 命令补全；`80x24` 窄屏渲染不崩溃；`ARCHITECTURE.md` / `README.md` / `docs/stage4-implementation-spec.md` 同步完成。
- [x] **全量门禁**：`uv run rumdl check .`、`uv run ruff format --check .`、`uv run ruff check .`、`uv run pyright`、`uv run pytest -v`，全部新增/修改文件保持 UTF-8（无 BOM）+ 纯 LF + 末尾换行。

---

## 10. Issue #54 契约：思考强度档位（`thinking_effort`）

> 决策记录（2026-12-18 与用户拍板）：默认 `off`；CLI 交互为「仅查询 + 显式设定」，不做无参循环；本轮 CLI 先行，TUI 显示与 Shift+Tab 切换另立 issue 留给 `feat/s4-tui-panels`。

### 10.1 中立档位与配置链

1. **中立枚举**：`core/types.py` 新增 `ThinkingEffort = Literal["off", "low", "medium", "high"]`（纯类型新增，core 行为零改动）。
2. **默认 off**：不发送任何思考相关参数，现有请求体逐字节不变；用户显式开启才生效，对不支持思考的模型/兼容端点最安全。
3. **配置链**：TOML 白名单 `_ALLOWED_TOP_LEVEL_KEYS` 加 `thinking_effort` 键；环境变量 `LINGAGENT_THINKING_EFFORT`；CLI 参数 `--effort`；优先级遵循现有 resolve 链路（CLI > env > TOML > 默认 off）；非法值在 resolve 阶段抛 `ConfigError`。
4. **`RuntimeConfig`** 新增字段 `thinking_effort: str = "off"`（frozen 语义不变）。

### 10.2 Provider 级状态传递（core/agent.py 与 chat 协议零改动）

1. `OpenAIChatProvider` 与 `AnthropicProvider` 构造参数各加 `thinking_effort: str = "off"`（非法值构造期 `ValueError`），并暴露 `set_thinking_effort(effort: str) -> None` setter（同样校验）；`Provider.chat` 协议与 `core/agent.py` **零改动**。
2. setter 下一次请求生效；简单属性赋值在 GIL 下原子，UI 线程写 / worker 线程读，无需加锁，docstring 注明该线程契约。
3. runtime 装配经 `provider_kwargs` 透传 `thinking_effort=config.thinking_effort`。
4. `AgentRuntime` 新增委托方法 `set_thinking_effort(effort)`：内部访问 `_provider`，为 `None` 时抛 `RuntimeError`（同 `/btw` 模式）；经 `getattr` 校验 provider 实现该 setter，第三方注册 provider 未实现时给出明确错误而非 `AttributeError`。`/btw` 共享同一 provider 实例，切换同步生效。

### 10.3 厂商映射（`_vendor` 隔离铁律，各自 Provider 内部实现）

1. **OpenAI**：off→省略；low/medium/high→`body["reasoning_effort"] = effort`。不支持的模型/兼容端点返回 400 时走现有 `ProviderRequestError` 链路明确报错，不做静默重试、不自动摘参数。
2. **Anthropic**：off→省略 `thinking`；low/medium/high→`body["thinking"] = {"type": "enabled", "budget_tokens": N}`，映射 low=4096、medium=10240、high=24576；provider 内部保证 `max_tokens > budget_tokens`（取 `max(配置值, budget_tokens + 4096)`），抬升逻辑留在 provider 内不外泄。
3. **thinking_blocks 回传已有机制覆盖**：响应侧存 `raw_extra["thinking_blocks"]` 并打 `_vendor` 标记（`providers/anthropic.py`），序列化侧 `Message.to_dict(vendor=...)` 仅解包匹配厂商字段（`core/types.py`），开启 thinking 无需新增回传工作；回归测试须覆盖「thinking + tool_calls 多轮回传」。

### 10.4 CLI 交互（仅查询 + 显式设定）

1. `/effort` 无参：显示当前档位 + 可选值列表；`/effort <off|low|medium|high>`：经 runtime 委托方法显式设定并回显新档位；非法值报错提示且不改变当前状态。
2. 横幅与 `/status` 显示当前档位；`/help` 文本同步。
3. 裸 `input()` REPL 收不到 Shift+Tab（终端行输入不上报该键），按键循环切换仅在 TUI 实现；本 PR 不引入 prompt_toolkit、不改输入层。

### 10.5 范围与协作

1. 本 PR（分支 `feat/issue-54-thinking-effort`）只改 `core/types.py`、`providers/openai_chat.py`、`providers/anthropic.py`、`runtime.py`、`cli/main.py` 与对应测试；`tui/` 零改动。
2. TUI 侧（HeaderBar/FooterStatus 档位显示 + Shift+Tab 循环切换 + Composer 焦点优先级与终端 backtab 上报能力）另立 issue 跟踪，留给 `feat/s4-tui-panels` 对齐（模式同 #65）；本节即该 issue 的行为契约。
3. `ARCHITECTURE.md` 同步：§2.2 补一句 `thinking_effort` 构造参数/setter 契约（注明 chat 协议不变）；其余涉及描述（配置键、CLI 命令列表）一并同步。

### Issue #54 验收测试清单

- [ ] **请求体断言（MockTransport 离线）**：off 时两家厂商均不带任何思考参数；OpenAI 各档位正确映射 `reasoning_effort`；Anthropic 各档位正确映射 `thinking.budget_tokens` 且 `max_tokens > budget_tokens`；`set_thinking_effort` 后下一次请求立即反映新档位。
- [ ] **thinking + tool_calls 多轮回传**：含 thinking_blocks 的 assistant 消息在下一请求按 vendor 匹配原样解包。
- [ ] **配置链**：TOML/env/CLI 优先级、非法值 `ConfigError`、默认 off 时现有请求体不变。
- [ ] **CLI**：`/effort` 查询、显式设定、非法值报错不变更状态、横幅与 `/status` 显示、`/help` 同步。
- [ ] **全量门禁**：pytest 全离线、pyright 零报错、ruff check/format、rumdl 全绿；diff 范围断言 `tui/` 零改动。

## 11. Issue #60 契约：工具权限门禁模式（`permission_mode`）

> 决策记录（2026-12-18 与用户拍板）：三档 `request-review` / `auto` / `turbo`，**默认 auto**；auto 下只读工具放行、**所有写/编辑/shell 一律询问**（不做启发式危险命令清单）；CLI 审批为**单键交互**（Enter 批准、Esc 拒绝、`a` 本会话放行该工具）；headless 遇需审批调用**拒绝并回模型**；本轮 CLI 先行，TUI 审批弹框与线程回传通道另立 issue 留给 `feat/s4-tui-panels`。

### 11.1 中立枚举与配置链

1. **中立枚举**：`core/types.py` 新增 `PermissionMode = Literal["request-review", "auto", "turbo"]`（纯类型新增，core 行为零改动），经 `core/__init__.py` 与 `lingagent/__init__.py` 导出。
2. **配置链**：TOML 白名单加 `permission_mode` 键（字符串键校验同 `thinking_effort` 先例）；环境变量 `LINGAGENT_PERMISSION_MODE`；CLI 参数 `--mode`；优先级 CLI > env > TOML > 默认 auto；非法值 resolve 阶段抛 `ConfigError`。`RuntimeConfig` 新增字段 `permission_mode: str = "auto"`。
3. **runtime 装配零 I/O 不破**：`create_runtime` 不构造审批 Hook（终端交互属接入层）；`tool_hooks` 注入口现成（`runtime.py:872`），CLI 组装根构造 Hook 后传入。未传 hooks 的第三方嵌入方行为不变。

### 11.2 `ApprovalHook`（`tools/approval.py` 新文件，扩展轴）

1. 实现 `ToolHook` 协议；构造参数 `mode: str = "auto"`（非法值 `ValueError`）与 `confirm: ConfirmFn | None = None`；只读 `mode` property + `set_mode()` 先校验后赋值（GIL 原子，线程契约 docstring 同 effort 先例）。
2. **中立回调类型**定义在本模块：`Approval = Literal["approve", "deny", "always"]`，`ConfirmFn = Callable[[str, dict[str, Any]], Approval]`。终端 I/O 不在 Hook 内——CLI/TUI 各自注入 confirm 回调，Hook 可离线单测。
3. **决策矩阵**：turbo→全部 allow；auto→只读名单 `{"read_file"}` allow，其余（含未知工具，fail-safe 视为高危）走 confirm；request-review→全部走 confirm。会话放行集合按工具名记忆（`always` 应答写入），两种询问模式均生效，仅内存态、重启失效。
4. **拒绝与取消**：`deny`→`HookDecision(allow=False, reason=...)`，经 dispatch 现有链路以错误文本回模型（`registry.py:159-167`）；`confirm is None`（headless）→拒绝，reason 注明无交互终端、可用 `--mode turbo`；confirm 回调抛 `CancelledError`（Ctrl+C）→自然向上传播取消整个 run（hooks 在 dispatch 的 try 块之外，无需改 registry）。
5. `after_tool` 空实现；不使用 `modified_args`。静态底线护栏（参数校验、env 剔除、读写白名单、截断）都在 Hook 之外，任何模式不绕过；dispatch 先校验参数后过 Hook，非法参数不会触发询问。`/btw` 只读旁路 registry 维持无 Hook 现状。

### 11.3 CLI 单键审批（`cli/approval.py` 新文件）

1. **按键读取器**：Windows `msvcrt.getwch()`、POSIX `termios` cbreak（均标准库，无新依赖）；Enter（`\r`/`\n`）→approve、Esc（`\x1b`）→deny、`a`/`A`→always、`\x03`→抛 `CancelledError`，其余键忽略继续读。try/finally 恢复终端态。Windows 双字节前缀（`\x00`/`\xe0`）吞掉后续扫描码防误判；POSIX `\x1b` 后用 select 短超时 drain 转义序列余字节，防方向键误判为 Esc。
2. **提示渲染到 stderr**（与流式 stdout 互不污染）：`[approval] <tool>: <摘要> (Enter=approve Esc=deny a=always)`；摘要 bash→命令文本、write/edit→路径，超长截断。
3. **非 TTY 回退**：`is_tty()` 为假（headless `-p`、管道输入）→confirm=None，走 11.2 第 4 条拒绝路径。`main()` 新增可注入 `key_reader` 参数供离线测试（同 `input_fn`/`is_tty` 先例）；测试注入假读取器，**严禁全局伪装 sys.platform**（LESSONS 教训）。
4. CLI 组装根构造 `ApprovalHook(mode=config.permission_mode, confirm=...)` 经 `create_runtime(tool_hooks=[hook])` 注入；CLI 自持 Hook 引用供 `/mode` 切换，`AgentRuntime` 无需新增委托面。

### 11.4 CLI 模式交互（仅查询 + 显式设定）

1. `/mode` 无参：显示当前模式 + 可选值；`/mode <request-review|auto|turbo>`：经 Hook setter 显式设定并回显；非法值报错不变更状态。
2. 横幅与 `/status` 显示 `mode=X`；`/help` 同步。裸 `input()` REPL 不做按键循环切换（同 #54 约束），循环/快捷键仅 TUI。

### 11.5 范围与协作

1. 本 PR（分支 `feat/issue-60-permission-gating`）只改 `core/types.py`（+枚举）、两级 `__init__.py` 导出、`tools/approval.py`（新）、`tools/__init__.py`、`runtime.py`（配置链）、`cli/main.py`、`cli/approval.py`（新）与对应测试；`tui/`、`core/agent.py`、`core/protocols.py`、`tools/registry.py` **零改动**；无新依赖。
2. TUI 侧（审批弹框、worker 线程决策回传通道——现有 `_EventBridge` 单向不够、Enter/Esc/a 键绑定、模式显示与 `/mode` 对齐）另立 issue 留给 `feat/s4-tui-panels`（模式同 #65/#68）；本节即该 issue 的行为契约。
3. `ARCHITECTURE.md` 同步：§2.2 补 `permission_mode` 与 ApprovalHook 契约（注明 core/registry 零改动、静态护栏不绕过）；§2.3 CLI 命令列表补 `/mode`；配置键描述一并同步。

### Issue #60 验收测试清单

- [ ] **决策矩阵（离线，注入假 confirm）**：三模式 × 只读/写/shell/未知工具 × approve/deny/always 全组合；会话放行记忆与重启失效（新实例）；deny 的 reason 经 dispatch 成为回模型错误文本。
- [ ] **headless**：confirm=None 时高危调用拒绝且 reason 提示 `--mode turbo`；只读调用在 auto 下仍放行。
- [ ] **取消**：confirm 抛 `CancelledError` 时 run 以 cancelled 结束（exit 130），不被吞成错误文本。
- [ ] **配置链**：TOML/env/`--mode` 优先级、非法值 `ConfigError`、默认 auto。
- [ ] **CLI**：`/mode` 查询/设定/非法值不变更、横幅与 `/status` 显示、`/help` 同步；注入假 key_reader 的审批全流程（Enter/Esc/a/Ctrl+C）；非 TTY 回退。
- [ ] **全量门禁**：pytest 全离线、pyright 零报错、ruff check/format、rumdl 全绿；diff 范围断言 `tui/`、`core/agent.py`、`core/protocols.py`、`tools/registry.py` 零改动。

---

## 12. 0.3.0 CLI-only 发布打包契约（2026-12-18 与用户拍板）

> 决策记录：发布 0.3.0 到 PyPI，定位为 **CLI-only 正式版**；TUI 源码保留在仓库
> （同事在 `feat/s4-tui-panels` 开发中，#65/#68/#70 未对齐），但不进入发布产物。
> 版本号沿用 0.3.0（从未发布过，PyPI 最新为 0.2.2），README 同步修正阶段标注。
>
> **后续取代注记**：0.3.0 发布完成后，`feat/s4-tui-panels` 已恢复 TUI 分发——
> 本章「删除 `[tui]` extra / wheel exclude `tui/` / 缺依赖提示 CLI-only 文案」均已被
> 取代：`[tui]` extra 恢复（dev 组经 `lingagent[tui]` 自引用）、wheel 重新包含 `tui/`、
> 缺依赖提示对齐 §9.1 契约文案。默认入口仍为纯文本 REPL、`--tui` opt-in 与两道前置守卫
> 保持不变。本章保留作 0.3.0 发布的历史契约记录。

### 12.1 打包与依赖

1. `pyproject.toml`：删除 `[project.optional-dependencies] tui`；`textual>=8.0,<9.0`
   移入 `[dependency-groups] dev`（源码检出与 CI 仍可跑 `tests/test_tui.py`）；
   wheel 经 `[tool.hatch.build.targets.wheel] exclude = ["src/lingagent/tui"]` 剔除 TUI；
   sdist 保留完整源码（含 `tui/`），wheel 从 sdist 构建时 exclude 仍生效。
2. 许可证：新增 `LICENSE`（MIT，Copyright (c) 2026 ypchen）；`license = "MIT"` +
   `license-files = ["LICENSE"]`（PEP 639，build-system 升至 `hatchling>=1.27`）；
   补 classifiers（Development Status :: 4 - Beta 等）与 keywords。
3. CI：`uv sync --frozen --python ...`（去掉 `--extra tui`，dev 组默认安装 textual）；
   `uv.lock` 随 pyproject 重新生成。

### 12.2 入口路由（cli/main.py）

1. 默认入口改为纯文本 REPL：`config.prompt is None and config.tui_mode` 才走 TUI 分支；
   `--cli` 保留为兼容旗标（默认行为的显式写法），与新增 `--tui` 互斥（argparse 组）。
2. `--tui` 仅源码检出可用；两道守卫（textual ImportError / 非 TTY）仍在 `create_runtime`
   之前执行，exit 2 且零 session/trace 残留；ImportError 提示改为
   "TUI is not available in this build (CLI-only release)"（不再引用已删除的 `[tui]` extra）。
3. `CLIConfig` 新增 `tui_mode: bool = False`（CLI-only 字段，不进 `RuntimeConfig`）。

### 12.3 文档与验收

1. `ARCHITECTURE.md` 同步：§1.1 pyproject 契约快照（MIT、dev 组 textual、CLI-only 打包说明）；
   §2.3 `cli/main.py` 路由描述（默认 REPL、`--tui` opt-in、守卫语义不变）。
2. `README.md` 面向发布重写：安装（`uv tool install` 首位，pip/pipx 等价）、快速上手
   （仅 key/REPL/单发三条）、执行档对比（freehand 亮点 + 建议前沿旗舰模型）、
   配置文件全字段表（17 个 TOML 白名单键 + 五层优先级）、功能与键位、TUI 状态说明；
   **重写稿须经用户审查后方可提交**。
3. 验收：全量门禁绿；`uv build` + `twine check` 通过；wheel 清单断言无 `lingagent/tui/`、
   含 `prompts/*.md` 与 `py.typed`；sdist 无 GEMINI.md/.env 泄漏；干净 venv（无 textual）
   实测裸 `lingagent` 进 REPL、`--tui` 干净报错 exit 2、`-p`/`--help` 正常。
