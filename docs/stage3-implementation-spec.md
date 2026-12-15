# Stage 3 实现细则与双人协作契约

> **文档定位**：[../ARCHITECTURE.md](../ARCHITECTURE.md) 是项目的**唯一架构契约**；本文档锁定 Stage 3（`context/`、`trace/`、`prompts/freehand.md`、`cli/main.py`）的并行分工、模块边界、不变量与验收口径，防止双人并行开发偏离约定。

---

## 1. 并行分工与推进顺序

`context/` 与 `trace/` 之间**零相互导入**，按“Step 0 前置冻结 -> 双线并行（A / B）-> 收口集成线 C”推进：

| 阶段 / 线 | 分支名建议 | 负责文件 | 核心交付物 | 依赖 |
|---|---|---|---|---|
| **Step 0**（已在本 PR 实施） | `feat/s3-contracts-step0` | `src/lingagent/core/agent.py`、`tests/test_agent.py`、`docs/stage3-implementation-spec.md` | 统一 5 处热编辑 trace 发射、L575 坏盘安全放行、压缩 usage 元数据与 Spec 冻结 | 无 |
| **并行线 A1**（开发者 1） | `feat/s3-context-store` | `src/lingagent/context/__init__.py`、`src/lingagent/context/store.py`、`tests/test_context_store.py` | 纯函数（安全 Turn 边界 / 孤儿修补）、`FileTranscriptStore`、`clone_session` / `fork_session` | Step 0 |
| **并行线 A2**（开发者 1） | `feat/s3-context-compaction` | `src/lingagent/context/compaction.py`、`tests/test_compaction.py` | `PassThroughStrategy`、`BatchThresholdStrategy`（3 入口 + Step A/B） | 线 A1 |
| **并行线 B**（开发者 2） | `feat/s3-trace` | `src/lingagent/trace/__init__.py`、`src/lingagent/trace/calltrace.py`、`src/lingagent/trace/summary.py`、`tests/test_calltrace.py`、`tests/test_summary.py` | `CompositeTraceSink`、`CallTrace`（blobs + requests + 字节级还原）、`RunSummaryCollector` | Step 0 |
| **收口线 C**（协同收口） | `feat/s3-cli-integration` | `src/lingagent/prompts/freehand.md`、`src/lingagent/cli/main.py`、`src/lingagent/__init__.py`、`tests/test_cli.py`、`ARCHITECTURE.md`、`README.md`、`pyproject.toml` | `freehand` 接线、`/clone` / `/fork`、`--resume` / `--trace-dir`、双模式真机冒烟、Stage 3 勾选与 `v0.3.0` PyPI 门面收口 | 线 A2 + 线 B |

**跨包红线提醒**：`core/agent.py` 内置的 `InMemoryTranscriptStore.repair_orphans()` 必须保持自包含，**绝不允许**为了复用来让 `core/` 反向导入 `context/`。

---

## 2. Step 0 内核加固契约（`core/agent.py`）

1. **统一包装全部 5 处 `sync_external_edits()`**：
   - `AgentLoop._sync_external_edits()` 在 `self._trace is not None` 时先采样 `before = self._safe_load_for_trace()`，再调用 `self._store.sync_external_edits()`；若返回 `True`，发射 `self._trace.on_edit("external_edit", before, self._safe_load_for_trace(), None)`。
   - 覆盖全部 5 处调用点：`run()` 入口 `repair_orphans()` 之前（覆盖 REPL 轮间空闲期外部热编辑与坏盘感知，且 `turn == 1` 若入口已检测到外部编辑则跳过该轮自动压缩以防旧水位覆写用户刚做的编辑）、每轮开始前、工具执行完 `append(tool_msgs)` 前、自动压缩并发让步检查点、手动 `agent.compact()` 入口。
2. **坏盘不绕过自动回滚**：
   - 主循环自动压缩入口捕获 `InvalidTranscriptError` 时直接跳过本次自动压缩，把损坏状态交由紧随其后的请求/回滚循环执行 `rollback_to_last_good()`。
3. **压缩开销追踪零遗漏**：
   - 压缩成功时，在传给 `trace.on_edit("compaction", ...)` 与 `context_compacted` 事件的 `meta` 字典中附带 `"usage": dict | None`（包含 `prompt_tokens`、`completion_tokens`、`total_tokens`、`cached_tokens`、`cost_usd`）。
   - 自动压缩因并发热编辑让步且产生真实 LLM 开销（`result.usage is not None`）时，发射 `compaction_superseded` 事件（`{"kind": result.kind, "usage": usage_meta}`），确保 `RunSummaryCollector` 不漏算、不双计。

---

## 3. 并行线 A1 细则：`context/store.py`

### 3.1 可复用纯函数（三处复用约束）

抽取以下无副作用纯函数，供 `context/compaction.py`、`/fork` 以及 [Stage 4](stage4-implementation-spec.md) 的 `/btw` 快照截取三处直接复用（严禁原地修改入参列表或嵌套 dict）：

1. **`find_safe_turn_boundaries(items: Sequence[dict[str, Any]]) -> list[int]`**：
   - 返回所有安全切分下标（表示 `items[:idx]` 与 `items[idx:]` 均不会拆散 `assistant(tool_calls)` 与其后的连续 `tool(tool_call_id)` 响应段，且满足 OpenAI Chat 轮次边界要求）。
2. **`repair_orphan_tool_calls(items: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]`**：
   - 返回深拷贝修补后的新列表与新增条数；扫描带非空 `tool_calls` 的 `assistant` 消息，对其后连续 `tool` 段中缺失的 `tool_call.id` 补插入 `{"role": "tool", "tool_call_id": tc_id, "content": "[Interrupted before tool finished]"}`。

### 3.2 `FileTranscriptStore` 状态机与延迟抛错契约

1. **权威磁盘格式与路径布局**：
   - 权威文件 `session_dir / "transcript.json"`，结构固定为 `{"items": [...]}`；
   - 回滚快照 `session_dir / ".state" / "transcript.last_good.json"`；
   - 所有内部状态文件统一收敛在 `session_dir/.state/`（由 `PathPolicy` 保证对模型完全不可见）；写盘统一调用 `core/io.py:atomic_write_bytes()`。
2. **`load()` 返回内存已同步副本**：
   - 仅在 `__init__` 与 `sync_external_edits()` 时读盘；`load()` 本身不重复读盘，直接返回内部列表的深拷贝（这样 `AgentLoop._sync_external_edits()` 采样 `before` 时不会提前读到磁盘新内容导致空 Diff）。
   - 仅当 `_disk_corrupt == True` 时，`load()` 抛出 `InvalidTranscriptError`。
3. **`sync_external_edits()` 延迟抛错与 SHA 去重**：
   - 以磁盘原始字节的 SHA256 做变更检测（同一份未改动的坏盘不会重复返回 `True` 刷出多条 `external_edit`）。
   - 当磁盘被外部修改为合法 `{"items": [...]}`（且列表元素均为可反序列化消息 dict）：清 `_disk_corrupt = False`，保留当前内存未落盘尾部 `tail = self._items[self._saved_len:]` 合并追加到磁盘新内容之后，刷新内存基线与 `_saved_len`，置 `_edited_pending = True` 并返回 `True`。
   - 当磁盘被写坏（非法 UTF-8 / 非法 JSON / 缺 `"items"` / 非 `list[dict]` / 任意条目 `Message.from_dict()` 失败）：**绝不在 `sync_external_edits()` 当场抛 `InvalidTranscriptError`**（否则会绕过 `AgentLoop` 回滚循环）；改为记录错误描述、置 `_disk_corrupt = True` 与 `_edited_pending = True`，并返回 `True`。若之后外部手动修复了磁盘文件，`sync_external_edits()` 可清 `_disk_corrupt = False` 恢复正常。
4. **`repair_orphans()`、`append()`、`commit_good()`、`rollback_to_last_good()` 不变量**：
   - `repair_orphans()`：当 `_disk_corrupt == True` 时**必须返回 `0` 且不覆写坏盘**；正常状态下调用 `repair_orphan_tool_calls()`，有修补时原子写回 `transcript.json` 并刷新基线。
   - `append(items)`：当 `_disk_corrupt == True` 时暂不覆写坏盘（只追加内存或在回滚时统一恢复）；正常追加时原子写入 `transcript.json` 并刷新基线，**绝不清除 `_edited_pending`**。
   - `commit_good()`：仅在 API 成功（或无 tool_calls 轮次落盘后）将当前历史原子写入 `.state/transcript.last_good.json`，并清 `_edited_pending = False`、`_disk_corrupt = False`。
   - `rollback_to_last_good()`：仅当 `(_edited_pending or _disk_corrupt)` 为真且 `.state/transcript.last_good.json` 存在时，读回并原子恢复 `transcript.json`，清 `_edited_pending = False`、`_disk_corrupt = False`，返回 `True`；否则返回 `False`。

### 3.3 会话克隆与分叉（`clone_session` / `fork_session`）

1. **`clone_session(source_session_dir, target_session_dir)`**：
   - 校验源 `transcript.json` 结构合法后原样原子拷贝（续跑时由 `AgentLoop.run()` 统一走 `repair_orphans()`），保持 `/clone` 纯快照无副作用语义；目标目录不得已存在 `transcript.json`，且保持 `.state/` 与 `log/outputs/` 独立。
2. **`fork_session(source_session_dir, target_session_dir, *, cut_index: int)`**：
   - 校验 `cut_index` 必须落在 `find_safe_turn_boundaries(items)` 内（严禁在 `assistant(tool_calls)` 与 `tool` 之间截断）；
   - 将 `{"items": items[:cut_index]}` 原子写入目标 `transcript.json`，并将 `{"parent_session_id": source_session_dir.name, "fork_cut_index": cut_index, "created_at": ...}` 写入目标 `session_dir / ".state" / "meta.json"`，保持 `transcript.json` 纯净。

---

## 4. 并行线 A2 细则：`context/compaction.py`

### 4.1 `PassThroughStrategy`

- `name = "pass_through"`。
- 当 `force=False` 时固定返回 `None`（由前沿模型结合 `status_line` 自主热编辑 `transcript.json`）。
- 当 `force=True`（手动 `/compact [focus]` 或 `ContextOverflowError` 兜底）时，复用 Step B 滚动结构化摘要逻辑执行压缩，保留用户与系统的安全兜底权力。

### 4.2 `BatchThresholdStrategy`

1. **构造参数与校验**：
   - 接受注入 `output_dir: Path | None = None`（用于 Step A 未落盘大 tool 输出兜底落盘与 Step B 历史归档）以及可选可调阈值：
     - `trigger_ratio: float = 0.80`（`(0, 1]`）
     - `reserve_tokens: int = 16_000`（`>= 0`）
     - `micro_safe_ratio: float = 0.55`（`(0, trigger_ratio]`）
     - `keep_recent_tokens: int = 20_000`（`>= 1`）
     - `min_tool_chars: int = 2_000`（`>= 1`）
   - 全部数值配置统一复用 `core/types.py` 的 `require_int` / `require_finite_float` 做构造期 Fail Fast 校验。
2. **零外部依赖离线 Token 估算**：
   - 不引入 `tiktoken` 等外部依赖（严守仅 `httpx>=0.28` 红线）；提供纯标准库估算函数，用于：
     - 未传 `context_tokens` 或评估 Step A/B 折叠前后收益时做一致性估算；
     - 划定尾部 `keep_recent_tokens` 保留窗口。
3. **小 `context_window` 退化保护**：
   - 自动触发线：仅当 `context_window > reserve_tokens` 时取 `min(int(context_window * trigger_ratio), context_window - reserve_tokens)`；否则退回 `int(context_window * trigger_ratio)`，避免小窗口下触发线 `<= 0`。
   - 保留窗口保护：当配置 `context_window` 较小时，实际保留预算受上限钳制（如 `effective_keep = min(keep_recent_tokens, max(1, int(context_window * 0.5)))`）；且在 `force=True` 时，若全部历史仍略大于保留线，只要存在至少 2 个安全 Turn 段，至少保留最后 1 个安全 Turn、压缩前面安全前缀。
4. **绝不原地修改输入 `items`**：
   - `maybe_compact()` 全程构造新列表与新 dict，绝不原地修改入参 `items` 或其中消息字典，保护 `AgentLoop` 传给 `trace.on_edit("compaction", before, result.new_items)` 的 `before` 快照不被污染。
5. **Step A（旧工具输出折叠 / Micro-compaction）**：
   - 仅在达到触发线或 `force=True` 时执行，绝不每轮执行；保留尾部 `effective_keep` 对应的安全 Turn 后缀原样不动。
   - 对更早安全前缀中 `role == "tool"` 且 `len(content) >= min_tool_chars`（且尚未折叠）的消息：
     - 若配置了 `output_dir` 且消息尚未携带可追溯落盘路径（如 `ToolRegistry` 仅对 `> 40_000` 落盘，而 `2_000 ~ 40_000` 尚未落盘），先经 `atomic_write_bytes()` 写入 `output_dir / f"tool-spilled-{idx:04d}.txt"`；
     - 原地替换为单行紧凑占位符（附截断长度与真实文件相对/POSIX 路径）。
   - 若仅做 Step A 后估算水位 `<= int(context_window * micro_safe_ratio)` 且 `not force`：直接返回 `CompactionResult(..., kind="micro", usage=None)`，省去一次摘要 LLM 调用。
6. **Step B（保留近期原文 + 滚动 6 段 `<summary>`）**：
   - 将前缀历史（含已有 `<summary>` 与可选 `focus` 指令）交给 `provider.chat(summary_system, summary_messages, tools=[])` 生成或更新固定 6 段模板摘要：`Goal`、`Constraints`、`Progress [Done/In Progress/Blocked]`、`Key Decisions`、`Next Steps`、`Exact Paths & Errors`。
   - 必须固定传 `tools=[]`；若摘要响应文本为空或纯空白，**放弃压缩返回 `None`**，绝不写空历史破坏对话。
   - 归档被摘要替代的旧历史到 `output_dir / f"compaction-{seq:04d}.json"`（若 `output_dir` 非 `None`，走 `atomic_write_bytes`），返回 `CompactionResult(new_items=..., kind="manual" if focus else "summary", before_tokens=..., after_tokens=..., archived_path=..., usage=resp.usage)`。

---

## 5. 并行线 B 细则：`trace/calltrace.py` & `trace/summary.py`

### 5.1 `CompositeTraceSink`

- 实现 `TraceSink` 4 个方法并顺序转发给所有子 `TraceSink`。
- 对单个子 sink 抛出的 `OSError`（例如磁盘只读或写trace 失败）做隔离并输出简要告警（`sys.stderr` 或可注入 warning 回调），**绝不使用宽泛 `except Exception: pass` 掩盖编程错误**。

### 5.2 `CallTrace`（`trace/calltrace.py`）

- **物理隔离存储**：写入独立 `trace_dir`（默认 `~/.lingagent/traces/<session_id>`），不混入 `workdir` 或 `session_dir`。初始化时自动扫描并原子修复崩溃残留的 JSONL 半截末行；同一 `trace_dir` 被显式复用时，`CallTrace` 会在修复坏尾后继续追加记录并延续 `seq` 增量链。
- **内容寻址去重（`blobs.jsonl` + `requests.jsonl`）**：
  - `on_wire_request(body, messages_key)`：
    - 将 `body[messages_key]` 中每条消息 canonical JSON 序列化并按 SHA256 存入 `blobs.jsonl`（内存维护已写 hash 集合去重）；
    - 对 `body` 中**非 `messages_key` 的顶层字段**（至少包含 `tools`、`model`、`system` 等静态或复现字段）同样做内容寻址写入 `blobs.jsonl`，在 `requests.jsonl` 记录有序 `top_fields: list[tuple[str, str]]`（字段名 + blob hash）；
    - 对消息列表使用前缀增量记录（`prev_seq` + `shared_prefix_len` + `appended_hashes`），并在首条或前缀变化时正确退化为全量 hash 序列。
  - 同时落盘 `responses.jsonl`、`edits.jsonl`、`events.jsonl`（安全处理 `Usage`、`AgentEvent`、`Path` 等对象序列化，使用稳定 JSON 转换）。
- **无损还原校验函数**：提供 `reconstruct_request(trace_dir: Path, seq: int) -> dict[str, Any]`，能从 `blobs.jsonl` 与 `requests.jsonl` 100% 字节/JSON 语义无损还原任意序号 `seq` 对应的真实 HTTP 请求体（`reconstructed == original_body`）。

### 5.3 `RunSummaryCollector` / `RunSummary`（`trace/summary.py`）

- 同样实现 `TraceSink`，运行期间累积并在每次 `run_end`（以及手动 `/compact` 发射 `context_compacted`）时原子写入 `trace_dir / "run_summary.json"`（走 `core/io.py:atomic_write_bytes()`）。
- **14 个字段与精确统计口径**：
  - 元数据：`profile`、`provider`、`model`（优先最新 `on_response.model`，兜底配置值）、`os`（`platform.system()`）、`status`（最新 `run_end.data["status"]`）。
  - 会话级累计计数（REPL 多次 `agent.run()` 累计刷新，不覆写清空历史）：
    - `turns`：累计各次 `run_end.data["turns"]`；
    - `tool_calls`：累计 `on_event("tool_start")` 次数；
    - `tool_errors`：累计 `on_event("tool_end")` 中 `data.get("is_error") is True` 次数；
    - `transcript_edits`：**仅统计 `on_edit(kind == "external_edit")` 次数**（不计 `compaction` / `repair_orphans` / `rollback`）；
    - `compactions`：**仅从单一口径 `on_event("context_compacted")` 计数**（不同时从 `on_edit("compaction")` 计数，防止翻倍）。
  - Token 与费用汇总（避免漏算或双计）：
    - 聚合来源 = `on_response(resp)` 的 `resp.usage` + `on_event("context_compacted")` 的 `data.get("usage")` + `on_event("compaction_superseded")` 的 `data.get("usage")`；
    - `tokens`：`{"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ..., "cached_tokens": ...}`；
    - `cache_hit_ratio`：`cached_tokens / prompt_tokens`（当 `prompt_tokens == 0` 时固定为 `0.0`）；
    - `cost_usd`：若所有已统计 usage 的 `cost_usd` 均为 `None` 则为 `None`，否则累加 `float`；
    - `elapsed_s`：使用 `time.monotonic()` 统计各次 `run_start` 至 `run_end` 的累计秒数（四舍五入或保留浮点精度）。

---

## 6. 收口线 C 细则：`prompts/freehand.md`、`cli/main.py` 与双模式验收

1. **`prompts/freehand.md`**：
   - ~200 词简洁英文提示词，说明自由自治工作方式与工具环境（注意 `rumdl` 已排除 `src/lingagent/prompts/**`，禁止自动格式化提示词）。
   - 当 `profile.expose_transcript_path == True` 时（仅读取该正交字段，**严禁分支判断 `profile.name`**），由 `cli/main.py` 在 system prompt 末尾附加精简说明（告知 `transcript.json` 绝对/可用路径与 `{"items": [...]}` 格式及回滚保护提示）。
2. **双 Profile 默认装配（`cli/main.py`）**：
   - `assisted`：`prompt_name="assisted.md"`、`enabled_tools=["read_file", "write_file", "edit_file", "bash"]`、`context_strategy="batch_threshold"`、`expose_transcript_path=False`、`bash_max_timeout_s=600`。
   - `freehand`：`prompt_name="freehand.md"`、`enabled_tools=["read_file", "write_file", "edit_file", "bash"]`、`context_strategy="pass_through"`、`expose_transcript_path=True`、`bash_max_timeout_s=None`。
   - 根据 `profile.context_strategy` 选择实例化 `PassThroughStrategy()` 或 `BatchThresholdStrategy(output_dir=output_dir)`；注入 `FileTranscriptStore(session_dir)` 与 `CompositeTraceSink([CallTrace(trace_dir), RunSummaryCollector(...)])`。
3. **目录隔离与新增 CLI / TOML 选项**：
   - `trace_dir` 默认 `~/.lingagent/traces/<session_id>`，支持 `--trace-dir` 显式覆盖；`--resume <session_dir>` 默认新建 `~/.lingagent/traces/<session_id>-resume-<stamp>-<hex>` 避免覆写原会话的 `run_summary.json`（显式复用同一 `--trace-dir` 时，`CallTrace` 续写日志而 `run_summary.json` 记录本次恢复运行的成绩单）。`cli/main.py` 入口校检 `trace_dir` 不得与 `workdir`、`session_dir`、`output_dir` 重叠嵌套，且绝不加入 `PathPolicy` 白名单；同步更新 [../ARCHITECTURE.md](../ARCHITECTURE.md) §3.4 中 `.trace/<session_id>/` 的表述。
   - 新增 `--resume <session_dir>`：要求目标 `<session_dir>/transcript.json` **必须已存在**（不存在直接报 `ConfigError`），且与 `--session-dir` 互斥（同时传入报 `ConfigError`）。
   - TOML 顶层配置白名单开放 `"profile"`（校验值属于已支持集合 `"assisted"` / `"freehand"`）。
4. **REPL 新命令**：
   - `/clone [target_dir]`：调用 `clone_session()` 创建独立副本并打印新目录与 `--resume` 提示，不改变当前活跃会话；
   - `/fork [turn_idx]`：不带参数时列出 `find_safe_turn_boundaries()` 对应的历史节点摘要；带参数时调用 `fork_session()` 在安全边界生成带 `.state/meta.json` 的新分支会话并打印新目录，不改变当前活跃会话。
5. **Stage 3 验收与 `v0.3.0` PyPI 门面收口**：
   - 对同一基准任务实跑 `assisted` 与 `freehand` 双模式对比，生成结构化 `run_summary.json` 并勾选 [../ARCHITECTURE.md](../ARCHITECTURE.md) Stage 3 验收清单；
   - 在 `pyproject.toml` 补齐 `[project.urls]`，并将 `README.md` 中的相对文档链接转为绝对 GitHub URL，完成 `v0.3.0` PyPI 发布门面准备。
