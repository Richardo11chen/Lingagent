# LESSONS.md — `lingagent` 开发教训与避坑记录

> 本文件纳入 Git 仓库由团队共享维护，专门沉淀开发、Code Review、CI 与跨平台调试中踩过的真实坑与可复用防呆规则。

## 维护约定

1. **按阶段与步骤/模块归类，不按人区分**：每条教训标注所属 Stage、步骤/工作线及涉及模块（如 `[Stage 2 · 并行线 B · core/agent.py]`），便于后续按模块快速检索。
2. **只记可复用的根因与准则**：重点记录 Review P0/P1 隐患、状态机/架构边界坑、Windows/Linux 跨平台差异、CI/工具链陷阱与测试盲区，不记流水账。
3. **随分支 PR 更新**：不在 `main` 分支直接修改，统一在功能分支或 `docs/...` 分支补充后经 PR 合入。

## 条目格式模板

```markdown
### [Stage X · 步骤/工作线 · 模块路径] 一句话概括教训

- **触发场景**：什么操作/改动或审查下暴露了问题
- **根因**：导致问题的核心机制或盲区
- **准则 / 防呆做法**：以后必须遵守的检查项或编码约定
- **参考**：相关文件 / PR # / Issue #（可选）
```

---

## 跨阶段通用（工程 / CI / Git / 跨平台）

### [跨阶段通用 · CI · .github/workflows/ci.yml] `setup-uv` 多 Python 矩阵必须配置 `cache-suffix`

- **触发场景**：GitHub Actions 在同 OS 矩阵同时运行 Python 3.12 与 3.13 时，`setup-uv` 缓存命中后易发生虚拟环境/依赖错乱或覆盖。
- **根因**：未区分 Python 版本的默认缓存键会导致同 OS 下不同 `python-version` job 争抢同一份缓存条目。
- **准则 / 防呆做法**：在 `astral-sh/setup-uv` 且 `enable-cache: true` 时，务必显式设置 `cache-suffix: py${{ matrix.python-version }}`。
- **参考**：`.github/workflows/ci.yml` / PR #5

### [跨阶段通用 · 依赖治理 · .github/dependabot.yml] `uv` 生态 Dependabot 应设 `versioning-strategy: "lockfile-only"`

- **触发场景**：启用 Dependabot 自动更新 `uv` 依赖后，工具立即开启 PR 强行收紧 `pyproject.toml` 中的工具最低版本下限（如 `hatchling>=1.25` 被改成 `>=1.33.0`）。
- **根因**：未限制版本策略时，Dependabot 会同时改写 `pyproject.toml` 的声明区间而非只刷新 `uv.lock`。
- **准则 / 防呆做法**：`.github/dependabot.yml` 的 `uv` 规则统一设置 `versioning-strategy: "lockfile-only"`，避免随意抬高兼容性下限。
- **参考**：`.github/dependabot.yml` / PR #8、PR #10

### [跨阶段通用 · 跨平台测试 · tests/] 跨平台测试严禁 `monkeypatch` `os.name`，等长覆写勿赌系统时钟 tick

- **触发场景**：（1）在 Linux 上 `monkeypatch` `os.name = "nt"` 测试 Windows MSYS 路径归一化导致 `pathlib.Path` 崩溃；（2）微秒内连续写同长度文件测 `(mtime_ns, size)` 过期读守卫存在跨平台 Flaky 风险。
- **根因**：`pathlib` 在非 Windows 上强改 `os.name` 会触发路径语义错乱；Linux coarse timer（1–4 ms）与 Windows NTFS 时间戳粒度（约 15.6 ms）下，连续两次写盘可能落入同一时间 tick。
- **准则 / 防呆做法**：平台分支逻辑通过显式参数（如 `is_windows: bool | None`）或条件跳过（`skipif`）验证，不改 `os.name`；涉及 `mtime_ns` 的等长覆写测试，写后用 `os.utime(..., ns=(atime_ns, before_mtime_ns + 1_000_000))` 显式推进时间戳。
- **参考**：`tests/test_io.py`、`tests/test_fs.py` / PR #16

### [跨阶段通用 · 数值校验 · core/types.py & providers/] 数值配置与外部字段统一经校验原语拦截 `bool`、`NaN` 与 `inf`，避免到处打补丁

- **触发场景**：配置类 `__post_init__`、构造器或外部响应费用（`usage.cost`）接入时，传入 `True`/`False`、`float("nan")`、`float("inf")`、非 `int` 浮点或负值；随着模块增多，各处散落手写 `isinstance(..., bool)` 补丁，易漏检且维护成本高。
- **根因**：Python 中 `bool` 是 `int` 子类（`isinstance(True, int)` 为 `True`，且 PEP 484 下 `pyright` 默认不拦截 `bool -> int`），`NaN` 参与 `< 0` 比较恒为 `False`，若漏检会污染 `total_cost_usd` 并使 `max_cost_usd` 预算熔断失效。
- **准则 / 防呆做法**：
  1. 所有数值配置与外部数值解析统一按“拒 `bool` → 严格类型检查 → `math.isfinite(val)` → 范围边界”校验，**统一复用 `core/types.py` 中的 `require_int` / `require_finite_float`，不再在各模块散落手写 `isinstance(..., bool)`**；
  2. 遵循“入口严防，内部信任”（Parse, don't validate）：在 LLM 工具参数、Provider 响应解析、配置文件及公开对象构造边界做一次严格校验；异常类可选元数据（如 `RateLimitError.retry_after`）在构造期做无异常清洗降级为 `None`，避免错误路径二次抛错击穿调用方。
- **参考**：`src/lingagent/core/types.py`、`src/lingagent/core/agent.py`、`src/lingagent/tools/registry.py`、`src/lingagent/providers/openai_chat.py` / PR #14、PR #18

### [跨阶段通用 · 协作与编码 · GitHub & 文本规范] 源码统一 UTF-8（无 BOM）+ LF + 末尾换行；Issue 中勿用 `#数字` 作条目序号

- **触发场景**：Windows 与 Linux 双端协作提交时出现文件末尾缺失换行符、CRLF 抖动；在 GitHub Issue 正文写列表序号时触发蓝色链接自动关联到无关 PR/Issue。
- **根因**：Windows 工具链默认可能写入 BOM 或 CRLF；GitHub Markdown 会把任意 `#数字` 解析为同仓库 Issue/PR 引用。
- **准则 / 防呆做法**：全仓文件保持 UTF-8（无 BOM）、纯 LF 且文件末尾保留换行符；在 Issue/PR 文档中引用清单条目使用“第 N 项”，仅在真正关联 PR/Issue 时写 `#N`。
- **参考**：PR #3、PR #18、Issue #12

### [跨阶段通用 · 文档工具 · prompts/ & Markdown lint] 提示词应当格式良好，但不应被格式化工具自动修改

- **触发场景**：把 Markdown 纳入 rumdl 自动格式化时，系统提示词 `prompts/assisted.md` 被 MD041（首行须一级标题）与列表空行规则标记，自动修复会给开头的角色句加标题，直接改动提示词内容。
- **根因**：文档格式化的安全前提是“渲染等价”——改动前后渲染给人看的 HTML 相同；而提示词的消费者是原始文本本身，模型逐 token 读原文，任何字节变化都是行为变化，这层安全网不存在。空白改动还会使 provider 前缀缓存失效，且没有评估套件时无法验证改动优劣。
- **准则 / 防呆做法**：提示词应当格式良好（结构质量是设计决策，靠人工评审达成），但不应被格式化工具自动修改；`src/lingagent/prompts/` 整目录豁免 Markdown lint。将来若建立提示词评估套件，可放宽为“lint 只警告不自动修”；纯结构错误检查（坏代码围栏等）可只读开启。
- **参考**：`pyproject.toml` `[tool.rumdl.global]` exclude / PR #25

---

## Stage 1：最小内核 + 文件与 Shell 工具

### [Stage 1 · 路径守卫 · core/io.py] 用“物理分离 + 纯白名单”替代“黑名单与重叠特判”

- **触发场景**：`output_dir` 曾允许嵌在隐藏 `session_dir` 内并叠加受保护黑名单规则，导致放行优先级复杂且容易误拦截可读输出日志。
- **根因**：既允许目录层级互相嵌套、又用黑名单修补例外，会使访问控制推理复杂度成倍上升。
- **准则 / 防呆做法**：在 `PathPolicy.from_dirs()` 构造期直接禁止 `workdir` / `output_dir` / `session_dir` / `.state` 相互重叠（`session_dir` 允许包含 `output_dir` 但不得相反），配合纯白名单校验（仅对 `expose_transcript_path=True` 精确放行 `transcript.json` 单文件），保持规则简单可证。
- **参考**：`src/lingagent/core/io.py` / PR #4

### [Stage 1 · 文件工具 · tools/fs.py & tools/registry.py] 先读守卫须区分空文件与越界 `offset`，且指纹 key 内部规范化

- **触发场景**：为 `edit_file` 与已存在文件的 `write_file` 加入 Read-Before-Edit + `(mtime_ns, size)` 过期读守卫时，`read_file` 空窗口分支与 `ToolContext` 指纹字典键存在边界漏洞。
- **根因**：`read_file` 对非空文件传越界 `offset`（如 `offset=99`）同样返回空窗口，若无条件 `note_file_state()` 会把一行未看的文件误标为 `fresh`；指纹字典直接拿未解析 `Path` 作 key 会在相对路径或 symlink 场景下 key miss。
- **准则 / 防呆做法**：`read_file` 返回空窗口仅当 `last_lineno == 0`（真·空文件）时记录指纹；`ToolContext.note_file_state()` 与 `file_state_status()` 内部统一对 `path.resolve(strict=False)` 建键。
- **参考**：`src/lingagent/tools/fs.py`、`src/lingagent/tools/registry.py` / PR #16、Issue #11

### [Stage 1 · 中间件与工具 · tools/registry.py & tools/bash.py] 截断不原地篡改 `ToolResult`，工具 Schema 不共享类级可变字典，`dispatch` 遵守 Protocol 逆变

- **触发场景**：（1）截断超长输出后 `ToolHook.after_tool()` 收到被篡改内容；（2）多 Profile 实例共享 `BashTool` 类级 `parameters` 互相覆盖；（3）静态类型检查对 `ToolRegistry.dispatch` 传 `CoreToolContext` 报错。
- **根因**：原地修改 `result` 破坏钩子观测原始输出的约定；类属性可变字典跨实例共享；具体类参数收窄到 `ToolContext` dataclass 违反 `ToolDispatcher` Protocol 逆变原则。
- **准则 / 防呆做法**：`ToolRegistry.dispatch()` 超限截断构造新 `ToolResult` 返回（保持钩子持有的原始对象不变）；按配置动态生成的工具 Schema（如 `BashTool.parameters`）必须建为实例级字典；`dispatch(..., ctx: CoreToolContext)` 面向内核 Protocol 编程。
- **参考**：`src/lingagent/tools/registry.py`、`src/lingagent/tools/bash.py` / PR #3、PR #14、PR #15

### [Stage 1 · Shell 加固 · tools/shell.py & core/types.py] 轮询查大小用 `os.fstat`，磁盘超限绝不复用 `cancelled`/`timed_out`，ANSI 正则按 ECMA-48 写明范围

- **触发场景**：实现百兆失控输出强杀、预览清洗与 headless 护栏时，涉及轮询文件大小读取、终止状态表达及正则字符类写法边界。
- **根因**：Windows NTFS 对已打开写入句柄的路径 `stat()` 实时性不如 `fstat` 且有路径查找开销；复用 `cancelled=True` 会被 `BashTool` 转抛 `CancelledError` 误杀整轮循环，复用 `timed_out=True` 会误导模型调大超时再写爆磁盘；CSI 正则遗漏 `:` 会漏脱真彩色序列，Fe 范围写作 `\\-_` 会隐含 `]` 产生歧义。
- **准则 / 防呆做法**：在 `with output_file.open("wb") as out:` 循环内用 `os.fstat(out.fileno()).st_size` 检查上限；`ShellRunResult` 新增独立标志 `output_limit_exceeded: bool = False`；`_ANSI_ESCAPE_RE` 按 ECMA-48 写明 `[0-9:;<=>?]*`、显式排除 `[` / `]` 并附边界单测。
- **参考**：`src/lingagent/tools/shell.py`、`src/lingagent/tools/bash.py`、`src/lingagent/core/types.py` / PR #3、PR #17、Issue #12

---

## Stage 2：Provider + AgentLoop + 最小 CLI

### [Stage 2 · Step 0 · tools/bash.py & cli/main.py] Composition Root 装配 `BashTool` 时须按 `Profile.bash_max_timeout_s` 钳制默认超时

- **触发场景**：`Profile.bash_max_timeout_s` 允许配置为 `< 120`（例如 `30` 秒），若接入层按默认 `default_timeout_s=120` 直接实例化 `BashTool`，构造期校验会直接抛出 `ValueError`。
- **根因**：`BashTool.__init__` 强制不变量 `default_timeout_s <= max_timeout_s`。
- **准则 / 防呆做法**：`cli/main.py` 组装 `BashTool` 时，若 `profile.bash_max_timeout_s is not None`，自动传入 `default_timeout_s=min(120, profile.bash_max_timeout_s)` 与 `max_timeout_s=profile.bash_max_timeout_s`。
- **参考**：`src/lingagent/tools/bash.py`、`docs/stage2-implementation-spec.md` / PR #14

### [Stage 2 · 并行线 B · core/agent.py] 预算熔断须前置在写入 `user` 消息之前，自动压缩让步热编辑仍须计费

- **触发场景**：（1）会话累计花费已达 `max_cost_usd` 后再次调用 `agent.run(user_input)`；（2）触发自动压缩调用模型摘要后，检测到外部并发热编辑而让步放弃替换历史。
- **根因**：若在 `append(user_msg)` 后才检查预算，会在 transcript 中留下悬空未答复的 `user` 消息；若先检查 `sync_external_edits()` 让步后直接 `return`，会丢掉已经真实支出的摘要 LLM token 与费用。
- **准则 / 防呆做法**：`run()` 入口在 `repair_orphans()` 和 `append(user_msg)` 之前先执行 `_is_cost_exceeded()` 拦截；自动压缩拿到摘要结果后先累加 `result.usage`，再检测并发编辑决定是否让步 `apply_replacement`。
- **参考**：`src/lingagent/core/agent.py`、`tests/test_agent.py` / PR #15

### [Stage 2 · 并行线 B · core/agent.py] `InvalidTranscriptError` 回滚路径与工具取消必须守住事件配对与防二次抛错不变量

- **触发场景**：（1）开启 `TraceSink` 时，`transcript.json` 损坏导致 `store.load()` 抛出 `InvalidTranscriptError`；（2）工具执行期间捕获 `CancelledError`。
- **根因**：回滚前若直接调 `store.load()` 为 `trace.on_edit` 采样 `before`，会再次抛出 `InvalidTranscriptError` 绕过 `rollback_to_last_good()`；`Message.from_dict()` 遇到非 `dict` 脏元素可能抛 `AttributeError`；工具取消直接退出会遗留未闭合的 `tool_start` 事件。
- **准则 / 防呆做法**：Trace 采样经 `_safe_load_for_trace()` 降级保护（非 `dict` 元素在 store 加载与 `repair_orphans()` 中防御性转错或跳过）；工具取消时先配对发射 `tool_end(is_error=True, cancelled=True)` 再补写占位消息返回。
- **参考**：`src/lingagent/core/agent.py`、`tests/test_agent.py` / PR #15

### [Stage 2 · 并行线 A · providers/openai_chat.py & `providers/__init__.py`] Provider 严守 `ProviderError` 边界、400/422 状态码限定与预设工厂参数覆写

- **触发场景**：（1）上游网关返回 `500`/`404` 报错体偶发含 `"token limit"` 等词；（2）`httpx.ProxyError`/`DecodingError` 等网络/解码异常未捕获；（3）调用 `registry.create("openai-compatible", name="deepseek", ...)` 报 `TypeError`。
- **根因**：未限定状态码会导致 `5xx`/`404` 误触发上下文压缩而非退避重试；只捕获部分 `httpx` 子类会让未捕获异常击穿 `AgentLoop` 的 `except ProviderError:`；预设 lambda 若写 `Provider(name="preset", **kwargs)` 会与调用方显式传的 `name` 冲突。
- **准则 / 防呆做法**：关键词分类仅对 `status == 413 or status in (400, 422)` 生效；`httpx.ProxyError` 归入 `retryable=True`，并用 `except httpx.HTTPError` 兜底转 `ProviderRequestError(None, False, ...)`；工厂预设使用 `**{"name": "openai-compatible", **kwargs}` 支持外部覆写。
- **参考**：`src/lingagent/providers/openai_chat.py`、`src/lingagent/providers/__init__.py` / PR #18

---

## Stage 3：热编辑上下文管理 + 自动压缩 + 轨迹观测

<!-- 模块参考：context/、trace/、prompts/freehand.md -->

---

## Stage 4：生态扩展与交互升级

<!-- 模块参考：providers/ 扩展、tools/ 插件、tui/、web/ -->
