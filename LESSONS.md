# LESSONS.md — `lingagent` 开发教训与避坑记录

> 本文件纳入 Git 仓库由团队共享维护，记录开发、Code Review、CI 与跨平台调试中踩过的真实问题，以及可复用的预防做法。

## 维护约定

1. **按阶段与步骤/模块归类，不按人区分**：每条教训标注所属 Stage、步骤/工作线及涉及模块（如 `[Stage 2 · 并行线 B · core/agent.py]`），便于后续按模块快速检索。
2. **只记可复用的根因与准则**：重点记录 Review P0/P1 隐患、状态机/架构边界坑、Windows/Linux 跨平台差异、CI/工具链陷阱与测试盲区，不记流水账。
3. **随分支 PR 更新**：不在 `main` 分支直接修改，统一在功能分支或 `docs/...` 分支补充后经 PR 合入。
4. **一条教训一个根因**：根因不同的条目拆分，同根因多表现才合并；不穷举变体凑篇幅。
5. **定期退役**：同根因条目合并，已被代码/测试完全覆盖的条目压缩，防止文档与代码漂移。

## 条目格式模板

标题用短陈述句陈述教训本身，命令式只出现在"准则"字段。场景、原因、参考均可选，仅准则必填；小教训只写准则即可，根因不显然时再补场景/原因。

```markdown
### [Stage X · 步骤/工作线 · 模块路径] 一句话陈述教训

- **场景**：什么操作/改动或审查下暴露了问题（可选）
- **原因**：导致问题的核心机制或盲区（可选）
- **准则**：可执行、可检查的编码约定或检查项；解法涉及选择时带一句权衡（为什么这个而不是那个）
- **参考**：相关文件 / PR # / Issue #（可选）
```

---

## 跨阶段通用（工程 / CI / Git / 跨平台）

### [跨阶段通用 · CI · .github/workflows/ci.yml] `setup-uv` 多 Python 矩阵缺 `cache-suffix` 会争抢缓存

- **场景**：GitHub Actions 在同 OS 矩阵同时运行 Python 3.12 与 3.13 时，`setup-uv` 缓存命中后易发生虚拟环境/依赖错乱或覆盖。
- **原因**：未区分 Python 版本的默认缓存键会导致同 OS 下不同 `python-version` job 争抢同一份缓存条目。
- **准则**：在 `astral-sh/setup-uv` 且 `enable-cache: true` 时，显式设置 `cache-suffix: py${{ matrix.python-version }}`。
- **参考**：`.github/workflows/ci.yml` / PR #5

### [跨阶段通用 · 依赖治理 · .github/dependabot.yml] Dependabot 默认策略会改写 pyproject 版本下限

- **场景**：启用 Dependabot 自动更新 `uv` 依赖后，工具立即开启 PR 强行收紧 `pyproject.toml` 中的工具最低版本下限（如 `hatchling>=1.25` 被改成 `>=1.33.0`）。
- **原因**：未限制版本策略时，Dependabot 会同时改写 `pyproject.toml` 的声明区间而非只刷新 `uv.lock`。
- **准则**：`.github/dependabot.yml` 的 `uv` 规则统一设置 `versioning-strategy: "lockfile-only"`，避免随意抬高兼容性下限。
- **参考**：`.github/dependabot.yml` / PR #8、PR #10

### [跨阶段通用 · 跨平台测试 · tests/] monkeypatch `os.name` 会破坏 `pathlib` 的平台语义

- **场景**：在 Linux 上 `monkeypatch` `os.name = "nt"` 测试 Windows MSYS 路径归一化，导致 `pathlib.Path` 崩溃。
- **原因**：`pathlib` 在非 Windows 上强改 `os.name` 会触发路径语义错乱。
- **准则**：平台分支逻辑通过显式参数（如 `is_windows: bool | None`）或条件跳过（`skipif`）验证，不改 `os.name`。
- **参考**：`tests/test_io.py` / PR #16

### [跨阶段通用 · 跨平台测试 · tests/] 完整装配期间全局伪装 `sys.platform` 在 Linux CI 必炸，平台分支须纯函数隔离测试

- **场景**：退出提示测试 monkeypatch `sys.platform="win32"` 后跑完整 `main()` 装配，本地 Windows 全绿，CI ubuntu（py3.12/3.13）上 `shutil.which` 走 Windows 分支抛 `AttributeError: 'NoneType' object has no attribute 'NeedCurrentDirectoryForExePath'`。与上条 `os.name` 教训同族：全局平台伪装污染真实宿主上的平台敏感调用。
- **原因**：装配链路含平台敏感调用（`GitShadowStore` 的 git 探测 `shutil.which`、路径风格等），伪装 `sys.platform` 使它们在真实宿主上走错分支；本地平台条件 skip 会掩盖「另一平台才执行」的测试面，本地全绿 ≠ CI 全绿。附带坑：`lingagent.cli` 再导出 `main` 函数遮蔽同名模块属性，monkeypatch 点号字符串目标 `"lingagent.cli.main._eof_key_hint"` 会解析到函数而报 AttributeError。
- **准则**：平台分支收敛为纯函数（如 `_eof_key_hint()`）单独 parametrize 测试，伪装只发生在纯函数调用内；集成接线测试不伪装平台，改用哨兵串替换 helper 断言全部文案经其路由（任何一处硬编码都会漏哨兵而失败）；对模块目标 monkeypatch 用 `importlib.import_module` 显式取模块，勿用点号字符串；写跨平台测试时以「另一平台 CI 会怎么执行」为准设计。
- **参考**：`tests/test_cli.py`、`src/lingagent/cli/main.py` / PR #61、issue #56

### [跨阶段通用 · 跨平台测试 · tests/] 等长覆写测试依赖系统时钟 tick 会偶发假失败

- **场景**：微秒内连续写同长度文件测试 `(mtime_ns, size)` 过期读守卫，存在跨平台 flaky 风险。
- **原因**：Linux coarse timer（1–4 ms）与 Windows NTFS 时间戳粒度（约 15.6 ms）下，连续两次写盘可能落入同一时间 tick。
- **准则**：涉及 `mtime_ns` 的等长覆写测试，写后用 `os.utime(..., ns=(atime_ns, before_mtime_ns + 1_000_000))` 显式推进时间戳。
- **参考**：`tests/test_fs.py` / PR #16

### [跨阶段通用 · 数值校验 · core/types.py & providers/] 散落的手写 bool/NaN 校验易漏检

- **场景**：配置类 `__post_init__`、构造器或外部数值解析（如 `timeout_s`、`trigger_ratio` 等浮点配置）接入时，传入 `True`/`False`、`float("nan")`、`float("inf")`、非 `int` 浮点或负值；随着模块增多，各处散落手写 `isinstance(..., bool)` 补丁，维护成本高。
- **原因**：Python 中 `bool` 是 `int` 子类（`isinstance(True, int)` 为 `True`，且 PEP 484 下 `pyright` 默认不拦截 `bool -> int`），`NaN` 参与 `< 0` 比较恒为 `False`，若漏检会绕过范围约束，导致后续浮点比较（如压缩阈值、超时上限）静默失效。
- **准则**：所有数值配置与外部数值解析统一复用 `core/types.py` 中的 `require_int` / `require_finite_float`（拒 `bool` → 严格类型检查 → `math.isfinite(val)` → 范围边界），不再在各模块手写补丁；遵循"入口严防，内部信任"（Parse, don't validate），在 LLM 工具参数、Provider 响应解析、配置文件及公开对象构造边界做一次严格校验，异常类可选元数据（如 `RateLimitError.retry_after`）在构造期做无异常清洗降级为 `None`，避免错误路径二次抛错击穿调用方。
- **参考**：`src/lingagent/core/types.py`、`src/lingagent/core/agent.py`、`src/lingagent/tools/registry.py`、`src/lingagent/providers/openai_chat.py` / PR #14、PR #18、PR #23

### [跨阶段通用 · 文本规范 · 全仓文件] Windows 工具链默认编码行为引发跨平台文件抖动

- **场景**：Windows 与 Linux 双端协作提交时出现文件末尾缺失换行符、CRLF 抖动。
- **原因**：Windows 工具链默认可能写入 BOM 或 CRLF。
- **准则**：全仓文件保持 UTF-8（无 BOM）、纯 LF 且文件末尾保留换行符。
- **参考**：PR #3、PR #18

### [跨阶段通用 · 协作与编码 · GitHub] GitHub 会把裸写的 `#数字` 自动链接到同号 Issue/PR

- **场景**：在 GitHub Issue 正文写列表序号时触发蓝色链接，自动关联到无关 PR/Issue。
- **原因**：GitHub Markdown 会把任意 `#数字` 解析为同仓库 Issue/PR 引用。
- **准则**：在 Issue/PR 文档中引用清单条目使用"第 N 项"，仅在真正关联 PR/Issue 时写 `#N`。
- **参考**：Issue #12

### [跨阶段通用 · 文档工具 · prompts/ & Markdown lint] 提示词的任何字节变化都是行为变化，不适用文档自动格式化

- **场景**：把 Markdown 纳入 rumdl 自动格式化时，系统提示词 `prompts/assisted.md` 被 MD041（首行须一级标题）与列表空行规则标记，自动修复会给开头的角色句加标题，直接改动提示词内容。
- **原因**：文档格式化的安全前提是"渲染等价"——改动前后渲染给人看的 HTML 相同；而提示词的消费者是原始文本本身，模型逐 token 读原文，这层前提不存在。空白改动还会使 provider 前缀缓存失效，且没有评估套件时无法验证改动优劣。
- **准则**：提示词应当格式良好（结构质量是设计决策，靠人工评审达成），但不应被格式化工具自动修改；`src/lingagent/prompts/` 整目录豁免 Markdown lint。将来若建立提示词评估套件，可放宽为"lint 只警告不自动修"；纯结构错误检查（坏代码围栏等）可只读开启。
- **参考**：`pyproject.toml` `[tool.rumdl.global]` exclude / PR #25

### [跨阶段通用 · 持久化 · append-only 日志] 崩溃半截末行须容忍并修复，中间行损坏必须抛错

- **场景**：append 中途崩溃留下半截 JSONL 末行，整份日志读取被拒；或容忍坏尾后继续 append，新记录粘在坏尾上，坏行变成中间行。
- **原因**：append 非原子，末行可能是崩溃痕迹而非真实损坏；写入前不修复坏尾，可容忍的末行损伤会恶化为致命的中间行损伤。
- **准则**：读取时容忍并丢弃损坏末行，中间行损坏照常抛错（不静默丢数据）；写入者初始化时原子修复坏尾并补全末尾换行；纯读者容忍坏尾但不修改文件。
- **参考**：`src/lingagent/trace/calltrace.py` / PR #30

### [跨阶段通用 · 测试工程 · tests/] 只喂合法输入的聚合口径测试查不出多计

- **场景**：防双计口径的测试全部喂合法输入验证相加正确，多计 bug 依然全绿通过。
- **原因**：happy path 测试无法区分"正确聚合"与"来者不拒"，多计只在不应被采纳的输入出现时暴露。
- **准则**：聚合、分类、白名单类口径的测试必须故意喂入不应被采纳的输入并断言其被排除（如携带 usage 的 run_end 事件、5xx 响应体里的 token limit 关键词）。
- **参考**：`tests/test_summary.py`、`src/lingagent/providers/openai_chat.py` / PR #18、PR #30

### [跨阶段通用 · 测试工程 · tests/] 测试期望须可独立推导，实现同源或快照 bless 的期望会锁住 bug

- **场景**：审计已有测试时发现期望值由被测代码同一套逻辑生成、或跑一遍输出直接粘贴；也有断言"没抛异常/返回非 None"代替状态正确、断言契约没承诺的细节或只查真值与条数。
- **原因**：期望值没有从契约独立推导——实现改错时期望跟着错（永远绿），或 bug 被 bless 成现状（谁修 bug 谁"弄坏测试"）；代理断言与过度/不足指定同样偏离契约承诺。
- **准则**：期望值只取三种出身：契约条款、独立手算、输入本身（round-trip）；断言契约承诺的状态而非代理信号；不断言契约未承诺的细节，也不止于真值/条数；磁盘/wire 格式本身是交付物时，结构断言即行为断言。
- **参考**：`tests/test_calltrace.py`、`tests/test_summary.py` / PR #30

### [跨阶段通用 · 测试工程 · tests/] 测试的小标准：每条有存在理由，接缝处有真组件联动

- **准则**：每条测试须能因一个可信 bug 变红，恒真断言是装饰，多余 import 的正解是删 import 而不是发明测试，覆盖率是盲区地图不是 KPI；判别用删除思想实验（说出此测试消失后能溜进的一个具体 bug，说不出即低价值，别的测试也抓即重复）与心算变异（改坏关键行看是否变红）；不为语言/框架的保证写验收测试，例外是语言特性恰是坑、测的是我们的防御（如 bool 是 int 子类）；独立交付的组件在拼装处配一条真组件 + mock 传输层的最小联动测试，两侧单测全绿不代表接口无摩擦。
- **参考**：`tests/test_summary.py` 集成冒烟、`tests/test_openai_chat.py` / PR #18、PR #30

---

## Stage 1：最小内核 + 文件与 Shell 工具

### [Stage 1 · 路径守卫 · core/io.py] 目录嵌套叠加黑名单特判会使访问控制推理复杂度倍增

- **场景**：`output_dir` 曾允许嵌在隐藏 `session_dir` 内并叠加受保护黑名单规则，导致放行优先级复杂且容易误拦截可读输出日志。
- **原因**：既允许目录层级互相嵌套、又用黑名单修补例外，会使访问控制推理复杂度成倍上升。
- **准则**：在 `PathPolicy.from_dirs()` 构造期直接禁止 `workdir` / `output_dir` / `session_dir` / `.state` 相互重叠（`session_dir` 允许包含 `output_dir` 但不得相反），配合纯白名单校验（仅对 `expose_transcript_path=True` 精确放行 `transcript.json` 单文件），保持规则简单可证。
- **参考**：`src/lingagent/core/io.py` / PR #4

### [Stage 1 · 文件工具 · tools/fs.py] 越界 offset 的空窗口误标已读会放过未读文件

- **场景**：为 `edit_file` 与已存在文件的 `write_file` 加入 Read-Before-Edit 守卫时，`read_file` 空窗口分支无条件调用 `note_file_state()`。
- **原因**：对非空文件传越界 `offset`（如 `offset=99`）同样返回空窗口，无条件记录会把一行未看的文件误标为 `fresh`。
- **准则**：`read_file` 返回空窗口仅当 `last_lineno == 0`（真·空文件）时记录指纹。
- **参考**：`src/lingagent/tools/fs.py` / PR #16、Issue #11

### [Stage 1 · 文件工具 · tools/registry.py] 未解析的 Path 作指纹字典 key 会 miss

- **原因**：指纹字典直接拿未解析 `Path` 作 key，在相对路径或 symlink 场景下 key miss。
- **准则**：`ToolContext.note_file_state()` 与 `file_state_status()` 内部统一对 `path.resolve(strict=False)` 建键。
- **参考**：`src/lingagent/tools/registry.py` / PR #16

### [Stage 1 · 中间件 · tools/registry.py] 原地篡改 ToolResult 会破坏钩子对原始输出的观测

- **场景**：截断超长输出后 `ToolHook.after_tool()` 收到被篡改内容。
- **准则**：`ToolRegistry.dispatch()` 超限截断构造新 `ToolResult` 返回，保持钩子持有的原始对象不变。
- **参考**：`src/lingagent/tools/registry.py` / PR #3

### [Stage 1 · 工具 · tools/bash.py] 类级可变 Schema 字典跨实例共享覆盖

- **场景**：多 Profile 实例共享 `BashTool` 类级 `parameters` 互相覆盖。
- **准则**：按配置动态生成的工具 Schema（如 `BashTool.parameters`）建为实例级字典。
- **参考**：`src/lingagent/tools/bash.py` / PR #14

### [Stage 1 · 中间件 · tools/registry.py] dispatch 参数收窄到具体类违反 Protocol 逆变

- **场景**：静态类型检查对 `ToolRegistry.dispatch` 传 `CoreToolContext` 报错。
- **原因**：具体类参数收窄到 `ToolContext` dataclass 违反 `ToolDispatcher` Protocol 逆变原则。
- **准则**：`dispatch(..., ctx: CoreToolContext)` 面向内核 Protocol 编程。
- **参考**：`src/lingagent/tools/registry.py` / PR #15

### [Stage 1 · Shell 加固 · tools/shell.py] NTFS 上对写入中句柄的路径 stat 不如 fstat 实时

- **原因**：Windows NTFS 对已打开写入句柄的路径 `stat()` 实时性不如 `fstat`，且有每 tick 一次的路径查找开销；输出文件被移走时路径 `stat()` 还会抛 `FileNotFoundError`。
- **准则**：在 `with output_file.open("wb") as out:` 轮询循环内用 `os.fstat(out.fileno()).st_size` 检查输出上限。
- **参考**：`src/lingagent/tools/shell.py` / PR #17

### [Stage 1 · Shell 加固 · core/types.py & tools/bash.py] 磁盘超限复用 cancelled/timed_out 会触发错误的恢复路径

- **原因**：复用 `cancelled=True` 会被 `BashTool` 转抛 `CancelledError` 误杀整轮循环；复用 `timed_out=True` 会误导模型调大超时重试再写爆磁盘。
- **准则**：`ShellRunResult` 用独立标志 `output_limit_exceeded: bool = False` 表达磁盘超限，`BashTool` 对该标志返回专门的自愈错误。
- **参考**：`src/lingagent/core/types.py`、`src/lingagent/tools/bash.py` / PR #17、Issue #12

### [Stage 1 · Shell 加固 · tools/shell.py] 简化的 ANSI 正则会漏脱现代终端序列

- **原因**：CSI 参数集遗漏 `:` 会漏脱真彩色序列；Fe 范围写作 `\\-_` 会隐含 `]` 产生歧义。
- **准则**：`_ANSI_ESCAPE_RE` 按 ECMA-48 写明 `[0-9:;<=>?]*`、显式排除 `[` / `]` 并附边界单测。
- **参考**：`src/lingagent/tools/shell.py` / PR #17

---

## Stage 2：Provider + AgentLoop + 最小 CLI

### [Stage 2 · Step 0 · tools/bash.py & cli/main.py] BashTool 默认超时超过 Profile 上限会在构造期抛错

- **场景**：`Profile.bash_max_timeout_s` 配置为 `< 120`（例如 30 秒）时，接入层按默认 `default_timeout_s=120` 直接实例化 `BashTool`，构造期校验抛出 `ValueError`。
- **原因**：`BashTool.__init__` 强制不变量 `default_timeout_s <= max_timeout_s`。
- **准则**：`cli/main.py` 组装 `BashTool` 时，若 `profile.bash_max_timeout_s is not None`，传入 `default_timeout_s=min(120, profile.bash_max_timeout_s)` 与 `max_timeout_s=profile.bash_max_timeout_s`。
- **参考**：`src/lingagent/tools/bash.py`、`docs/stage2-implementation-spec.md` / PR #14

### [Stage 2 · 并行线 B · core/agent.py] 入口前置中止晚于写入 user 消息会留下悬空消息

- **场景**：`run()` 入口已满足前置中止条件（如 `cancel.is_set()` 或后续新增的会话级停止条件；原 `max_cost_usd` 已于 Issue #31 移除）时调用 `agent.run(user_input)`。
- **原因**：在 `append(user_msg)` 后才检查前置停止条件，会在 transcript 中留下悬空未答复的 `user` 消息。
- **准则**：所有 `run()` 入口前置中止检查必须在 `repair_orphans()` 和 `append(user_msg)` 之前拦截。
- **参考**：`src/lingagent/core/agent.py`、`tests/test_agent.py` / PR #15、Issue #31

### [Stage 2 · 并行线 B · core/agent.py] 自动压缩让步热编辑时摘要 token 已经真实消耗

- **场景**：触发自动压缩调用模型摘要后，检测到外部并发热编辑而让步放弃替换历史。
- **原因**：先检查 `sync_external_edits()` 让步后直接 `return`，会丢掉已经真实支出的摘要 LLM token 消耗。
- **准则**：自动压缩拿到摘要结果后先累加 `result.usage`，再检测并发编辑决定是否让步 `apply_replacement`。
- **参考**：`src/lingagent/core/agent.py`、`tests/test_agent.py` / PR #15

### [Stage 2 · 并行线 B · core/agent.py] 回滚前采样损坏 transcript 会二次抛错绕过自动回滚

- **场景**：开启 `TraceSink` 时，`transcript.json` 损坏导致 `store.load()` 抛出 `InvalidTranscriptError`。
- **原因**：回滚前直接调 `store.load()` 为 `trace.on_edit` 采样 `before`，会再次抛出 `InvalidTranscriptError` 绕过 `rollback_to_last_good()`；`Message.from_dict()` 遇到非 `dict` 脏元素可能抛 `AttributeError`。
- **准则**：Trace 采样经 `_safe_load_for_trace()` 降级保护；非 `dict` 元素在 store 加载与 `repair_orphans()` 中防御性转错或跳过。
- **参考**：`src/lingagent/core/agent.py`、`tests/test_agent.py` / PR #15

### [Stage 2 · 并行线 B · core/agent.py] 工具取消直接退出会遗留未闭合的 tool_start 事件

- **场景**：工具执行期间捕获 `CancelledError`。
- **准则**：工具取消时先配对发射 `tool_end(is_error=True, cancelled=True)`，再补写占位消息返回。
- **参考**：`src/lingagent/core/agent.py`、`tests/test_agent.py` / PR #15

### [Stage 2 · 并行线 A · providers/openai_chat.py] 仅按关键词分类错误会被无关响应体误触发

- **场景**：上游网关返回 `500`/`404` 报错体偶发含 `"token limit"` 等词。
- **原因**：未限定状态码会导致 `5xx`/`404` 误触发上下文压缩而非退避重试。
- **准则**：关键词分类仅对 `status == 413 or status in (400, 422)` 生效。
- **参考**：`src/lingagent/providers/openai_chat.py` / PR #18

### [Stage 2 · 并行线 A · providers/openai_chat.py] 枚举 httpx 子类捕获会留缝击穿 ProviderError 边界

- **场景**：`httpx.ProxyError`/`DecodingError` 等网络/解码异常未捕获。
- **原因**：只捕获部分 `httpx` 子类会让未捕获异常击穿 `AgentLoop` 的 `except ProviderError:`。
- **准则**：`httpx.ProxyError` 归入 `retryable=True`，并用 `except httpx.HTTPError` 兜底转 `ProviderRequestError(None, False, ...)`。
- **参考**：`src/lingagent/providers/openai_chat.py` / PR #18

### [Stage 2 · 并行线 A · `providers/__init__.py`] 预设工厂硬编码关键字参数会拒绝调用方覆写

- **场景**：调用 `registry.create("openai-compatible", name="deepseek", ...)` 报 `TypeError`。
- **原因**：预设 lambda 写 `Provider(name="preset", **kwargs)` 会与调用方显式传的 `name` 冲突。
- **准则**：工厂预设使用 `**{"name": "openai-compatible", **kwargs}` 支持外部覆写。
- **参考**：`src/lingagent/providers/__init__.py` / PR #18

---

## Stage 3：热编辑上下文管理 + 自动压缩 + 轨迹观测

<!-- 模块参考：context/、trace/、prompts/freehand.md -->

### [Stage 3 · Step 0 & 并行线 A1 · core/agent.py & context/store.py] 在同步点前写盘或当场抛错会击穿热编辑与自动回滚链路

- **场景**：工具执行期或 REPL 轮间空闲期外部修改/写坏 `transcript.json`，随后进入 `AgentLoop.run()` 或 REPL 辅助命令。
- **原因**：同步前调用 `append()` 会用旧内存覆写磁盘；在 `sync_external_edits()` 或轮前压缩直接抛 `InvalidTranscriptError` 会绕过主循环回滚；只读命令误调 `sync_external_edits()` 会吃掉 SHA 变更导致漏记 `external_edit`。
- **准则**：`run()` 入口在 `repair_orphans()` 和 `append(user_msg)` 之前先执行 `_sync_external_edits()`；`FileTranscriptStore.sync_external_edits()` 遇坏盘只置 `_disk_corrupt = True` 延迟至 `load()` 抛错，轮前自动压缩捕获 `InvalidTranscriptError` 跳过并交由回滚循环处理；`/fork` 等只读命令直接只读解析磁盘文件，不触碰 store 的外部编辑状态机。
- **参考**：`src/lingagent/core/agent.py`、`src/lingagent/context/store.py`、`src/lingagent/cli/main.py` / PR #27、PR #28、PR #32

### [Stage 3 · 并行线 A2 · context/compaction.py] 小窗口下独立按比例算出的微压缩目标线会高于触发线

- **场景**：在 32k 或更小 `context_window` 下，`trigger_threshold = min(w * 0.80, w - 16_000)` 被 `reserve_tokens` 压低，但 Step A 目标线按 `w * 0.55` 独立计算时反而高于触发线（凡 `w < 35_556` 均倒挂）。
- **原因**：只钳制触发线而未等比钳制微压缩目标线，导致 Step A 短路返回后水位仍高于触发线、连续多轮反复触发。
- **准则**：Step A 短路安全目标线必须联动 `trigger_threshold` 钳制（`min(w * micro_safe_ratio, trigger_threshold * (micro_safe_ratio / trigger_ratio), max(0, trigger_threshold - 1))`），确保短路返回后显著低于触发线。
- **参考**：`src/lingagent/context/compaction.py`、`tests/test_compaction.py` / PR #29

### [Stage 3 · 并行线 A2 · context/compaction.py] 滚动摘要的贪心尾部保留会吸干全部新 Turn 导致二次压缩空转

- **场景**：历史为 `[prev_summary, turn1, turn2]` 且已触发自动压缩或 `ContextOverflowError`（`force=True, focus=None`），但 `turn1 + turn2 <= effective_keep`。
- **原因**：从后往前贪心保留后缀会把全部新 Turn 留在后缀、切点落在 `cut_idx = 1`（前缀仅剩旧 `<summary>`），随后误判为“无新内容”返回 `None`，导致自动压缩空转或超限兜底击穿主循环。
- **准则**：当前缀仅含已有 `<summary>` 且 `cut_idx` 之后仍存在安全边界 `< len(items)` 时，强制推进切点纳入至少一个新安全 Turn 合并摘要；仅当整段历史只剩 `[prev_summary, 唯一不可再分尾部]` 且无 `focus` 时才返回 `None`。
- **参考**：`src/lingagent/context/compaction.py`、`tests/test_compaction.py` / PR #29

### [Stage 3 · 收口线 C · cli/main.py] 配置合并预填默认值会抢占按 Profile 区分的字段

- **场景**：合并字典预先填入 `"bash_max_timeout_s": 600` 后，用户选 `--profile freehand`（预设不限超时 `None`）且未显式覆盖，仍被 `600` 抢占。
- **原因**：把单个 Profile 的默认值当成全局初始值参与多层合并，下游无法区分“显式配置”与“预填默认”。
- **准则**：依赖 Profile 预设的字段在多层合并前不预填常量；待确定最终 `profile` 后，再按「显式 CLI / 环境变量 / TOML > Profile 预设默认」回填。
- **参考**：`src/lingagent/cli/main.py`、`tests/test_cli.py` / PR #32

### [Stage 3 · 收口线 C · cli/main.py] 相对会话产物锚定进 workdir 会产出不可 `--resume` 的坏命令并污染工作区

- **场景**：REPL `/clone <rel>` 或 `/fork <idx> <rel>` 按 `workdir` 解析相对目标，在工作区内落盘 `transcript.json` 并提示 `lingagent --resume <workdir>/<rel>`。
- **原因**：`PathPolicy.from_dirs()` 禁止 `session_dir` 与 `workdir` 重叠，导致提示命令在当前工作区执行必报 `ConfigError` 并污染 Git 工作树。
- **准则**：会话克隆/分叉的相对目标统一锚定至 `~/.lingagent/sessions`，落盘前校验目标不得与 `workdir` 或 `trace_dir` 重叠；测试对产物目录实跑一次 `--resume` 接缝验证，不止于断言文件存在。
- **参考**：`src/lingagent/cli/main.py`、`tests/test_cli.py` / PR #32

### [Stage 3 · 收口线 C · cli/main.py] 落盘早于目录隔离校验会残留半成品目录，且 `--resume` 提前解析 JSON 会阻断坏盘自愈

- **场景**：非法重叠或文件型 `--session-dir`/`--trace-dir`、含损坏中间行的复用 `--trace-dir`，或在 `load_config()` 阶段提前解析 `--resume` 目标 JSON。
- **准则**：路径重叠与“已存在路径不得为普通文件”校验必须早于 `FileTranscriptStore` / `CallTrace` / `RunSummaryCollector` 实例化，且构造期 `(OSError, ValueError)` 统一转抛 `ConfigError`；`--resume` 入口仅检查 `transcript.json` 存在，将坏盘交由 `FileTranscriptStore` + `AgentLoop` 回滚自愈。
- **参考**：`src/lingagent/cli/main.py`、`tests/test_cli.py` / PR #32

---

## Stage 4：生态扩展与交互升级

<!-- 模块参考：providers/ 扩展、tools/ 插件、tui/、web/ -->

### [Stage 4 · Wave 1 · providers/openai_chat.py & core/agent.py] `httpx.stream()` 非 200 未先读体与空 `choices` 错包会击穿流式错误处理

- **场景**：流式请求返回非 200 状态码、OpenAI 兼容网关返回 `{"choices": [], "error": {...}}` 错包，或首包仅含 `role`/空 `content=""`。
- **原因**：`httpx.Client.stream()` 下直接读取 `response.json()`/`response.text` 会抛 `httpx.ResponseNotRead`；以 `"choices" not in chunk` 判错会漏掉带空 `choices: []` 的代理错包，把半截残片当正常完成；空增量若提前锁死“已出字禁重试”闸门会错失首包前重试。
- **准则**：流式非 200 必先 `response.read()` 再翻译异常；流内错误直接判 `isinstance(chunk.get("error"), dict)` 并沿用状态码优先分类；仅有效负载增量（`delta.has_payload()`）才发射 `llm_delta` 并锁死重试闸门，且 `llm_delta` 仅发给 `on_event` 绝不进入 `TraceSink`。
- **参考**：`src/lingagent/providers/openai_chat.py`、`src/lingagent/core/agent.py` / PR #40

### [Stage 4 · Wave 1 · runtime.py] 共享装配入口跳过配置解析器时仍须自洽校验，且测试须覆盖默认注册表

- **场景**：抽取 `create_runtime()` 供 CLI / TUI / Web / SDK 复用后，外部直接构造 `RuntimeConfig` 传入时绕过了 `resolve_runtime_config()`；早期单测全量注入自定义 `provider_registry`，漏测了默认预设工厂的参数透传。
- **原因**：跨字段校验（如 `resume=True`、`openai-compatible` 必填 `base_url`）仅留在解析器会给直接调用方留漏洞；全 mock 注册表无法暴露默认工厂与 `create_runtime()` 的形参不匹配（如 `stream=`）。
- **准则**：`create_runtime()` 入口自身补齐关键自洽校验，并将注册表工厂的 `(ValueError, TypeError)` 统一转 `ConfigError`；至少保有一条 `provider_registry=None` 的离线默认装配测试锁死参数透传契约。
- **参考**：`src/lingagent/runtime.py`、`tests/test_runtime.py` / PR #40、PR #43

### [Stage 4 · Wave 1 · cli/main.py] 多轮流式渲染未按 Turn 重置正文标志会误吞最终回答

- **场景**：Turn 1 先流式吐出工具前导文本再调用工具，Turn 2 非流式或短收尾产生最终 `final_text`；或思维链与正文交替输出。
- **原因**：正文去重标志若跨越整个 `run()` 不随 Turn 重置，Turn 2 结束时会因 Turn 1 流式输出过而跳过打印最终答案；思维链与正文切换未对称补换行会导致终端内容黏连。
- **准则**：渲染器在每次 `run_start` 与 `turn_start` 重置当轮正文与思维链标志，在 `tool_start` / `turn_start` / `run_end` 及正文与思维链切换处对称补齐换行，仅当最终返回那一轮已流式输出过正文时才跳过打印 `final_text`。
- **参考**：`src/lingagent/cli/main.py`、`tests/test_cli.py` / PR #40

### [Stage 4 · Wave 2 · runtime.py] 只读旁路直接复用主 `PathPolicy` 会被 `allow_outside_workdir` 连带放行写入

- **场景**：主会话开启 `--allow-outside-workdir` 后打开 `/btw` 旁路，或旁路 `read_file` 需要查看主会话及自身截断落盘的输出日志。
- **原因**：`PathPolicy.check_write()` 在 `allow_outside_workdir=True` 时会同时放行读/写双白名单；而若只放行 `workdir` 读权限，旁路又会因无法读取 `output_dir` 截断日志而受阻。
- **准则**：只读旁路必须构造独立 `PathPolicy(allowed_read_roots=(workdir, btw_output_dir, main_output_dir), allowed_write_roots=(), allowed_write_files=frozenset(), allow_outside_workdir=False)`，叠加仅含只读工具的 `Profile` 双保险；并经 `read_transcript_items()` 原子读盘截取安全边界，不消费主 store 的热编辑状态，坏盘直接拒入。
- **参考**：`src/lingagent/runtime.py`、`tests/test_btw.py` / PR #44

### [Stage 4 · Wave 2 · tools/checkpoint.py] 影子 Git 预建 0 字节索引或缺子目录 pathspec 会引发崩溃与越界回滚

- **场景**：在空仓（unborn `HEAD`）、仓库子目录（如 `apps/api`）或 Windows 环境下通过临时 `GIT_INDEX_FILE` 拍快照与恢复工作区。
- **原因**：`NamedTemporaryFile` 预建 0 字节文件作 `GIT_INDEX_FILE` 会导致 Git 报 `index file smaller than expected`；空仓 `git read-tree HEAD` 退出 128；`git diff-tree` 不加 `-- <rel_prefix>` 会越界覆写同级仓内目录；手写文件字节易丢权限/符号链接且在文件↔目录切换时报错。
- **准则**：`GIT_INDEX_FILE` 指向 `TemporaryDirectory` 内尚未存在的路径；无 `HEAD` 时用 `git read-tree --empty` 且首条 `commit-tree` 省略 `-p`；`git add -A` 与 `git diff-tree -r --raw --no-renames -z` 强制限定 `-- <rel_prefix>` 并叠加 `is_relative_to(workdir)` 校验；先删 `D`/`T` 并清理空父目录（保留 `.gitignore` 产物、删除期 `OSError` 包装为 `GitCheckpointError`），再用临时索引 `read-tree` + `checkout-index -f --stdin -z` 检出并跳过 `160000` gitlink。
- **参考**：`src/lingagent/tools/checkpoint.py`、`tests/test_checkpoint.py` / PR #46

### [Stage 4 · Wave 2 · runtime.py & core/agent.py] 联合回滚先改对话后改磁盘会造成状态撕裂，且须同步重置高水位与 `last_good`

- **场景**：`/rewind` 同时回退代码与对话时遇 Windows 文件锁或 Git 失败，或回退到早期节点后继续下一轮对话。
- **原因**：先改对话再还原磁盘，一旦磁盘恢复失败会留下“对话已退、代码未退”的撕裂态；直接调 `store.apply_replacement()` 不刷新 `.state/transcript.last_good.json` 也不归零 `AgentLoop._last_prompt_tokens`，会导致下一轮误触发压缩或异常时回滚回旧 `last_good`。
- **准则**：联合回滚严格执行「预检目标快照 → 先恢复磁盘工作区 → 清空 `ToolContext` 文件缓存并调用 `AgentLoop.replace_history()` → 截断目标之后的检查点记录」；`replace_history()` 逐条校验消息、经 `_safe_load_for_trace()` 采样兼容坏盘自救、执行 `apply_replacement()` + `commit_good()` 并归零 `_last_prompt_tokens`。回滚为**一次性不可回退**（issue #55）：不再登记可寻址的 `pre-rewind` 撤销点，成功后经 `CheckpointStore.truncate_after()` 失效目标之后的“未来”记录（保持 `next_seq` 单调、避免 id 复用），防止经回退到后续记录变相撤销回滚；`GitShadowStore.restore()` 内部仍拍 pre-rewind 影子 Git 快照作私有 ref 安全网，但不入检查点索引。`is_pre_rewind` 字段仅保留以兼容旧盘读取，默认回滚目标跳过此类历史记录。
- **参考**：`src/lingagent/runtime.py`、`src/lingagent/core/agent.py`、`src/lingagent/context/checkpoint.py`、`tests/test_checkpoint.py` / PR #46、issue #55

### [Stage 4 · Wave 2 · tui/widgets.py] Textual 自定义提交/换行键须用 priority 绑定，否则被输入框默认按键处理抢先消费

- **场景**：在自定义 `TextArea` 子类（Composer）上把 `Enter` 绑为提交、`Ctrl+J`/`Shift+Enter` 绑为换行，期望覆盖输入框默认的“Enter 插换行”行为。
- **原因**：Textual 的非 priority 绑定只在按键事件冒泡到 `App._on_key` 后才查询，而聚焦的 `TextArea._on_key` 会先把 `enter` 当作换行插入并消费事件，自定义绑定永远不触发；`App` 默认的 `ctrl+c` 同理会被 `TextArea` 的 copy 绑定遮蔽。
- **准则**：覆盖输入框默认按键的自定义绑定（提交、换行、以及 App 级的 Ctrl+C 三态接管）必须设 `priority=True`，使其在事件转发给聚焦 widget 之前查询；并配无头 `pilot.press` 测试断言按键确实触发了自定义动作而非默认行为。**作用域限定**：priority 只应放在拥有该键语义的 widget 上（如 Composer 的 enter）；整屏级 priority 键会越权，见下条。
- **参考**：`src/lingagent/tui/widgets.py`、`src/lingagent/tui/app.py`、`tests/test_tui.py` / Stage 4 Wave 2 TUI PR 1

### [Stage 4 · Wave 2 · tui/panels.py] 整屏级 priority enter 会越权覆盖子控件原生键语义并引发跨泵乱序，模态确认应走原生事件

- **场景**：模态屏（ModalScreen）为防止聚焦的 OptionList 吞掉 enter，在屏级绑 `Binding("enter", "confirm", priority=True)`，期望"回车确认高亮项"。
- **原因**：priority 绑定在 App 泵按「App→模态→焦点控件」抢先消费，作用域是整屏而非单个控件：①焦点在 Cancel 按钮上按 Enter 也执行确认（压过 Button 自己的 enter→press）；②RadioSet 的 enter/space 原生 toggle 被截胡，键盘高亮与实际提交值不一致；③同一终端读取批次的快速按键中，导航/字符键前转给 OptionList/Input 自己的泵后 App 不等待其处理，紧接着在 App 泵消费 priority Enter——down+enter 选中旧项、Input 刚输入的字符丢失。
- **准则**：模态/复合界面不要用整屏级 priority 键表达"确认"；改走原生事件语义——`OptionList.OptionSelected`（列表回车=选中即确认）、`Input.Submitted`（输入框回车）、`Button.Pressed`（各按钮自己的 enter/点击），RadioSet 保留原生 enter/space toggle。此类事件天然在控件泵内按序处理，跨泵乱序随之消失。**浮层补全这类不能夺焦的场合**（焦点须常驻输入框，无法把回车交给原生 OptionList）同理：把 Enter/上下/Tab/Esc 全收进输入框自身的 `_on_key`（widget 泵，与字符插入同序），状态在插入后**同步**刷新而非只靠异步 `Changed` 消息（否则同批 Enter 读到过期候选/高亮），Esc 改非 priority 让输入框先在泵内 dismiss（配抑制位防在途 `Changed` 重开）。配测试：Tab/焦点到 Cancel 后 Enter 必须取消、键盘选 radio 后确认值一致、同批 down+enter 与快速字符+enter 的结果正确；补全另需**绕开 `pilot.press` 逐键 drain**、用 `app.post_message(events.Key)` 同批投递多键的回归。
- **参考**：`src/lingagent/tui/panels.py`、`src/lingagent/tui/widgets.py`、`tests/test_tui.py` / Stage 4 Wave 2 TUI PR 2

### [Stage 4 · Wave 2 · tui/app.py] Textual thread worker 的退出清理须用完成事件而非 join 线程，且取消信号要在 `_shutdown` 内置位

- **场景**：TUI 用 `@work(thread=True)` 在后台跑 `agent.run`/`agent.compact`，退出（含致命异常路径）前需取消并等待这些线程结束，再释放 Provider 连接池。
- **原因**：thread worker 跑在 asyncio 默认 `ThreadPoolExecutor` 的持久线程上，工作函数返回后线程不退出，`threading.current_thread().join()` 会永久挂死；Python 3.12 上 `App.run()` 走 `asyncio.run()`，其 `Runner.close()` 的 `shutdown_default_executor()` 在 `run()` 返回之前就阻塞等待 executor 线程，把取消置位放在 `run()` 之后的 finally 为时已晚（阻塞 worker 等不到信号，退出卡到 provider 超时或 300 秒）；致命异常经 `_handle_exception` 关闭消息但不投递 `ExitApp`，`_on_exit_app` 钩子兜不住；完成事件若在 worker 线程体内才注册，cleanup 快照会漏掉尚未进入函数体的 worker。
- **准则**：每个 worker 配一个完成 `threading.Event`，在 UI 线程调度 worker 之前注册并传入，worker 仅在 finally 里 `set` 与移除；清理时 `event.wait(timeout)` 而非 join 线程；取消信号必须在 `App._shutdown`（run_async 内、loop 仍存活、executor 关闭之前）置位，`run_tui_app` 的 finally 仅作幂等兜底；有界等待超时须记录 warning 而非静默放弃。真实退出路径用 `app.run(headless=True, auto_pilot=...)` 测试，替换 `run` 的同步 fake 会绕过 `asyncio.run` 关闭顺序而检不出时机坑。
- **参考**：`src/lingagent/tui/app.py`、`tests/test_tui.py` / Stage 4 Wave 2 TUI PR 1

### [Stage 4 · Wave 2 · tui/app.py & tui/widgets.py] Textual 关闭剪枝期的定时器与消息处理器触碰 DOM 会崩溃，须设关闭守卫与防御查询

- **场景**：TUI 退出或致命异常时，`set_interval` 的流式节流回调、排队的事件处理器仍可能触发，访问已被剪枝的 widget。
- **原因**：`run_test` 上下文收尾与应用关闭会剪枝 DOM，但不一定置位 `_exit`；周期回调或消息处理器此时 `query_one` 抛 `NoMatches` 使应用崩溃，且崩溃归到当时正在收尾的测试上，表现为失败点在不同测试间漂移、单跑全绿合跑炸。
- **准则**：DOM 访问前检查 `_exit`/`_closing`/`_pruning` 三标志（统一为 `_shutting_down` 属性）提前返回；周期回调用防御性 `query`（空即跳过）而非 `query_one`；跟滚等延迟滚动合并为每刷新一次并以位置 mark 中止守卫，规避异步 reactive watch 的 stale 标志竞态。
- **参考**：`src/lingagent/tui/app.py`、`src/lingagent/tui/widgets.py`、`tests/test_tui.py` / Stage 4 Wave 2 TUI PR 1

### [Stage 4 · Wave 2 · tui/widgets.py & tui/app.py & tui/panels.py] Textual 展示不可控文本须关闭 Rich markup，否则吞字或致命崩溃

- **场景**：TUI 用 `Static` 子类、`notify()` 与 `OptionList` 展示用户输入、模型 thinking、工具参数 JSON、文件路径、异常信息、检查点 label、workdir、转录摘要等不可控文本。
- **原因**：`Static.__init__`、`App.notify` 与 `OptionList` 均默认 `markup=True`。文本中出现的 `[red]`/`[bold]` 等会被当作 Rich 标记静默吞掉并错色；一旦出现不匹配的闭合方括号（如 `[/]`、`a[/b]`，在代码、正则、报错串中极常见）会触发 `MarkupError`，使整个 TUI 崩溃退出（OptionList 在渲染取高时即崩，打开模态即致命）。
- **准则**：凡展示原始文本的 `Static` 子类、`add_user`/`add_system` 工厂、`notify()` 与 `OptionList` 一律显式 `markup=False`；只有刻意渲染 Markdown 的 `Markdown` widget 保留解析。配含 `[/]` 与 `[red]raw[/]` 的 prompt/thinking/tool-args/检查点 label/转录摘要回归测试，**实际挂载渲染**（只比较 option.prompt 原始字符串测不出渲染崩溃），断言文本逐字保留且应用不退出。
- **参考**：`src/lingagent/tui/widgets.py`、`src/lingagent/tui/app.py`、`src/lingagent/tui/panels.py`、`tests/test_tui.py` / Stage 4 Wave 2 TUI PR 1–2

### [Stage 4 · Wave 2 · runtime.py & tui/app.py] 跨接入层语义变更须 runtime 强制 + deprecated 字段过渡，UI 分歧立 issue 跟踪

- **场景**：rewind 改为一次性不可回退（issue #55）时，同事正并行开发 TUI 面板（`feat/s4-tui-panels`）；直接删除 `RewindResult.pre_rewind_checkpoint` 公共字段会击穿未适配的 TUI（AttributeError），而顺手改 TUI 源码又会制造合并冲突。
- **原因**：接入层（cli/tui）直接引用公共 dataclass 字段并以断言固化旧行为；语义变更若只落在单一接入层，两端行为分叉；删除公共字段对并行分支属破坏性变更。
- **准则**：新语义在 runtime 层强制（对所有接入层等效生效，如 `truncate_after` 截断未来记录）；公共字段保留为 deprecated 恒 `None` 过渡，UI 源码零改动，UX 对齐留给对应面板 PR 并在 spec 注记；还原 UI 测试时区分「源码还原」与「断言过期」——走真实 runtime 的旧断言仍会因新语义失效，须最小修正并注释原因；残留 UX 分歧必须立 issue 提醒并行开发者（如 TUI 无参仍列表、`/rewind list` 误报 Unknown checkpoint），不能只留在口头汇报。
- **参考**：`src/lingagent/runtime.py`、`src/lingagent/tui/app.py`、`tests/test_tui.py` / PR #64、issue #55、issue #65

### [Stage 4 · Wave 2 · tui/app.py] Textual 消息处理器的每个 await 挂起点都可能交错其他消息，状态作废须在 await 前、代际复核须在 await 后

- **场景**：TUI 抽屉关闭流程 `await drawer.remove()` 挂起期间，消息泵继续投递排队的提交/快捷键消息；事件处理器内 `await` 强制 flush（可能等锁）或 `await Markdown.set_text()` 期间，抽屉可能已被关闭并重开。
- **原因**：Textual 消息泵"串行处理"仅指同一时刻只有一个处理器在运行，**不代表 await 挂起期间没有其他消息被处理**——把"串行"误读为"await 期间不可重入"会漏掉两类竞态：①关闭流程在 await 之后才清空会话状态，挂起窗口内排队的提交会在垂死会话上启动新 worker（清理者不等它就删临时目录），或快速重开的新代际状态被恢复执行的旧关闭流程覆写；②事件处理器仅在入口校验代际，await 恢复后直接改写新代际的渲染状态。
- **准则**：关闭/替换共享资源的异步流程，把快照、代际递增（作废旧代）、状态清空全部放在第一个 await **之前**同步完成，await 之后不再覆写任何运行态；事件处理器在**每个** await 之后复核代际/关闭标志/目标 widget 仍存在；入口守卫（如 closing 标志）覆盖所有能启动 worker 的路径。审查此类代码时逐个 await 挂起点按"可交错"走查；回归测试用 asyncio.Event 门控被包装的 remove/flush，在挂起窗口内注入消息确定性地复现竞态。
- **参考**：`src/lingagent/tui/app.py`、`tests/test_tui.py` / Stage 4 Wave 2 TUI PR 2

### [Stage 4 · Wave 2 · tui/app.py] 守卫/不变量修复须枚举全部同语义入口，"修一处漏镜像"是反复出现的逃逸模式

- **场景**：TUI 多轮审查里同类缺陷反复在"镜像位置"复发——`/btw` 命令路径加了 `_btw_closing` 守卫，Ctrl+B 快捷键入口 `action_btw` 漏修；退出路径 `_close_stale_session` 包了 try/except，`_shutdown`/`_shutdown_workers_sync` 裸调 `close()` 漏包；`_main_transcript()` 显式 id 选择推广到多数调用点，`_flush_buffers` 仍 `query(TranscriptView).first()` 依赖 DOM 顺序漏改。
- **原因**：同一语义（关闭守卫、清理容错、主视图选择）往往有多个入口/调用点分散在不同方法；只修被审查指出的那一处，其余同语义入口在相同触发条件下照样缺陷。审查者按"模式"而非"单点"找问题，作者按"单点"修，于是每轮都在镜像位置再逃逸一次。
- **准则**：修守卫/不变量类缺陷时，先全局枚举同语义入口再动手——grep 该标志的所有消费点（如 `_btw_closing`）、该资源的所有清理点（如 `session.close()`）、该不变量的所有违反点（如裸 `query(TranscriptView)`），逐一核对是否需同款修复；把"是否还有镜像位置"作为自审固定一问。防御一致性修复（如按 id 选主视图）若当前 DOM 顺序恰好正确而无击杀路径，补一个模拟违反条件（如倒置 query 返回顺序）的回归来固化不变量。
- **参考**：`src/lingagent/tui/app.py`、`tests/test_tui.py` / Stage 4 Wave 2 TUI PR 2（朋友第二/三轮复审）
