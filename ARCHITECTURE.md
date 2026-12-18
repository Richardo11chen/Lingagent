# `lingagent` 整体软件架构设计

> **定位**：面向 Python 3.12+、原生跨 Windows / Linux、采用 **“稳定内核 + 按扩展轴分包 + 独立接入层”** 结构的 Agent Harness，同时服务 **当下中级模型（极简护栏 + 业界标准记忆）** 与 **未来前沿模型（极简自治释放上限）**。
>

---

## 全局总览（30 秒速览）

### 四条不可打破的全局不变量

1. **一套主循环，双模式 Profile 驱动**：`core/agent.py` 严禁按 `profile.name` 分支，永远只读声明式 `Profile` 的正交能力字段；Profile 在会话启动时锁定。
2. **稳定内核 + 依赖倒置**：`core/` 只依赖 `core/types.py` 与 `core/protocols.py`，**绝不导入** `providers/`、`tools/`、`context/`、`trace/` 的任何具体实现；四大扩展包之间**彼此零互引**。
3. **极简护栏**：只保留不加真会炸的底线保护（极简参数校验、异常转文本、防 OOM 落盘截断、读写双白名单、子进程剔除 `*_API_KEY`），不堆砌重框架；`ToolHook` 仅留默认空挂钩位。
4. **核心极简 + 可选依赖分层**：核心运行依赖只有 **`httpx>=0.28`**；特定插件/界面放入 `[project.optional-dependencies]` 按需懒导入，互不拖累。

### 终态架构与各文件所属 Stage 地图

```mermaid
flowchart TB
    subgraph Entry["接入层 / Composition Root [Stage 2 · Stage 4]"]
        CLI["cli/main.py [S2] · 纯文本 REPL"]
        TUI["tui/ [S4] · Textual TUI（可选 [tui] extra）· web/ 规划中"]
    end

    subgraph Core["稳定内核层 core/ (零具体实现依赖)"]
        Types["core/types.py [S1] · 数据模型 / Profile / 5 异常"]
        Proto["core/protocols.py [S1~S3] · 纯 typing.Protocol"]
        IO["core/io.py [S1] · 原子写 / 路径归一化 / 双白名单"]
        Agent["core/agent.py [S2] · AgentLoop 主循环"]
    end

    subgraph Ext["四大扩展轴 (彼此零互引，仅依赖 core/)"]
        Tools["tools/ [S1] · registry / fs / bash / shell"]
        Providers["providers/ [S2/S4] · openai_chat / (anthropic, gemini)"]
        Context["context/ [S3] · store / compaction"]
        Trace["trace/ [S3] · calltrace / summary"]
    end

    CLI & TUI --> Agent & Tools & Providers & Context & Trace
    Agent --> Proto & Types
    Proto --> Types
    Tools & Context --> Proto & Types & IO
    Providers & Trace --> Proto & Types
```

```text
lingagent/
├── pyproject.toml                  # [S1] Python 3.12+, 核心 httpx + dependency-groups
├── README.md                       # [S1] 项目与 PyPI 简明入口
├── ARCHITECTURE.md                 # 本文档（唯一架构契约）
├── src/lingagent/
│   ├── __init__.py                 # [S1] 唯一公共门面（__all__ 控制对外 API）
│   ├── py.typed                    # [S1] PEP 561 完整类型标记（mypy/pyright）
│   ├── core/                       # 【稳定内核层】
│   │   ├── types.py                # [S1] 数据模型 + Profile + 5 异常
│   │   ├── protocols.py            # [S1→S3] 纯 Protocol 接口（随 Stage 补齐）
│   │   ├── io.py                   # [S1] atomic_write_bytes + resolve_path + 双白名单 + truncate_middle
│   │   └── agent.py                # [S2] AgentLoop 状态机 + compact() + on_event
│   ├── tools/                      # 【扩展轴 1：工具族】
│   │   ├── __init__.py             # [S1] 轻量导出
│   │   ├── registry.py             # [S1] ToolRegistry 统一中间件 + ToolContext
│   │   ├── fs.py                   # [S1] read_file / write_file / edit_file
│   │   ├── bash.py                 # [S1] bash 工具（按 OS 动态描述）
│   │   ├── shell.py                # [S1] ShellBackend（Win 强制 Git Bash / POSIX）
│   │   └── checkpoint.py           # [S4] GitShadowStore（影子 Git 检查点与安全还原）
│   ├── providers/                  # 【扩展轴 2：模型协议】
│   │   ├── __init__.py             # [S2] ProviderRegistry
│   │   ├── openai_chat.py          # [S2] OpenAIChatProvider（S4 增加流式）
│   │   └── anthropic.py            # [S4] AnthropicProvider（Messages API + SSE + thinking_blocks）
│   ├── context/                    # 【扩展轴 3：记忆存储与压缩】
│   │   ├── __init__.py             # [S4] ContextStrategyRegistry
│   │   ├── store.py                # [S3] TranscriptStore（热编辑/tail/回滚/孤儿修补）
│   │   ├── compaction.py           # [S3] PassThrough + BatchThreshold（3入口+StepA/B）
│   │   └── checkpoint.py           # [S4] CheckpointStore（对话检查点索引与快照；rewind 一次性不可回退，truncate_after 失效目标后记录，见 issue #55）
│   ├── trace/                      # 【扩展轴 4：可观测性】
│   │   ├── calltrace.py            # [S3] 物理隔离字节级追踪（blobs + requests）
│   │   └── summary.py              # [S3] run_summary.json 实验成绩单
│   ├── prompts/                    # 内置资产（importlib.resources.files() 读取）
│   │   ├── assisted.md             # [S2] 中级模型提示词
│   │   ├── freehand.md             # [S3] 前沿模型 ~200 词提示词
│   │   └── btw.md                  # [S4] /btw 只读旁路提示词
│   ├── runtime.py                  # [S4] 零 I/O 薄组装工厂（配置加载 + RuntimeConfig + create_runtime）
│   ├── cli/
│   │   └── main.py                 # [S2] Composition Root（组装注入 + CLI 入口）
│   └── tui/                        # 【接入层 · 可选 [tui] extra】Textual TUI（全仓懒导入 textual）
│       ├── __init__.py             # [S4] run_tui 惰性入口（textual 缺席时包仍可导入）
│       ├── app.py                  # [S4] LingAgentTUIApp（布局 / thread worker / 键路由 / 斜杠命令）
│       ├── panels.py               # [S4] BtwDrawer / RewindModal / ForkModal / SlashCompleter
│       ├── widgets.py              # [S4] HeaderBar / FooterStatus / Composer / TranscriptView 等
│       ├── messages.py             # [S4] 自定义消息（Submitted / Btw* 携带 open-cycle 代际）
│       └── app.tcss                # [S4] Textual CSS 样式
└── tests/                          # [S1~S4] 全离线单元测试（零 API 费用）
```

> **建文件纪律**：Stage 1～3 **不提前建空壳文件**（例如 `anthropic.py`、`gemini.py` 等 Stage 4 真正开发时再新增）。

---

## Stage 1：最小内核底座与跨平台工具层（起步必先完成）

> **阶段目标**：造好结实的“船体”——建起终态包骨架、`core/` 基础层与跨 Windows/Linux 的 4 个内置工具（`read_file` / `write_file` / `edit_file` / `bash`）和统一中间件。本阶段**不接任何大模型 API**，所有逻辑 100% 离线 `pytest` + `pyright` 验证通过。

### 1.1 `pyproject.toml` 与依赖分层

```toml
[project]
name = "lingagent"
version = "0.4.0"
license = "MIT"
requires-python = ">=3.12"
dependencies = [
    "httpx>=0.28",                  # 核心唯一运行依赖（Stage 2 起用，含 MockTransport）
]

[project.optional-dependencies]
tui = ["textual>=8.0,<9.0"]         # 可选 TUI：pip install lingagent[tui]；核心仍仅 httpx

[dependency-groups]
dev = ["pytest>=8.0", "pyright>=1.1", "ruff>=0.8", "rumdl>=0.4", "lingagent[tui]"]

# TUI 源码随 wheel 分发（tui/ 不再 exclude）；textual 约束单一来源于 [tui] extra，
# dev 组经 lingagent[tui] 自引用带入，uv sync --frozen 即装 textual 供 --tui 与
# tests/test_tui.py。base 安装（无 [tui]）缺 textual 时 import lingagent / CLI 正常，
# --tui 在 create_runtime 之前 exit 2 并提示 pip install lingagent[tui]。
# 下列可选运行时依赖按需再加回：
# [project.optional-dependencies]
# vertex = ["google-auth>=2,<3"]
# litellm = ["litellm>=1.60"]
```

### 1.2 核心数据类型与协议（`core/types.py` & `core/protocols.py`）

- **`core/types.py`**（零内部依赖）：
  - `MIN_TOOL_OUTPUT_MAX_CHARS = 1_000`（工具输出截断预算统一下限常量）；

  - `ToolCall(id, name, arguments, raw_arguments=None, parse_error=None)`（`parse_error` 仅作内存标记，`to_dict()` 不输出）、`ToolResult(content, is_error=False, output_file: Path | None = None)`、`ShellRunResult`；

  - `Message(role, content, tool_calls, tool_call_id, raw_extra)`，提供 `to_dict()` / `from_dict()` 1:1 映射 OpenAI Chat dict（`raw_extra` 约定含 `"_vendor"` 标签）；

  - `LLMResponse`、`Usage`（含 `cached_tokens`）、`AgentEvent`、`HookDecision`、`CompactionResult`、`AgentRunResult`（`status: RunStatus`）；

  - `Profile` 声明式配置数据类（`__post_init__` 校验 `tool_output_max_chars >= MIN_TOOL_OUTPUT_MAX_CHARS`、`max_turns >= 1`、`bash_max_timeout_s >= 1`）：

    ```python
    @dataclass
    class Profile:
        name: str  # 仅作标识/报表，core/agent.py 严禁按 name 分支
        prompt_name: str  # "assisted.md" | "freehand.md"
        enabled_tools: list[str]  # ["read_file", "write_file", "edit_file", "bash"] 或 ["bash"]
        context_strategy: str = "pass_through"  # "pass_through" | "batch_threshold"
        expose_transcript_path: bool = False  # True 时注入路径并精准放行 transcript.json 单文件写权限
        enable_status_line: bool = True  # 装配按 preset：freehand=True、assisted/btw=False
        max_turns: int = 100
        tool_output_max_chars: int = 40_000
        allow_outside_workdir: bool = False
        bash_max_timeout_s: int | None = 600  # None 表示不设单命令超时硬上限
    ```

  - **统一异常体系**（供 Stage 1～3 使用，提前定型在 `types.py`）：
    - 基类：`LingAgentError`、取消信号 `CancelledError(LingAgentError)`、协议异常基类 `ProviderError(LingAgentError)`；
    - 5 种协议异常：`RateLimitError(retry_after, message)`、`ContextOverflowError(message)`、`AuthError(message)`、`InvalidTranscriptError(message)`、`ProviderRequestError(status: int | None, retryable, message)`（无 HTTP 响应的传输/超时错误 `status=None`）。

- **`core/protocols.py`（Stage 1 协议子集）**：

  ```python
  class ToolContext(Protocol):
      # S1 子集：路径守卫以方法暴露（具体实现内部委托 PathPolicy），
      # 使 protocols.py 保持仅依赖 core/types.py，不反向引用 core/io.py 或 tools/。
      workdir: Path
      cancel: threading.Event | None
      api_key_env: str | None
      tool_output_max_chars: int

      def check_read(self, raw_path: str | Path) -> Path: ...
      def check_write(self, raw_path: str | Path) -> Path: ...
      def next_output_path(self) -> Path: ...
      # 文件指纹（issue #11 第一档新增）：读/写工具记录 (mtime_ns, size)，
      # edit_file / write_file 据此拒绝盲改被外部修改过的文件。
      def note_file_state(self, path: Path) -> None: ...
      def file_state_status(self, path: Path) -> Literal["unseen", "fresh", "stale"]: ...


  class Tool(Protocol):
      name: str
      description: str
      parameters: dict[str, Any]
      max_output_chars: int | None

      def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


  class ToolHook(Protocol):
      def before_tool(self, name: str, args: dict[str, Any], ctx: ToolContext) -> HookDecision: ...
      def after_tool(
          self, name: str, args: dict[str, Any], result: ToolResult, ctx: ToolContext
      ) -> None: ...


  class ToolDispatcher(Protocol):
      def specs(self, enabled: list[str]) -> list[dict[str, Any]]: ...
      def dispatch(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


  class ShellBackend(Protocol):
      os_name: str

      def run(
          self,
          command: str,
          *,
          cwd: Path,
          output_file: Path,
          timeout_s: int,
          cancel: threading.Event | None = None,
          redact_env_keys: set[str] | None = None,
      ) -> ShellRunResult: ...
  ```

### 1.3 跨平台原子写盘与路径/双白名单（`core/io.py`）

- **居中截断 `truncate_middle(content, max_chars, *, full_path=None)`**：保留首尾、中段替换为含真实截断字符数与完整输出路径提示的标记；标记自身计入 `max_chars` 预算，返回串绝不超预算（供 `tools/registry.py` 统一调用，S3 折叠旧工具输出亦可复用）。
- **原子写盘 `atomic_write_bytes(target: Path, data: bytes)`**（供 `write_file`、`edit_file` 与 Stage 3 `TranscriptStore` 复用）：
  1. 在 `target.parent` 同目录创建随机临时文件 `.{target.name}.{uuid4().hex[:8]}.tmp`；
  2. 若 `target` 已存在，先执行 **`shutil.copymode(target, tmp)`**，防止 Linux 覆盖脚本（如 `deploy.sh`）时洗掉 `+x` 权限；
  3. 调用 `os.replace(tmp, target)`：Windows（`os.name == "nt"`）遇杀毒软件/IDE 瞬时文件锁报 `PermissionError` 时重试最多 **3 次 × 50ms**；
  4. `finally` 中安全清理残留 `.tmp`。
- **路径归一化 `resolve_path()`**：
  - Windows 下自动将 Git Bash / MSYS2 路径 `^/([a-zA-Z])(/.*)?$`（如 `/d/project/a.py`）转为 `D:\project\a.py`；
  - 返回给模型的路径提示统一采用相对 POSIX 风格（`src/a.py`）。
- **极简读写双白名单（`PathPolicy` & `PathAccessError`）**：
  - **运行时目录物理分离不变量**：`output_dir` 与 `session_dir` 各自必须与 `workdir` 物理分离、互不重叠嵌套（即使 `allow_outside_workdir=True`）；允许 `output_dir` 作为 `session_dir` 的子目录（如 `session_dir/log/outputs`），但禁止 `output_dir` 等于/包含 `session_dir` 或与 `session_dir/.state` 重叠。`PathPolicy.from_dirs()` 入口处直接以 `ValueError` 快速失败，既防污染 `git status` / `/rewind` 快照，也免去黑名单补丁。
  - `PathPolicy.__post_init__` 对 `workdir` 与所有白名单条目统一执行 `Path.resolve()`，校验时再对目标路径执行 `Path.resolve()` 与 Python 3.12 标准库 `is_relative_to()`，两端解析后同时拦截 `../../` 与指向外部的软链接；
  - **`allowed_read_roots`**：默认 `[workdir, output_dir]` → 允许 `read_file` 查看 `log/outputs/` 截断日志，但不可改；
  - **`allowed_write_roots`**：默认 `[workdir]`；
  - **`allowed_write_files`**：当 `expose_transcript_path=True` 时**仅精准放行 `session_dir / "transcript.json"` 单文件读写**，`.state/transcript.last_good.json` 与 `session_dir` 内其余状态文件保持完全不可见（既不可读也不可写）；
  - `Profile.allow_outside_workdir=True` 时跳过访问白名单检查；
  - **边界声明**：此白名单仅是防中级模型手滑误改项目外文件的极简护栏，**不是 OS 级安全沙箱**。

### 1.4 跨平台 `ShellBackend` 与后台进程边界（`tools/shell.py` & `tools/bash.py`）

- **Linux / macOS**：`/bin/bash -lc`，`start_new_session=True`；超时/取消先 `os.killpg(pid, SIGTERM)` 并等待宽限期（默认 2 秒，`PosixShellBackend(grace_s=...)` 可覆盖，便于测试），随后无论主 bash 是否已退出都补发 `os.killpg(pid, SIGKILL)` 收割整组——进程组只要有成员存活就存在（kill(2)），忽略 TERM 的孙进程也能被收掉，空组的 `ProcessLookupError` 忽略；失控输出与 `KeyboardInterrupt` 等异常路径不走宽限直接 SIGKILL。构造期校验 bash 存在且可执行（默认 `/bin/bash`，可经 `bash_path` 显式指定），缺失即 Fail Fast。POSIX 侧有意保留登录 shell，与 Windows 的 `bash -c` 构成平台差异：桌面/GUI 启动器拉起的进程往往不继承用户终端的 PATH，登录 shell 会加载 `/etc/profile` 与用户 profile 中的 PATH 和自定义环境变量（nvm/pyenv 等版本管理器与 `~/.local/bin` 依赖这一点）。代价是 profile 中的副作用（echo 欢迎语、cd）会污染命令输出与工作目录，因此约定用户 profile 保持安静（不输出、不切换目录）；Windows 侧没有这份依赖且要避开 `-lc` 的启动损耗，两侧差异是有意取舍而非实现漂移。
- **Windows（强制要求 Git Bash，不降级 PowerShell）**：
  - 按 `LINGAGENT_BASH` 环境变量 → `git --exec-path` 反推 → 常见默认目录（如 `C:\Program Files\Git\bin\bash.exe`）依次定位真正的 Git Bash（严防撞车 WSL 的 `System32\bash.exe`）；找不到时**启动即快速失败（Fail Fast）**并打印清晰安装指引；
  - 使用 **`bash -c`**（非 `-lc`，避免 `/etc/profile` 跳回 `$HOME`、抢占 `.venv` 及 300～800ms 额外启动损耗）；注入 `MSYS_NO_PATHCONV=1`、`PYTHONUTF8=1`、`LC_ALL=C.UTF-8`，将 `Git\usr\bin` 追加至 `PATH` 末尾；
  - 使用 `CREATE_NEW_PROCESS_GROUP` 启动，超时/取消调用 `taskkill /PID {pid} /T /F` 杀整棵进程树。
- **极简防密钥泄露**：启动子进程前从拷贝的 `env` 中剔除当前 `api_key_env` 与常见 `*_API_KEY`（含 `API_KEY` 本身）。内置名单刻意保持保守：脱敏意味着子进程失去该变量，agent 执行命令需要的凭据（如 `gh` 依赖的 `GITHUB_TOKEN`）不能默认剔除。用户可经 `lingagent.toml` 的 `redact_env_keys = [...]` 追加名单（默认空，语义为内置名单之上的附加项而非替换），经 `RuntimeConfig` 传入 `BashTool`，执行时与 `ctx.api_key_env` 取并集。这与 `api_key_env` 同属运行环境偏好而非 Profile 行为模式，`Profile` 与 `ToolContext` 保持零改动；该键不设环境变量覆盖（列表用 TOML 原生数组最清晰）。
- **Headless 环境变量（双平台强制注入）**：`GIT_TERMINAL_PROMPT=0`、`GCM_INTERACTIVE=never`、`SSH_ASKPASS_REQUIRE=never`、`PAGER=cat`、`GIT_PAGER=cat`、`NO_COLOR=1`、`TERM=dumb`，覆盖用户既有值——git/凭据管理器可能绕过 `stdin=DEVNULL` 直接开 `/dev/tty` 或弹桌面认证框，ssh 可能调用 askpass 助手弹框（`SSH_ASKPASS_REQUIRE=never` 需 OpenSSH 8.4+），分页器会等待按键；注入后这类命令立即报错而非挂死到超时。
- **零 OOM 直写 + 轮询控制**：`stdin=subprocess.DEVNULL`，`stdout/stderr` 直接重定向写入 `ctx.next_output_path()`，**每 0.2s 轮询 `proc.poll()`** 检查超时与 `CancelToken`；轮询同时检查输出文件大小，超过 100 MB 判为失控输出（如 `yes`），**立即**杀进程树（不走优雅宽限，防止宽限期内继续写盘）并置 `ShellRunResult.output_limit_exceeded`（独立新标志，不复用 `cancelled`/`timed_out` 语义，避免误杀整轮循环或误导模型调大超时）；结束后仅从磁盘首尾各读最多 2 MB 并填入 `ToolResult.output_file`。返回模型的预览经过清洗（剥离 ANSI 转义、`\r` 进度条覆写折叠只留最终状态、过滤残余控制字符）；磁盘完整日志逐字节保留。
- **后台进程边界与动态工具描述（`tools/bash.py`）**：`shell.py` 不维护跨轮次后台进程管理器；`BashTool` 支持 `default_timeout_s: int = 120` 与 `max_timeout_s: int | None = 600` 构造注入（Composition Root 按 `Profile.bash_max_timeout_s` 传入，`None` 时不设硬上限但仍拦截 `< 1`），`parameters` 为实例级字典互不污染；`bash` 工具 `description` 按当前 OS 动态生成：
  - **Linux / macOS**：可按需使用 `nohup CMD > LOG 2>&1 &` 启动脱管后台任务并写日志；
  - **Windows**：明确提示避免跨轮次脱管后台进程，测试本地服务时在单条命令内完成“启动 → 探测 → 关闭”闭环（如 `trap "kill $PID 2>/dev/null" EXIT`），并诚实注明超时/取消时整树强杀、`EXIT` trap 可能来不及执行。

### 1.5 文件工具与统一中间件（`tools/fs.py` & `tools/registry.py`）

- **`tools/fs.py`**（3 个内置文件工具）：
  - **`read_file`**：按行流式读取，支持 `offset` / `limit` 分页与单次上限（默认 200 行或 256 KB），严防大文件 OOM；每行带"行号 + Tab"前缀（描述中明确提醒勿将前缀复制进 `old_text`），超过 2000 字符的单行做尾部截断并附标记，避免一行脏数据堵死整页；
  - **`write_file`**：走写白名单 + `atomic_write_bytes`；已存在的文件须先经 `read_file` 读取，且自上次读取后被外部修改（`(mtime_ns, size)` 指纹不符）时拒绝重写；
  - **`edit_file`**：嗅探前 8KB `\x00` 拒改二进制；严格 `utf-8` 解码（遇到 GBK 等非 UTF-8 拒猜编码，明确报错提示改用 `bash`）；记录原文件换行符（`\r\n` / `\n`）与 UTF-8 BOM，统一转 `\n` 做**精确唯一匹配**（`count == 1`；`replace_all=true` 时允许批量替换全部匹配），替换后还原原换行与 BOM 并原子写回；遵循 Read-Before-Edit：本会话未读过或文件在读后被外部修改时拒绝编辑并要求重读。
- **`tools/registry.py`**（`ToolRegistry.dispatch()` 统一中间件流水线 + `ToolContext`）：
  1. 查找工具 + **~25 行纯标准库极简参数校验**（必填项与基本类型 `str/int/float/bool/list/dict`，不引 `jsonschema`）；
  2. 执行 `ToolHook.before_tool()`（默认空位）；
  3. 调用 `tool.execute(args, ctx)`，捕获所有非取消异常转为错误文本还给模型（绝不崩主循环）；
  4. 执行 `ToolHook.after_tool()`；
  5. **零重复落盘 + 居中截断 + 构造期预算校验**：`ToolContext` 与显式配置 `tool.max_output_chars` 均在构造/注册期 Fail Fast 校验 `>= MIN_TOOL_OUTPUT_MAX_CHARS`（`1_000`）；运行期若 `len(result.content) > max_chars`，仅当 `result.output_file is None` 时将其落盘至 `ctx.next_output_path()`，再统一执行 `truncate_middle(content, max_chars, full_path=result.output_file)`。

### Stage 1 验收测试清单（全部离线可跑）

- [x] Windows `/d/...` 路径归一化、越界与软链接拦截、未装 Git Bash 时 Fail Fast 报错清晰；
- [x] `output_dir` 可读不可写、`expose_transcript_path=True` 时仅 `transcript.json` 单文件可写（`.state/transcript.last_good.json` 仍受保护）；
- [x] `read_file` 流式分页不 OOM；`edit_file` 保留 CRLF/BOM、拒改二进制、非 UTF-8 明确报错、非唯一匹配报错；Linux 下 `atomic_write_bytes` 保留 `+x`；
- [x] `bash` 0.2s 取消/超时杀进程树、直写超大输出不 OOM 且 `dispatch()` 不二次落盘、子进程已剔除 `*_API_KEY`、按 OS 动态生成工具描述；
- [x] `pyright` 通过，且 `core/` 无任何对 `tools/` 的反向导入。

---

## Stage 2：协议层、核心主循环与 CLI 入口（装上发动机）

> **阶段目标**：基于 Stage 1 底座，接入可拓展 `Provider` 协议层（先实现 `OpenAIChatProvider`）、纯净 `core/agent.py` 主循环与 `cli/main.py` 组装入口，接真实中级模型跑通端到端多轮读改测任务。

### 2.1 新增/补齐文件

- `core/protocols.py`（补齐冻结 `Provider`、`TraceSink`、`TranscriptStore`、`ContextStrategy` 4 个 Protocol；`context/` 与 `trace/` 具体实现仍于 Stage 3 再建）
- `providers/__init__.py`（`ProviderRegistry`）、`providers/openai_chat.py`
- `core/agent.py`（`AgentLoop`）
- `prompts/assisted.md`（通过 `importlib.resources.files("lingagent.prompts")` 加载）
- `cli/main.py`（Composition Root）

### 2.2 协议接口与异常归一化（`providers/openai_chat.py`）

```python
class Provider(Protocol):
    name: str

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        cancel: threading.Event | None = None,
        on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
    ) -> LLMResponse: ...


class TraceSink(Protocol):
    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None: ...
    def on_response(self, response: LLMResponse) -> None: ...
    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None: ...
    def on_event(self, event: AgentEvent) -> None: ...
```

- **5 种异常翻译**：`OpenAIChatProvider` 负责把所有 HTTP 状态码与厂商错误体翻译为 `RateLimitError` / `ContextOverflowError` / `AuthError` / `InvalidTranscriptError` / `ProviderRequestError`，`core/agent.py` 绝不碰原始 HTTP 错误码。
- **`raw_extra` 的 `_vendor` 隔离铁律**：序列化 HTTP 请求时，每个 Provider **仅解包与自己 `_vendor` 匹配的 `raw_extra` 字段**（如 DeepSeek 的 `reasoning_content`），不认识的字段发包时自动忽略但磁盘原样保留，避免跨厂商切换模型报 400。
- **思考强度档位（issue #54）**：`OpenAIChatProvider` / `AnthropicProvider` 接受构造参数 `thinking_effort: str = "off"`，暴露 `set_thinking_effort()` setter（下一次请求生效，非法值 `ValueError` 且不变更状态）与只读 `thinking_effort` 属性；`Provider.chat` 协议与 `core/agent.py` 零改动。off 不发送任何思考参数（请求体与旧版逐字节一致）；OpenAI 映射 `reasoning_effort`，Anthropic 映射 `thinking.budget_tokens`（low/medium/high = 4096/10240/24576）并在 provider 内部抬 `max_tokens` 保证高于 budget。配置键 `thinking_effort`（TOML / `LINGAGENT_THINKING_EFFORT` / `--effort`，默认 off），装配仅在非 off 时透传该 kwarg（第三方 provider 不受影响）；`AgentRuntime` 暴露同名只读属性与委托 setter，CLI `/effort` 查询或显式设定档位。
- **权限门禁模式（issue #60）**：`tools/approval.py` 的 `ApprovalHook` 实现既有 `ToolHook` 协议，三档 `request-review` / `auto` / `turbo`（默认 auto）：turbo 全部放行；auto 放行只读名单（`read_file`）、其余工具（含未知工具，fail-safe 视为高危）一律询问；request-review 全部询问。终端交互经中立 `confirm` 回调注入（`Approval = approve/deny/always`，`always` 按工具名记入仅内存态的会话放行集合），Hook 本身零终端 I/O；CLI 侧 `cli/approval.py` 提供单键审批（Enter 批准、Esc 拒绝、`a` 本会话放行该工具、Ctrl+C 取消 run；Windows msvcrt / POSIX termios，均标准库），非 TTY（headless）拒绝并把原因回模型、提示 `--mode turbo`。配置键 `permission_mode`（TOML / `LINGAGENT_PERMISSION_MODE` / `--mode`，默认 auto），CLI `/mode` 查询或显式设定，横幅与 `/status` 显示当前模式。`core/agent.py`、`core/protocols.py`、`tools/registry.py` 零改动；静态底线护栏在 Hook 之外、任何模式不绕过；`/btw` 只读旁路维持无 Hook 现状。
- **无环字节级追踪回调**：拼好真实 HTTP JSON 后调用 `on_wire_request(body, "messages")`，`providers/` 完全不导入 `trace/`。
- **同步 `httpx.Client.post()` 与 `CancelToken` 诚实边界**：Stage 2～3 采用同步 `httpx.Client.post()`，`CancelToken` 负责立即中断重试等待（`cancel.wait(backoff_s)`）与正在执行的 `bash` 进程树；等待远端回包的同步 HTTP 调用暂不毫秒级打断（留待 Stage 4 切流式时自然解决）。

### 2.3 纯净主循环与接入层（`core/agent.py` & `cli/main.py`）

- **`core/agent.py`（`AgentLoop`）**：
  - **只导入 `core/types.py` 与 `core/protocols.py`**，通过构造函数注入 `provider`、`tools`、`store`（Stage 2 可先用极简内存/直通实现，Stage 3 无缝换入完整 `TranscriptStore`）、`strategy`、`trace`、`on_event`；
  - 严禁判断 `profile.name`，只读正交能力字段；
  - 单 ReAct 循环：单点 `dict <-> Message` 转换 → 调 `provider.chat()`（含指数退避重试，仅捕获 5 种统一异常）→ token 统计与 `status_line` → 经 `tools.dispatch()` 逐个执行工具调用 → 全程发射 `on_event(event)`；
  - **`status_line`（freehand-only，服务模型资源自检）**：开关由装配层 `_ProfilePreset.enable_status_line` 驱动（freehand=True、assisted=False、btw=False；`Profile` 默认值 True 不改，保持公共签名向后兼容）。字段：`turn=<本次 run 内 ReAct 步数>/<max_turns>`（每条 prompt 从 1 起、随工具往返递增，**不是会话累计轮数**）、`tokens=<last_prompt>/<window>`（活跃上下文，无 window 时仅报 last_prompt）、`cum=<in>/<out>/<cached>`（`_total_usage` 会话累计 token，含压缩开销，全零时省略）、`elapsed=<run 级耗时>s`（`time.monotonic` 测量）；**不含 cost 字段**（维持 issue #31 裁决）。wire-only：仅临时附加在请求视图末条 `user`/`tool` 克隆消息末尾，绝不拼入 `system`、不落盘；
  - 暴露 `agent.compact(focus: str | None = None)` 公共方法供 CLI / 未来 UI 触发手动压缩。
- **`cli/main.py`**：唯一的 Composition Root，读取命令行与配置、按 `--profile` 组装具体插件注入 `AgentLoop`、打印人类可读事件流并支持 `/compact [focus]`、`/effort [level]`（思考强度查询/显式设定）与 `/mode [mode]`（权限模式查询/显式设定），横幅与 `/status` 显示当前思考强度与权限模式。默认入口为纯文本 REPL（`--cli` 保留为兼容旗标，与 `--tui` 互斥）；`--tui` 显式启动实验性 TUI（需可选依赖 `textual`，`pip install lingagent[tui]`），缺 textual 或非 TTY 时在 `create_runtime` 之前 exit 2（缺 textual 提示安装 `[tui]`）并留零 session/trace 残留。

### Stage 2 验收测试清单

- [x] 使用 `httpx.MockTransport` 离线测完 5 种异常归一化、退避重试、`CancelToken` 中断重试等待，以及跨厂商 `raw_extra` 不透传；
- [x] 静态检查 `core/` 零导入 `providers/` / `tools/` / `cli/`；
- [x] 验证 `ToolHook` 可拦截工具调用且不崩主循环；
- [x] 接真实中级模型跑通端到端多轮“读代码 → 改代码 → 跑测试”任务。

---

## Stage 3：双模式记忆引擎与字节级黑匣子（完整记忆与 A/B 评测）

> **阶段目标**：把 Stage 2 的内存历史升级为可热编辑、可回滚的 `transcript.json` 文件记忆引擎，落地业界标准“3 入口 + Step A/B”上下文压缩，补齐物理隔离字节级 `CallTrace` 与 `run_summary.json` 成绩单，完整跑通 `assisted` vs `freehand` 双模式对比。

### 3.1 新增/补齐文件

- `core/protocols.py`（`TranscriptStore`、`ContextStrategy` Protocol 已于 Stage 2 Step 0 冻结；本阶段重点落地 `context/` 与 `trace/` 实现）
- `context/store.py`（`TranscriptStore`）
- `context/compaction.py`（`PassThroughStrategy` + `BatchThresholdStrategy`）
- `trace/calltrace.py`（`CallTrace`）、`trace/summary.py`（`RunSummary`）
- `prompts/freehand.md`（~200 词极简环境说明）

### 3.2 `TranscriptStore`：热编辑、回滚与孤儿修补（`context/store.py`）

```python
class TranscriptStore(Protocol):
    def load(self) -> list[dict[str, Any]]: ...
    def repair_orphans(self) -> int: ...  # 崩溃续跑修补孤儿 tool_call
    def sync_external_edits(self) -> bool: ...  # 检测热编辑、合并 tail、挂 edited_pending
    def append(self, items: list[dict[str, Any]]) -> None: ...
    def commit_good(self) -> None: ...  # API 成功后刷入 .state/transcript.last_good.json
    def rollback_to_last_good(self) -> bool: ...  # InvalidTranscriptError 时回滚
    def apply_replacement(self, new_items: list[dict[str, Any]]) -> None: ...
```

- **统一权威格式**：磁盘 `transcript.json` 直接存标准 OpenAI Chat 消息数组 `{"items": [...]}`，写盘统一走 `core/io.py` 的 `atomic_write_bytes`。
- **热编辑 + `tail` 合并 + 两级回滚**：维护 `saved_sha` 与 `saved_len`；每轮调用前与工具执行后检查 SHA256，检测到外部修改即保留本轮内存增量 `tail = items[saved_len:]` 合并，并挂 `edited_pending = True`；仅当 `Provider.chat()` 成功后刷新 `.state/transcript.last_good.json`；若抛 `InvalidTranscriptError` 且 `edited_pending == True`，自动回滚到 `last_good` 并把报错反馈给模型继续执行。
- **崩溃孤儿修补**：启动续跑前扫描 `items`，若存在只有 `assistant(tool_calls)` 却缺少对应 `tool(tool_call_id)` 的半截记录，自动补一条 `[Interrupted before tool finished]`，避免发 API 直接 400。

### 3.3 上下文压缩：业界标准“3 入口 + Step A/B”（`context/compaction.py`）

```python
class ContextStrategy(Protocol):
    name: str

    def maybe_compact(
        self,
        items: list[dict[str, Any]],  # 全程与 TranscriptStore 统一使用 OpenAI Chat dict 列表
        *,
        context_tokens: int,
        context_window: int | None,
        provider: Provider,
        force: bool = False,
        focus: str | None = None,  # 手动 /compact [focus] 时传入聚焦提示
    ) -> CompactionResult | None: ...
```

- **`freehand` Profile → `PassThroughStrategy`**：关闭自动压缩，完全由前沿模型结合 `status_line` 自主热改 `transcript.json`；但**保留用户手动 `/compact [focus]` 权力**。
- **`assisted` Profile → `BatchThresholdStrategy`**：
  1. **3 入口合一**：
     - **自动阈值触发**：当 `context_tokens >= context_window - reserve_tokens`（或 `trigger_ratio` 如 80%）时触发；低于阈值**一字不动，100% 吃满 Prompt Cache**；
     - **手动触发**：用户随时执行 `/compact [focus]` 调用 `agent.compact(focus=...)`；
     - **超限兜底触发**：API 返回 `ContextOverflowError` 时，`AgentLoop` 自动强制触发一次压缩并重试。
  2. **阈值内两级压缩流水线（严格对齐安全 Turn 边界，绝不拆散 `tool_call`/`tool_result`）**：
     - **Step A（旧工具输出折叠 / Micro-compaction）**：仅在撞线/超限时触发（**绝不每轮执行**）。保留尾部 `keep_recent_tokens`（默认 20k tokens）原样不动，将更早轮次的超长 `tool` 返回原地折叠为一行占位符（附 `log/outputs/` 完整路径）。**若折叠后水位已降回安全线（如 ≤ 55%）且非手动强制摘要，直接收工，省掉 LLM 摘要调用！**
     - **Step B（保留近期原文 + 滚动结构化 `<summary>`）**：若 Step A 后仍超线或用户手动 `/compact [focus]`，保留尾部 `keep_recent_tokens` 原样消息，将前半段（+ 已有的 `<previous-summary>`）交给模型按固定 6 段模板（`Goal` / `Constraints` / `Progress [Done/In Progress/Blocked]` / `Key Decisions` / `Next Steps` / `Exact Paths & Errors`）滚动更新 `<summary>`。
  3. **防与热编辑冲突 + 归档**：压缩前先查磁盘 SHA（若检测到并发热编辑，热编辑优先、放弃本次自动压缩）；旧历史归档到 `log/outputs/compaction-XXXX.json`，再经 `TranscriptStore.apply_replacement()` 原子落盘并刷新 `saved_sha`/`saved_len`，同时记 `CallTrace.edit()` 与 `context_compacted` 事件。

### 3.4 物理隔离黑匣子与实验成绩单（`trace/`）

- **`trace/calltrace.py`**：默认存放在物理隔离于 `workdir` 与 `session_dir` 之外的 `~/.lingagent/traces/<session_id>/`（支持 `--trace-dir` 显式覆盖），避免模型读取自己删掉的上下文；采用内容寻址 `blobs.jsonl` + 前缀增量 `requests.jsonl`，通过 `on_wire_request` 100% 字节级无损记录真实 HTTP 请求、响应与每次上下文编辑 Diff。
- **`trace/summary.py`**：运行结束自动输出 `run_summary.json`（记录 `profile`、`provider`、`model`、`os`、`status`、`turns`、`tool_calls`、`tool_errors`、`transcript_edits`、`compactions`、`tokens`、`cache_hit_ratio`、`elapsed_s`），方便跨模型与双模式拉表对比。

### Stage 3 验收测试清单

- [x] 模型热改 `transcript.json` 保留本轮 `tail`、写坏自动回滚 `last_good`、崩溃孤儿 `tool_call` 自动补齐；
- [x] 自动阈值优先走 Step A 折叠（降回安全线即省去 LLM 摘要）；仍超线或手动 `/compact [focus]` 走 Step B 滚动摘要；`ContextOverflowError` 自动强制压缩重试；全程绝不拆散 `tool_call`/`tool_result` 配对；并发热编辑优先；
- [x] `CallTrace` 能从 `blobs.jsonl` + `requests.jsonl` 字节级无损还原真实 HTTP body；
- [x] 用同一任务跑通 `assisted` vs `freehand` 双模式并生成结构化 `run_summary.json`。

---

## Stage 4：生态拓展与流式体验（按需开启）

> **阶段目标与架构验收铁律**：横向扩展协议、流式交互、工具与 UI 界面，**全过程 `core/` 保持零破坏性改动**。

1. **横向扩展协议（`providers/`）**：按需新增 `anthropic.py`、`gemini.py`，或借助可选依赖组新增 `vertex.py`（`google-auth`）、`litellm.py`（`litellm`）；可选插件采用懒导入，缺包时提示 `pip install "lingagent[<extra>]"`。
2. **流式输出与毫秒级 HTTP 中断**：在 `core/types.py` 与 `core/protocols.py` 扩展向后兼容的 `StreamDelta` 与 `Provider.chat(..., on_delta=...)` 可选回调；将底层从 `httpx.Client.post()` 切换为 `httpx.Client.stream()`，每读一个 SSE event 检查 `CancelToken` 并关闭底层连接。`AgentLoop` 通过 `acceptingUpdates` 局部闸门将有效增量经 `on_event("llm_delta", ...)` 推送给接入层（不写入 `CallTrace`），对外签名保持向后兼容。
3. **工具与钩子插件（`tools/`）**：横向插拔 `grep` / CLI 化 MCP 工具，或挂接 `ToolHook` 实现高危命令人工审批、影子 Git 撤销点。
4. **薄组装工厂与新接入层（与 `cli/` 平级）**：抽取零终端 I/O 的共享薄组装模块 `runtime.py`（经 `src/lingagent/__init__.py` 导出），并在 `context/` 提供与 `ProviderRegistry` 对称的 `ContextStrategyRegistry`（保持 `Profile.context_strategy: str` 支持策略插拔）；让 `cli/` 与新增的 `tui/`（可选 `tui` 依赖组）或 `web/`（SSE）共享装配逻辑，内核 `core/` 零重写。
