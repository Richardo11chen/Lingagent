# Stage 1 实现细则

> **文档定位**：[../ARCHITECTURE.md](../ARCHITECTURE.md) 是项目的**唯一架构契约**；本文档仅记录 Stage 1（`core/` 与 `tools/`）已拍板的工程与行为细则，后续阶段备忘请参见 [Stage 2 细则](stage2-implementation-spec.md)、[Stage 3 细则](stage3-implementation-spec.md) 与 [Stage 4 细则](stage4-implementation-spec.md)。

---

## 1. 工程管理与协作约定

- **依赖与虚拟环境**：使用 `uv` 管理本地开发环境（`pyproject.toml` 采用 `hatchling` 构建后端，同时兼容标准 `pip` 安装）。
- **跨平台编码与换行**：仓库根目录配置 `.gitattributes`（源码统一 UTF-8 无 BOM + LF 换行，`.bat/.cmd/.ps1` 保持 CRLF），避免 Windows / Linux 双人协作产生整文件换行抖动。

---

## 2. 稳定内核细则（`core/`）

### 2.1 `core/types.py`

- **异常继承层次**：
  - 统一基类 `LingAgentError(Exception)`；
  - 取消信号异常 `CancelledError(LingAgentError)`（供 `CancelToken` 中断传播，`ToolRegistry.dispatch()` 严禁吞掉）；
  - 协议异常基类 `ProviderError(LingAgentError)`，5 种协议异常（`RateLimitError`、`ContextOverflowError`、`AuthError`、`InvalidTranscriptError`、`ProviderRequestError`）均继承自 `ProviderError`；其中 `ProviderRequestError.status` 为 `int | None`（超时/断连等无 HTTP 响应的传输错误传 `None`）。

- **`ToolCall` 结构与序列化**：

  ```python
  @dataclass
  class ToolCall:
      id: str
      name: str
      arguments: dict[str, Any]
      raw_arguments: str | None = None
      parse_error: str | None = None  # 仅内存标记，to_dict() 不输出
  ```

  - `raw_arguments` 保留模型原始参数字符串；`parse_error` 仅用于内存错误标记，`to_dict()` 必须严格输出标准 OpenAI Chat `tool_calls` 字典，绝不泄露 `parse_error`。

- **`Message.from_dict()` 严格反序列化**：
  - 显式校验 `role` 必须属于 `{"system", "user", "assistant", "tool"}`、`content` 必须为 `str | None`（禁止静默 `str()` 强转）、`tool_call_id` 为 `str | None`，非法时统一抛 `ValueError`；
  - `tool_calls: []` 归一化为 `None`，保证 `Message.from_dict(msg.to_dict()) == msg` 且不向外发送空 `tool_calls` 数组。

- **`Usage` 预留字段**：包含 `cached_tokens: int = 0`，用于 Stage 3 `run_summary.json` 计算 `cache_hit_ratio`。

### 2.2 `core/io.py`

- **`PathPolicy` 纯白名单与物理分离不变量**：
  - **物理分离前置校验（Fail Fast）**：`PathPolicy.from_dirs()` 要求 `output_dir`、`session_dir` 各自与 `workdir` 互不重叠、互不嵌套（`_overlaps(a, b)`）；允许 `output_dir` 作为 `session_dir` 的子目录（如 `session_dir/log/outputs`），但禁止 `output_dir` 等于/包含 `session_dir` 或与 `session_dir/.state` 重叠，且 `expose_transcript_path=True` 必须传入 `session_dir`。违反时一律直接抛 `ValueError`（即使 `allow_outside_workdir=True` 亦强制校验），从根源上避免黑名单补丁并防止污染 `git status` 与 Stage 4 `/rewind` 快照；
  - **5 字段纯白名单 + 两端解析**：`PathPolicy` 仅保留 `workdir`、`allowed_read_roots`、`allowed_write_roots`、`allowed_write_files`、`allow_outside_workdir` 5 个字段，`__post_init__` 对 `workdir` 与 3 个白名单字段统一执行 `resolve()`；
  - **单文件读写精准放行**：`expose_transcript_path=True` 时仅将 `session_dir / "transcript.json"` 放入 `allowed_write_files`，`check_read()` 与 `check_write()` 均放行 `allowed_write_files`，而不再将整个 `session_dir` 加入 `allowed_read_roots`——模型仅对 `transcript.json` 单文件可读写、对 `output_dir` 只读、对 `session_dir/.state/` 完全不可见；
  - *Stage 4 `/btw` 只读支持*：直接构造 `PathPolicy(workdir=..., allowed_read_roots=(workdir,), allowed_write_roots=())` 即可零黑名单完全禁止写入。

### 2.3 ToolContext 协议与 truncate_middle 的补充约定

本节记录 2026-12-13 开工工具层之前对内核做的两处补充，以及当时讨论清楚的理由。

- **把 `ctx: Any` 收紧为 `ctx: ToolContext`**：最初三处上下文参数写作 `Any`，是担心 core 引用 tools 里的具体类会破坏依赖方向。后来确认可以用项目已有的模式解决：在 `core/protocols.py` 里定义只含 Stage 1 所需成员的 `ToolContext` Protocol，具体 dataclass 仍放在 `tools/registry.py`，靠结构化类型自动满足协议——这和 `Tool`、`ShellBackend` 完全同构，依赖方向没有变化。收紧之后，工具层对 ctx 的每次访问都能被 pyright 检查。由于 Protocol 参数是逆变的，实现方即使继续接受 `Any` 也依然兼容，因此这是一次只收紧、不破坏的修改。
- **协议里不直接放 `policy: PathPolicy` 属性**：`PathPolicy` 定义在 `core/io.py`，而边界测试要求 `protocols.py` 只依赖 `core/types.py`。所以协议改为暴露 `check_read()` / `check_write()` 两个方法，具体实现内部再委托给 PathPolicy，原有边界保持不变。
- **`truncate_middle` 放在 `core/io.py`**：它本质上是"保留首尾、中段换标记"的纯文本变换，和原子写盘一样属于通用 IO 工具。放在内核里，Stage 3 折叠旧工具输出时可以直接复用，不必跨扩展包引用。标记会写明真实截掉的字符数与完整输出路径，且标记本身计入 `max_chars` 预算，保证返回结果不超限。
- **取消信号在 Stage 1 直接用 `threading.Event`**：`ShellBackend` 的签名已经如此；包一层 CancelToken 类等 Stage 2 需要重试等待语义时再做，避免提前造抽象。
- **文件指纹方法（2026-12-14，issue #11 第一档）**：`ToolContext` 新增 `note_file_state()` 与 `file_state_status()`，把每个已读/已写文件的 `(mtime_ns, size)` 记录在实例上，供 `edit_file` / `write_file` 发现外部修改。状态挂在 ToolContext 实例而非模块级，遵守无全局可变状态的约定，同进程多会话天然隔离。字典 key 在内部统一 `resolve(strict=False)`，避免相对路径或未解析 symlink 造成 key miss。core 的同名 Protocol 同步扩展这两个方法。指纹方案是一次权衡：`mtime_ns + size` 零读取成本，能抓住绝大多数外部改写，但理论上无法察觉同一时间戳内发生的等长改写；接受这一残余风险，不引入内容哈希。测试中等长覆写场景用 `os.utime` 显式推进 mtime_ns，避免依赖系统时钟粒度（Linux coarse timer 1~4ms、NTFS 约 15.6ms）造成偶发假失败。
- **目录默认值由接入层决定**：`log/outputs/`、`.state/` 这些默认路径属于组装时的决策，留给 Stage 2 的 `cli/main.py`。工具层只消费 ToolContext 传入的路径，测试也因此可以用 tmp_path 自由构造。

---

## 3. 内置工具实现细则（`tools/fs.py` & `tools/bash.py`）

### 3.1 `read_file`

- **参数与预算**：`path: str`、`offset: int = 1`（1-based 起始行）、`limit: int = 200`（单次上限 `200` 行或 `256 KB`）。
- **二进制拦截**：打开读取前先嗅探前 `8 KB` 是否包含 `\x00`，若包含则明确报错拒读。
- **流式窗口采样（防 OOM）**：
  - 逐行流式遍历文件，仅将落在 `[offset, offset + limit)` 且未超出 `256 KB` 预算的行存入结果列表；
  - 遍历循环中检查 `ctx.cancel`（若取消则及时中止）。
  - **大文件禁止全扫描计数**：遇到大文件（如数百 MB 日志）时，**不要**为了统计“文件共 Z 行”而把窗口后面的内容全扫完——只需在窗口结束后**多窥探 1 行**判断 `has_more`（或仅在文件大小 `<= 5 MB` 时才统计总行数），避免读 1 GB 日志的前 200 行却扫完整文件。
  - **实现时的选择（2026-12-13）**：最终实现完全不做全文件扫描，连"≤5MB 就统计总行数"的分支也没有保留。窗口自然读到文件末尾时，最后访问的行号就是总行数，直接报告 `of Z (end of file)`；窗口没读完时只给续读提示，不报总数。这样无论文件多大，都只多窥一行。
- **可行动截断与异常提示**：
  - 正常截断：`[Showing lines X-Y (more lines available). Pass offset=Y+1 to continue reading.]`
  - **行号前缀（2026-12-14，issue #11 第一档）**：每行以 `行号\t内容` 输出，方便模型计算续读 `offset` 与定位报错行号；`read_file` 的描述中明确提醒不要把这些前缀复制进 `edit_file` 的 `old_text`。预算按渲染后的字节（含前缀）计算，返回页仍不超过 256 KB。
  - **单行超长截断（2026-12-14，issue #11 第一档）**：原"首行超预算即拒读"的分支（吸收自 Pi `firstLineExceedsLimit`）已移除——单行超过 2000 字符（minified JS / 内嵌 base64）时只对该行做尾部截断并附标记，报出整行真实字符数并提示用 `bash` 查看完整行，其余行照常读取，一行脏数据不再堵死整页。截断后单行渲染长度远小于 256 KB 预算，原拒读分支在实践中不可能再触发。
  - **空窗口与已读标记（2026-12-14，PR #16 review）**：`offset` 越界返回空窗口时，只有空文件（一行都未遍历到）才记录"已读"指纹；非空文件传越界 `offset` 时模型一行未看，不得标为已读，后续编辑仍要求先真正读取。
- **刻意不引入**：多模态图片缩放读取（依赖额外图片库，当前核心仅 `httpx` + 文本消息，留到 Stage 4 多模态再按需引入）。

### 3.2 `write_file`

- **极简 Schema**：仅 `path: str`、`content: str`（在 `prompts/assisted.md` 中约定仅用于新建文件或整文件重写）。
- **自动建父目录**：经 `PathPolicy.check_write()` 校验通过后，自动执行 `target.parent.mkdir(parents=True, exist_ok=True)`，省去额外一轮 `bash mkdir -p`。
- **原子落盘 + 精简返回**：统一调用 `core/io.py` 的 `atomic_write_bytes()`（保留既有文件权限 + Windows 瞬时文件锁重试），返回精简摘要：`Wrote {n} bytes to {rel_posix_path}`。
- **先读后写与过期读拒绝（2026-12-14，issue #11 第一档）**：已存在的文件必须先在本会话经 `read_file` 读取才允许整文件重写；若文件的 `(mtime_ns, size)` 指纹与最近一次读/写记录不符（说明 `bash` 或外部进程改写过），拒绝重写并要求重读。新建文件不受影响。写入成功后会刷新指纹，因此紧接着的 `edit_file` 无需重读。

### 3.3 `edit_file`

- **参数名**：`path: str`、`old_text: str`、`new_text: str`、`replace_all: bool = False`（2026-12-14，issue #11 第一档新增；为 `true` 时替换全部匹配，默认仍严格要求唯一匹配）。
- **格式保真流水线**：
  1. 走 `PathPolicy.check_write()` 校验；
  2. 嗅探前 `8 KB` 是否含 `\x00`，是则拒改二进制；
  3. 剥离并保存 UTF-8 BOM（`\xef\xbb\xbf`）；
  4. 严格 `utf-8` 解码（遇到 GBK 等非 UTF-8 编码拒绝猜测，明确报错提示改用 `bash` 处理）；
  5. 记录原文件主换行符（`\r\n` / `\n`），统一转为 `\n` 做**精确唯一匹配**（`count == 1`；`replace_all=true` 时替换全部 `count >= 1` 的匹配）；
  6. 还原原换行符与 BOM 后通过 `atomic_write_bytes()` 原子写回。
- **Read-Before-Edit 与过期读拒绝（2026-12-14，issue #11 第一档）**：编辑前检查 `ToolContext` 的文件指纹——本会话从未读过该文件时拒绝编辑并提示先 `read_file`；读后文件被 `bash` 或外部进程改写（指纹不符）时同样拒绝并要求重读。这防住了"模型自己的 bash 工具改完文件后，模型拿旧内容盲改覆盖"的左手打右手场景。守卫放在二进制/编码检查之后，因此二进制与非 UTF-8 文件仍优先报出各自的明确错误。编辑成功后刷新指纹，连续编辑无需重读。
- **No-op 保护**：`old_text` 为空时直接报错；相同性比较在 CRLF 归一化**之后**进行（`old_n == new_n`），防止对 CRLF 文件传 `old_text="a\r\nb"`、`new_text="a\nb"` 这类伪改动绕过检查、写回相同内容。
- **目录拦截**：`write_file` 与 `edit_file` 和 `read_file` 一致，显式拦截 `target.is_dir()` 并返回清晰错误文本（也避免 Windows 上对目录做原子替换时白重试 3×50ms）。
- **相似行提示门槛**：反向包含（文件行 strip 后是 old_text 首行的子串）仅对长度 ≥4 的行生效，防止 `)`、`}`、`x` 等短行被误报为最近相似行。
- **精简成功反馈**：仅返回成功替换的起止行号与变更行数摘要，不把整文件内容吐回上下文。
- **分场景精准自愈报错（克制点：仅 1～2 句结构化短文本，不写长篇大论）**：

| 失败场景 | 返回给模型的自愈提示 |
|---|---|
| 未找到（`count == 0`） | 告知未找到精确匹配，提示先 `read_file` 核对最新内容；若将 `old_text` 首行做 `strip()` 后能在文件中定位到相近行号，顺手附一句 `Nearest line with similar content: line {N} (check indentation/whitespace)`，引导局部 `read_file(offset=..., limit=...)`。 |
| 匹配多处（`count > 1` 且未开 `replace_all`） | 报出匹配次数与具体行号列表（如 `Found 3 matches at lines 18, 64, 102`），提示补充更多前后上下文行使其唯一，或传 `replace_all=true` 批量替换。 |
| 本会话未读过目标文件 | 提示先用 `read_file` 查看当前内容，再发起编辑。 |
| 读后文件被外部修改（指纹不符） | 提示文件已变化，要求重新 `read_file` 刷新后再编辑/重写。 |
| 无实际改动 / 空目标 | 明确报 `old_text must be non-empty` 或 `new_text is identical to old_text (no change)`。 |
| 二进制 / 非 UTF-8 | 明确报检测到二进制或非 UTF-8 编码，不猜测编码，提示改用 `bash` 处理。 |
| 批量 `edits[]` 区间重叠（若后续扩展批量编辑） | 明确指出是 `edits[i]` 与 `edits[j]` 区间重叠，提示合并为一个 edit。 |

### 3.4 `bash`

- **参数与超时**：`command: str`、可选 `timeout_s: int`（默认 `120` 秒，允许上限 `600` 秒）。
- **克制的退出码语义**：只要 `exit_code != 0`，统一追加 `Command exited with code {exit_code}` 并标记 `is_error=True`，**绝不对 `grep` 返回 1 等做启发式特判**。
- **整棵进程树清理**：
  - Windows：`CREATE_NEW_PROCESS_GROUP` 启动，超时或取消时调用 `taskkill /PID {pid} /T /F` 杀整棵进程树；
  - POSIX：`start_new_session=True` 启动，超时或取消时先 `os.killpg(pid, SIGTERM)` 等待宽限期再补发 `SIGKILL` 收割整组（详见下方第二批加固）；
  - 统一每 `0.2s` 轮询 `proc.poll()` 检查超时与 `CancelToken`。
- **直写落盘零 OOM + 居中截断**：子进程 `stdin=DEVNULL`，`stdout/stderr` 直接重定向写入 `ctx.next_output_path()`，结束后仅从磁盘读取首尾各最多 `2 MB` 并填入 `ToolResult.output_file`，再由 `ToolRegistry.dispatch()` 统一做 `truncate_middle()` 且不再二次落盘。
- **动态描述与密钥脱敏**：按当前 OS 动态生成工具 `description`（含后台进程边界约束）；启动子进程前剔除 `api_key_env` 与常见 `*_API_KEY`，用户可经 TOML `redact_env_keys` 追加名单（见下方第二批加固）；Windows 强制定位真实 Git Bash 并使用 `bash -c`（禁用 `-lc` 且防止命中 WSL `System32\bash.exe`）。
- **ShellBackend 的实现说明（2026-12-13）**：
  - `os_name` 取值为 `"windows"` 或 `"posix"`。找不到可用 shell 时抛出 `ShellBackendError`（继承 `LingAgentError`），在组装阶段就快速失败并附上安装指引；`LINGAGENT_BASH` 指向不存在的文件或 WSL bash 时同样立即报错。
  - 平台分支统一用 `os.name == "nt"` 判断，而不是传布尔参数：pyright 只识别这种平台守卫，否则双平台 CI 会对平台限定 API（如 `CREATE_NEW_PROCESS_GROUP`、`os.killpg`）报错。
  - 进入 `run()` 时如果取消信号已经置位，就不启动进程，直接返回 `cancelled=True, exit_code=None`。
  - 输出预览：文件不超过 4MB 时全部读入；否则只读首尾各 2MB，中间插入 `[... middle bytes omitted ...]` 标记，解码使用 `errors="replace"`。
  - 密钥脱敏覆盖三类变量：后缀为 `*_API_KEY` 的（不区分大小写）、名为 `API_KEY` 的，以及 `redact_env_keys` 中列出的。Windows 会把环境变量键统一为大写，因此在 Windows 上名单按大写比对，避免小写变量名漏脱敏；POSIX 键名区分大小写，只做精确比对。
- **第一批加固（2026-12-14，issue #12）**：
  - 双平台注入 headless 环境变量并强制覆盖用户值：`GIT_TERMINAL_PROMPT=0`、`GCM_INTERACTIVE=never`、`PAGER=cat`、`GIT_PAGER=cat`、`NO_COLOR=1`、`TERM=dumb`。原因是 git/ssh/凭据管理器会绕过 `stdin=DEVNULL` 直接开 `/dev/tty` 或弹桌面认证框，分页器会等待按键；注入后这类命令立即报错而不是挂死到超时，模型可以自愈。
  - 预览清洗只作用于返回模型的文本：剥离 ANSI 转义序列（CSI / OSC / 双字符转义），被 `\r` 进度条覆写的行只保留最后一个非空片段，过滤残余 C0 控制字符与 DEL（保留 `\n` 和 `\t`）。磁盘上的完整日志逐字节保留，保证无损追踪。
  - `PosixShellBackend` 在构造期校验 bash 存在且可执行（默认 `/bin/bash`，新增可选 `bash_path` 参数供显式指定，如 Alpine 的 `/usr/bin/bash`），缺失抛 `ShellBackendError` 并附安装指引，不再拖到首次执行才报 `FileNotFoundError`。`-lc` 登录 shell 形态保持不变：POSIX 侧依赖登录 shell 加载用户 PATH 与自定义环境变量（桌面/GUI 启动场景不继承终端 PATH，nvm/pyenv 等依赖它），代价是 profile 副作用可能污染输出与工作目录，因此约定用户 profile 保持安静；与 Windows `bash -c` 的差异是有意取舍（第二批对齐结论，见 issue #12）。
- **Review 修复与磁盘上限（2026-12-14，PR #17）**：
  - ANSI 正则按 ECMA-48 收紧：CSI 参数字节集扩为 `0x30–0x3F`（覆盖真彩色冒号写法 `38:2::r:g:b` 与私有前缀 `<=>`），Fe 双字符转义类明确排除 `[`（CSI）与 `]`（OSC），并覆盖字符集切换序列（如 `ESC ( B`）。
  - headless 名单补充 `SSH_ASKPASS_REQUIRE=never`（OpenSSH 8.4+），堵住 ssh 调 askpass 助手弹框的路径；注释措辞相应收敛。
  - **磁盘写上限**：轮询循环每 tick 检查输出文件大小，超过 100 MB（模块常量 `_MAX_OUTPUT_BYTES`）即杀进程树并置 `ShellRunResult.output_limit_exceeded`。这是独立新标志而非复用现有字段：复用 `cancelled` 会被 BashTool 转为 `CancelledError` 误杀整轮循环，复用 `timed_out` 会误导模型调大超时重试再写爆。`BashTool` 对该标志返回专门的自愈错误（报出已写字节数，建议管道接 head/tail 收窄输出）。检查优先级：取消 > 磁盘超限 > 超时。
  - **轮询查大小用 `os.fstat(out.fileno()).st_size`（第二轮 review）**：对已打开的写入句柄做 fstat，在 Windows NTFS 上获取正在写入文件的实时大小更可靠，省去每 0.2 秒一次的路径解析，输出文件被意外移走时也不会抛 `FileNotFoundError`。
- **第二批加固（2026-12-16，issue #12）**：
  - **POSIX 优雅终止**：超时/取消时先 `os.killpg(pid, SIGTERM)`，让被杀进程有机会执行收尾清理（`EXIT` trap、锁文件释放），等待宽限期（模块常量 `_KILL_GRACE_S = 2.0` 秒，`PosixShellBackend(grace_s=...)` 构造参数可覆盖，单测用短宽限秒过）后，无论主 bash 是否已退出都补发一次 `os.killpg(pid, SIGKILL)` 兜底收割。补发是必要的：进程组只要有成员存活就存在（kill(2)，POSIX.1-2024），忽略 `SIGTERM` 的孙进程在主 bash 先退出后仍留在组内；空组抛出的 `ProcessLookupError` 忽略。Windows 维持 `taskkill /T /F` 直杀（console 进程收不到不带 `/F` 的 taskkill，CTRL_BREAK 方案需实测后再评估），并在 bash 工具描述中诚实注明强杀时 `EXIT` trap 可能来不及执行。
  - **失控输出不走宽限**：`output_limit_exceeded` 触发时直接 `SIGKILL`——宽限期内失控进程会继续狂写磁盘，与防写爆的初衷矛盾；仅 `timed_out`/`cancelled` 走优雅宽限。`KeyboardInterrupt` 等异常路径同样直杀：被打断的清理流程不应再等待宽限，杀完整组后异常照旧向上穿透。
  - **脱敏名单可配置（内置保持保守）**：内置名单不变（`api_key_env` + `*_API_KEY` + `API_KEY`），因为脱敏意味着子进程失去该变量，把 `GITHUB_TOKEN`/`GH_TOKEN` 这类 agent 执行 `gh` 等命令需要的凭据塞进默认名单会直接弄坏这些命令。用户可经 `lingagent.toml` 的 `redact_env_keys = [...]` 追加（默认空，语义为内置之上的附加项而非替换）：校验为非空字符串列表（非 list、元素非 str、空白串均拒），经 `RuntimeConfig.redact_env_keys: tuple[str, ...]` 传入 `BashTool`，执行时与 `ctx.api_key_env` 取并集传给 `ShellBackend.run()`。这与 `api_key_env` 同属运行环境偏好而非 Profile 行为模式，`Profile`/`ToolContext` 零改动；不设环境变量覆盖（列表用 TOML 原生数组最清晰，且与现有仅 5 个模型连接 env 的范围保持一致）。
- **Review 修复补记（2026-12-13，PR #3）**：
  - 轮询期间若发生 `KeyboardInterrupt` 等异常，先杀进程树再向上抛出，不允许子进程泄漏；taskkill 带 5 秒超时，失败降级 `proc.kill()`；杀树后的 `wait()` 也有 5 秒上限，超时再补一次 kill。
  - `bash_path=` 显式传入时同样做 `is_file()` 与 WSL 校验；bash.exe 可能位于 `<root>/bin` 或 `<root>/usr/bin`，`usr/bin` 按实际位置推导，避免拼出 `usr/usr/bin`。
  - `LOCALAPPDATA` 为空时不再拼出相对路径候选。

---

## 4. 统一中间件与参数校验细则（`tools/registry.py`）

- **纯标准库极简参数校验**（不引入 `jsonschema`）：
  1. 校验必填项是否缺失；
  2. 校验基础类型（`str` / `int` / `float` / `bool` / `list` / `dict`），注意在校验 `int` / `float` 时**显式排除 `bool`**（因为 Python 中 `isinstance(True, int)` 为 `True`）；
  3. **严格拒绝未声明的多余参数**：收到 Schema 未定义的参数名时直接报错拒绝，防止中级模型编造参数名时静默失效。
- **异常与钩子边界**：
  - `ToolHook`（`before_tool` / `after_tool`）已覆盖生命周期拦截需求，不额外引入类似 Pi 的 `spawnHook`。
  - `dispatch()` 捕获所有非取消异常转为错误文本还给模型；`CancelledError` 与 `KeyboardInterrupt` 必须正常向上传播。
- **实现补充说明（2026-12-13）**：
  - `ToolContext` 是具体的 dataclass，字段为 `workdir`、`policy`、`output_dir`、`cancel`、`api_key_env`、`tool_output_max_chars`，结构化满足 core 的同名 Protocol；`check_read` / `check_write` 委托给 PathPolicy。输出文件计数器挂在实例上（遵守"无模块级可变状态"约定），`next_output_path()` 按 `output-0001.log` 递增命名，并顺手创建输出目录。
  - `dispatch()` 入口先检查取消信号，已置位就直接抛 `CancelledError`。未知工具、参数校验失败、钩子拒绝都返回错误文本，让模型自行纠正；其中被钩子拒绝的调用不会再走 `after_tool`。
  - `specs()` 遇到 enabled 列表里不存在的工具名会抛 `ValueError`：这是组装期的配置错误，应当尽早暴露，与运行期"错误转文本"区分开。注册重复工具名同样抛 `ValueError`。
  - 截断预算优先取 `tool.max_output_chars`，未设置时用 `ctx.tool_output_max_chars`；预算小于等于 0 时不做任何截断与落盘。截断返回**新的 ToolResult**，钩子持有的原始对象不被改写。
