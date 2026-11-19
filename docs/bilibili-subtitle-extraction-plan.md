# B 站视频字幕提取与语音转写：MVP 能力及技术方案

> 状态：MVP 代码已实现并通过本地自动化验证；真实 B 站只读探测及“音轨下载 → FFmpeg 转码 → faster-whisper 转写 → SRT/JSON”完整闭环均已实测通过。

## 1. 能力定义

面向需要在本地处理 B 站视频的用户：输入一个有权限访问的视频 URL 或 BV 号，工具按分 P 输出带时间轴的 SRT 和结构化 JSON。已有可用字幕时直接提取；没有可用字幕时，自动下载音轨并通过本地 ASR 生成字幕。

### 1.1 固定产品规则

1. 来源优先级：**人工/UP 主字幕 → 平台自动字幕 → 本地 ASR**。
2. 有可用字幕时，不下载音轨、不加载模型、不执行 ASR。
3. “下载失败”不等于“没有字幕”，网络错误不能静默触发昂贵的 ASR。
4. 所有分 P 独立处理、独立计时、独立输出，不能互相覆盖。
5. 内部时间统一使用整数毫秒；所有分段必须为非空文本且 `end_ms > start_ms`。
6. 输出必须能追溯来源；ASR 结果还要记录模型、设备和参数。
7. 不绕过登录、会员、付费、地区或 DRM 限制，不记录或提交 Cookie。
8. 失败时不留下看似成功的半成品字幕。

### 1.2 MVP 范围

- 支持标准 B 站视频 URL、BV 号、`?p=N` 和显式全分 P 处理。
- 提供元数据/字幕轨查看命令、提取命令和 JSON 文字稿聚合命令。
- 支持人工字幕、平台自动字幕、本地 ASR 三种来源。
- 默认输出 SRT、转写 JSON、运行清单 JSON。
- 支持中文优先及显式语言选择。
- 支持失败重试、逐分 P 错误隔离、Ctrl-C 取消和临时文件清理。
- 探测视频总分 P 数，使用 `progress.json` 记录每 P 阶段、结果、尝试次数和错误，支持断点续提。
- 支持 `--concurrency 1..8` 的有界分 P 并发；默认 1，推荐 3，ASR 转写独立限制为 1。
- 支持自动设备检测：未指定时优先 CUDA/float16，不可用时回退 CPU/int8；也支持显式 CPU/CUDA 配置。

### 1.3 明确不做

- Web UI、HTTP 服务、账号体系和在线任务管理。
- 数据库、Redis、Celery、分布式队列和云存储。
- 弹幕转字幕、画面硬字幕 OCR、翻译、润色和说话人分离。
- 词级时间戳、字幕编辑器、精细排版和断点续传 ASR。
- 同时接入多个 ASR 引擎。后续可通过接口增加 FunASR 或云 ASR。

## 2. 核心用户旅程

### 2.1 旅程 A：查看视频是否有字幕

用户执行：

```bash
uv run bili-subtitle inspect "https://www.bilibili.com/video/BV..."
```

系统行为：

1. 校验 URL/BV 号，读取视频标题、时长、分 P 列表。
2. 展示每个分 P 的人工字幕、平台自动字幕及实际语言代码。
3. 不下载视频或音频，不检查/下载 ASR 模型。
4. 如果内容需要登录，提示用户配置自己有权使用的 Cookie 文件。

用户得到：可以判断下一命令会选择哪条来源链路，而不是直接开始长时间转写。

### 2.2 旅程 B：有字幕，直接导出

用户执行：

```bash
uv run bili-subtitle extract "https://www.bilibili.com/video/BV..." --output output
```

系统行为：

1. 默认定位第 1 分 P；URL 带 `?p=N` 时定位对应分 P。
2. 选择中文字幕；无中文但只有一条字幕轨时选择该轨。
3. 下载并保存原字幕，校验文本和时间区间。
4. 转成统一分段，原子写入 `p001.srt`、`p001.json`、`p001.run.json`。
5. 最后打印来源、语言、段数、时长和文件路径。

用户得到：保留原时间轴的字幕。此过程不依赖 FFmpeg，也不能触发模型下载。

语言选择补充规则：

- `--lang zh` 表示按实际语言代码精确或前缀匹配。
- 用户指定语言不存在时，列出可用语言并失败，不能擅自将其他语言当作中文，也不能静默改走 ASR。
- 未指定语言且存在多个非中文字幕轨时，列出候选并要求用户明确选择。

### 2.3 旅程 C：无字幕，自动语音转写

用户仍执行相同的 `extract` 命令，系统发现没有任何可用字幕轨后：

1. 显示“未发现可用字幕，将使用本地 ASR”。
2. 预检 FFmpeg、faster-whisper 和所选计算设备；有问题时在下载大文件前报错。
3. 只下载最佳音轨，不下载视频画面。
4. FFmpeg 转成 16 kHz、单声道、16-bit PCM WAV。
5. 首次运行下载指定模型；已有模型缓存时不重复下载。
6. 逐段转写并显示当前阶段，保存检测语言及模型信息。
7. 校验分段后输出同样的 SRT/JSON 结构，来源标记为 `faster_whisper`。
8. 成功后清理临时音轨和 WAV。

用户得到：带分段时间轴的 ASR 字幕，并清楚知道它不是 B 站原字幕。没有有效语音时标记 `NO_SPEECH`，不生成伪造或空白成功字幕。

### 2.4 旅程 D：多分 P 与部分失败

用户执行：

```bash
uv run bili-subtitle extract "https://www.bilibili.com/video/BV..." --all-pages
```

系统行为：

1. 使用不带 `?p=N` 的视频根地址读取完整分 P 列表；单 P 信息缺少总数时，额外用 flat 播放列表轻量探测，避免把多 P 视频误判为 1 P。
2. 开始处理前在 `output/<BV>/progress.json` 写入所有选中的分 P。默认逐集串行；`--concurrency 3` 时最多同时处理 3 集，线程池上限可配置为 1～8。
3. 每集独立选择字幕来源，不能因第 1 集无字幕就强制全部走 ASR；字幕下载、音频准备、转写、导出、成功、失败和跳过均更新账本。
4. 单集失败记录错误并继续下一集，成功的结果不受影响；进程异常中断时，账本保留最后阶段，重跑后未完成项重新进入处理。
5. 重跑只跳过指纹一致且 SRT/JSON 哈希校验成功的分 P；其他分 P 继续提取并增加尝试次数。
6. 结束时列出成功、跳过、失败、无语音的分 P。全部成功退出码为 0；任何一集失败或部分失败退出码为 1。

并发只作用于分 P 任务：字幕/音频下载和 FFmpeg 最多按指定数量并行，共享 Whisper 模型的 ASR 调用通过独立锁保持 1，避免模型线程安全和 CPU/GPU 过载。完成顺序可以不同，但最终结果仍按 P 号排列；账本更新使用锁和原子替换。`concurrency` 不参与输出指纹，因此从串行改为 3 并发重跑不会使已完成结果失效，也不意味着 ASR 部分一定获得 3 倍提速。

### 2.5 旅程 E：失败、重试与取消

- 网络错误：按有限次数和指数退避重试，仍失败则指出发生在元数据、字幕还是音频阶段。
- 字幕轨存在但反复下载失败：默认失败，不自动改成 ASR；用户确认后可使用 `--asr-mode only` 明确强制 ASR。
- 完整结果已存在且处理参数相同：默认标记 `SKIPPED`，便于重跑全分 P 时只补失败项。
- 参数变化或已有结果不完整：提示使用 `--overwrite`，不静默混用不同模型/语言的结果。
- Ctrl-C：停止当前任务，不再处理后续分 P，清理临时文件，退出码 130。
- 最终结果以完整运行清单为完成标志；只有半个 SRT/JSON 文件时不能视为成功。

用户可随时离线查看进度，然后重复原来的 `extract --all-pages` 命令续提：

```bash
uv run bili-subtitle status "BV..." --output output
uv run bili-subtitle extract "BV..." --all-pages --output output
```

### 2.6 旅程 F：将结果 JSON 聚合为文字稿

用户执行：

```bash
uv run bili-subtitle compose "output/BV.../p001.json"
```

系统读取并校验结果 JSON，聚合标题、BV 号、分 P、时长、字幕来源、语言、模型和段数，按约 30 秒将相邻字幕合并成段落，默认在旁边生成 `p001.transcript.md`。可通过 `--paragraph-seconds` 调整段落时长、`--timestamps` 保留每段起止时间、`--output` 指定路径；已有文件需要 `--overwrite` 才会覆盖。该步骤只合并和排版，不做翻译或语义润色。

## 3. 功能清单与状态契约

### 3.1 核心功能

| 编号 | 功能 | 必须满足的行为 |
| --- | --- | --- |
| F-01 | 输入规范化 | URL/BV/分 P 解析为统一 `VideoRef`，非法输入在联网前失败 |
| F-02 | 视频探测 | 返回标题、时长、分 P、字幕轨，不触发媒体和模型下载 |
| F-03 | 来源决策 | 按固定优先级和语言规则选择，记录选择原因 |
| F-04 | 原字幕提取 | 保存原始文件，转换并验证毫秒时间轴 |
| F-05 | ASR 降级 | 仅在无可用字幕时默认触发，完成音频、转码、转写和清理 |
| F-06 | 多分 P 编排与续提 | 探测总数、独立结果、失败隔离、进度账本、哈希校验跳过和断点续提 |
| F-07 | 输出与追溯 | SRT + Transcript JSON + RunManifest，原子落盘 |
| F-08 | 重试与幂等 | 有限网络重试；相同完整结果跳过；参数变化要求覆盖确认 |
| F-09 | 诊断与取消 | 分阶段错误、脱敏日志、退出码、Ctrl-C 清理 |
| F-10 | 文字稿聚合 | 校验结果 JSON，聚合关键元数据，按时间/静音分段并输出 Markdown |

### 3.2 单分 P 状态

```text
DISCOVERED → SOURCE_SELECTED
                ├─→ EXTRACTING_SUBTITLE ─────────────→ EXPORTING → SUCCEEDED
                └─→ PREPARING_AUDIO → TRANSCRIBING ──→ EXPORTING → SUCCEEDED
                                           └─────────→ NO_SPEECH

任意执行阶段 → FAILED
已有匹配结果 → SKIPPED
用户取消     → CANCELLED
```

多分 P 聚合状态只有 `SUCCEEDED`、`PARTIAL_SUCCESS`、`FAILED`、`CANCELLED`。状态存在于内存和运行清单中，MVP 不引入数据库。

### 3.3 CLI 契约

```powershell
# 只查看信息和字幕轨
uv run bili-subtitle inspect <URL-or-BV>

# 默认：已有字幕优先，无可用字幕才 ASR
uv run bili-subtitle extract <URL-or-BV> --output output

# 指定分 P / 全分 P / 语言 / 分 P 并发数
uv run bili-subtitle extract <URL-or-BV> --page 2 --lang zh
uv run bili-subtitle extract <URL-or-BV> --all-pages --concurrency 3

# 禁止 ASR / 忽略已有字幕并强制 ASR
uv run bili-subtitle extract <URL-or-BV> --asr-mode never
uv run bili-subtitle extract <URL-or-BV> --asr-mode only

# 默认自动选择设备；也可显式固定 CPU，避免自动切换
uv run bili-subtitle extract <URL-or-BV> --device auto
uv run bili-subtitle extract <URL-or-BV> --device cpu

# CUDA 高质量配置
uv run bili-subtitle extract <URL-or-BV> --asr-mode only `
  --device cuda --model large-v3 --compute-type float16

# 离线查看分 P 进度，重跑 extract 即可断点续提
uv run bili-subtitle status <URL-or-BV> --output output

# 将结果 JSON 聚合为文字稿，可调整段落并保留时间
uv run bili-subtitle compose output/BV.../p001.json
uv run bili-subtitle compose output/BV.../p001.json --paragraph-seconds 45 --timestamps
```

`--asr-mode` 固定为：

- `auto`：默认值，已有可用字幕优先，无可用字幕时 ASR。
- `never`：只提取已有字幕，无可用字幕则失败。
- `only`：忽略已有字幕内容并强制 ASR，用于明确对比或人工确认后的降级。

退出码：0 全部成功；1 执行失败、无语音或部分失败；2 参数/配置错误；130 用户取消。

## 4. 已确定的技术选型

| 项目 | 决定 | 理由与边界 |
| --- | --- | --- |
| 开发语言 | **Python 3.12**，首版限制 `>=3.12,<3.13` | 生态覆盖下载、CLI 和 ASR；先锁定一个版本验证二进制依赖，避免同时追逐多个 Python 版本 |
| 交付形态 | **本地 CLI** | 最短路径验证字幕质量和时间轴；Windows 10/11 为首要验证环境，代码使用跨平台 Path/subprocess |
| 环境与依赖 | **uv + pyproject.toml + uv.lock** | 统一虚拟环境、运行命令和可复现依赖；锁文件提交 Git |
| CLI | **Typer + Rich** | 参数校验、帮助文本、分阶段终端输出，不自行解析 argv |
| 数据模型 | **Pydantic v2** | 校验元数据、配置、分段和 JSON schema |
| B 站适配 | **yt-dlp Python API** | 统一处理元数据、分 P、字幕和音频，隔离外部网站变化 |
| 音频工具 | **FFmpeg，直接 subprocess 调用** | 参数透明、易诊断；只有 ASR 链路需要，不用额外 Python 包装库 |
| ASR | **faster-whisper / CTranslate2** | 本地运行、分段时间戳、VAD、CPU/GPU 均可 |
| 音频解码兼容 | **PyAV `>=11,<19`** | faster-whisper 1.2.1 仍调用 `metadata_errors`；PyAV 19 已移除该参数，因此锁定兼容大版本 |
| 默认 ASR 配置 | **auto + small；CUDA→float16，CPU→int8** | 未指定设备时通过 CTranslate2 检测 CUDA 和 float16；显式 CPU/CUDA 不覆盖，small 仍是待持续评估的基线模型 |
| 高质量配置 | **CUDA + large-v3 + float16** | 用户显式选择；启动时验证 CUDA runtime，失败不自动换设备后继续冒充原配置 |
| 转写参数 | `beam_size=5`、`vad_filter=True`、`word_timestamps=False` | 满足段级时间轴并控制首版复杂度；语言默认自动检测，可用 `--lang` 指定 |
| 输出 | 自定义 SRT writer + JSON | 原字幕与 ASR 共用领域模型；MVP 不输出 VTT |
| 存储 | 本地文件系统 | 无数据库；原始字幕、规范结果和运行清单可追溯 |
| 日志 | Python logging + Rich，运行清单记录结构化结果 | 控制台面向用户，文件面向诊断；Cookie 一律脱敏 |
| 测试 | pytest + pytest-cov，外部服务用 fixture/mock | 单元测试不访问 B 站、不下载模型；真实样本测试单独标记 |
| 代码质量 | Ruff + mypy | 统一格式、静态检查和核心接口类型约束 |

### 4.1 依赖边界

直接运行依赖只保留：`yt-dlp`、`faster-whisper`、`av`、`typer`、`rich`、`pydantic`。其中 `av` 显式限制为 `>=11,<19`，避免 faster-whisper 1.2.1 与 PyAV 19 的音频解码接口不兼容。FFmpeg 是独立外部程序。开发依赖为 `pytest`、`pytest-cov`、`ruff`、`mypy`。

首版不引入 FastAPI、SQLAlchemy、Alembic、Celery、Redis、Docker 或前端依赖；它们不解决当前核心链路问题。Windows CUDA 运行库通过 `uv sync --extra cuda` 安装到项目虚拟环境，当前锁定提供 Windows wheel 的 `nvidia-cublas-cu12==12.9.2.10`、`nvidia-cudnn-cu12==9.28.1.4`（同时带入 NVRTC 依赖）。程序会注册这些 DLL 目录；自动设备检测同时检查 CUDA、float16、cuBLAS 和 cuDNN，缺库时回退 CPU，显式 CUDA 则给出 `CUDA_LIBRARIES_MISSING`。

## 5. 技术流程与模块边界

```text
URL / BV
  → VideoRef 解析
  → yt-dlp 元数据与字幕轨
  → SourceSelector
      ├─ 人工/自动字幕
      │    → 下载原字幕 → 解析校验 ┐
      └─ 无可用字幕                │
           → ASR 环境预检          │
           → 下载最佳音轨          │
           → FFmpeg 16 kHz 单声道  │
           → faster-whisper        │
           → 分段校验              ┤
                                   ▼
                         Transcript（毫秒分段）
                                   ▼
                    SRT + JSON + RunManifest
```

建议结构：

```text
pyproject.toml
uv.lock
src/bili_subtitle/
├── cli.py              # inspect/extract/compose、参数、配置组装、退出码
├── compose.py          # 结果 JSON 校验、关键字段与正文聚合、Markdown 输出
├── models.py           # VideoRef、VideoPart、Track、Segment、配置与结果
├── extractor.py        # yt-dlp 协议及实现
├── selector.py         # 语言、字幕来源和 ASR 分支决策
├── subtitles.py        # 原字幕解析与时间轴校验
├── audio.py            # 音频下载后的 FFmpeg 转码、临时目录
├── asr.py              # ASR 协议及 faster-whisper 实现
├── pipeline.py         # 单分 P 状态机、有界线程池、多分 P 编排、ASR 锁和断点续提
├── progress.py         # 总分 P、每 P 状态、线程安全更新、progress.json 原子写入
├── storage.py          # 原子写入、结果指纹、跳过/覆盖规则
└── writers.py          # SRT、Transcript JSON、RunManifest

tests/
├── fixtures/           # 脱敏元数据、原字幕、伪 ASR 分段
├── test_selector.py
├── test_subtitles.py
├── test_pipeline.py
├── test_storage.py
└── test_writers.py
```

`pipeline` 只依赖协议和领域模型，不直接读取 yt-dlp/Whisper 原始字典。FFmpeg 和模型都采用按需初始化，保证纯字幕提取链路足够轻量。

## 6. 时间轴与输出契约

### 6.1 原字幕

B 站常见 JSON 字幕字段可按以下规则转换，实际解析器需校验字段而不是假定所有格式一致：

```text
start_ms = round(from_seconds * 1000)
end_ms   = round(to_seconds   * 1000)
text     = 去除 content 首尾空白，不改写原文
```

- 按 `start_ms` 稳定排序，原字幕的重叠区间默认保留。
- 空文本丢弃；非法区间记录具体段号和原因。
- 原字幕不经过 ASR“校准”。
- SRT 时间格式为 `HH:MM:SS,mmm`，小时可超过 99。

### 6.2 ASR

- 使用 faster-whisper 原生 segment 的 `start/end`，转为整数毫秒。
- VAD 跳过的静音不生成零时长字幕。
- 不裁片头片尾，避免引入偏移；未来若支持片段处理，必须保存并加回 `audio_offset_ms`。
- MVP 保留引擎分段，不按字数比例伪造词级时间。
- 逐段消费转写生成器并记录进度/错误，避免长时间等待后全部丢失。

### 6.3 文件布局

```text
output/
└── BVxxxxxxxxxx/
    ├── progress.json          # 本次选择的分 P、总数、每 P 状态/尝试次数/错误/输出位置
    ├── p001.srt
    ├── p001.json
    ├── p001.run.json
    └── raw/
        └── p001.original.<ext>   # 仅已有字幕来源存在
```

`p001.json` 最小结构：

```json
{
  "schema_version": 1,
  "video": {
    "bvid": "BV...",
    "cid": "...",
    "page": 1,
    "title": "...",
    "duration_ms": 1234500
  },
  "subtitle": {
    "source": "bilibili_manual | bilibili_auto | faster_whisper",
    "language": "zh",
    "is_auto_generated": false,
    "model": null,
    "device": null
  },
  "segments": [
    {
      "index": 1,
      "start_ms": 0,
      "end_ms": 2450,
      "text": "第一段字幕"
    }
  ]
}
```

运行清单额外记录：状态、请求参数指纹、工具版本、各阶段耗时、警告、错误码和输出文件哈希；不得记录 Cookie。相同视频/分 P/语言/模型等输出配置生成相同结果指纹，用于安全跳过与覆盖判断。`concurrency`、`device` 和 `compute_type` 属于运行环境，不参与新指纹，因此自动从 CPU 切换到 CUDA 不会使结果失效；读取旧结果时也兼容曾包含设备信息的旧指纹，但语言或模型变化仍需重新生成。

## 7. 异常与恢复策略

| 情况 | 系统行为 | 用户下一步 |
| --- | --- | --- |
| 无人工字幕，有平台自动字幕 | 使用自动字幕并标记来源 | 无需操作 |
| 完全没有字幕轨 | `auto` 模式自动 ASR | 等待或改用 `never` |
| 字幕存在但为空/全部不可解析 | 记录原因，视为无可用字幕并 ASR | 查看运行清单警告 |
| 指定语言不存在 | 失败并列出实际语言，不触发 ASR | 修改 `--lang` |
| 字幕/音频网络失败 | 有限重试后失败，不生成成功结果 | 检查网络/Cookie 后重跑 |
| 字幕轨存在但下载持续失败 | 不静默 ASR | 修复下载或显式 `--asr-mode only` |
| FFmpeg/CUDA/模型不可用 | ASR 前置检查失败 | 按错误提示修复配置；纯字幕链路不受影响 |
| ASR 无有效语音 | 标记 `NO_SPEECH`，不输出成功 SRT | 检查音轨或更换模型 |
| 某一分 P 失败 | 继续其他分 P，最终退出码 1 | 重跑，完整匹配项跳过 |
| 输出已存在但参数不同 | 拒绝静默覆盖 | 确认后使用 `--overwrite` |
| 权限不足 | 终止，不尝试绕过 | 使用有权限的账号或放弃该视频 |

默认临时文件在成功、失败和取消时都清理；诊断需要时提供 `--keep-temp`，并在输出中明确临时目录。

## 8. 测试与 MVP 验收

### 8.1 自动化测试

- URL/BV/分 P 解析，非法输入不发起网络请求。
- 人工、自动、无字幕、指定语言缺失等来源决策。
- 有可用字幕时，音频下载、FFmpeg、ASR mock 均未被调用。
- 网络错误不会被误判为无字幕；`only` 才会强制 ASR。
- 无字幕时只执行一次音频下载、转码和转写。
- 秒转毫秒、跨小时 SRT、空文本、乱序、重叠和非法区间。
- 多分 P 路径隔离、部分失败汇总、成功项跳过和参数变化拒绝覆盖。
- 取消/失败清理临时文件，不把部分文件识别为成功结果。
- 日志与运行清单不包含 Cookie。

### 8.2 真实样本集成测试

准备有权限处理的四类短样本：人工中文字幕、仅平台自动字幕、无字幕清晰中文语音、多分 P。测试与正常单元测试分离，避免远端字幕变化导致日常测试不稳定。

### 8.3 完成标准

1. `inspect` 能正确显示分 P 和字幕轨，且不下载媒体/模型。
2. 有字幕样本的输出文本和时间轴来自原字幕，机器上没有 FFmpeg/模型也能完成该链路。
3. 无字幕样本自动完成 ASR，SRT 可读取，所有分段合法且未明显超出音轨。
4. JSON 能追溯视频、分 P、来源、语言和 ASR 参数。
5. 多分 P 单项失败不覆盖其他结果，重跑只补缺失/失败项。
6. 全过程无敏感凭据泄漏，取消和失败不留下伪成功文件。
7. 单元测试、Ruff、mypy 通过；真实样本结果经过人工抽查。

ASR 的字错率阈值目前不虚构固定数字：先用目标视频类型建立人工标注样本，再比较 `small` 与其他模型。这是质量评估任务，不阻塞基础链路开发。

## 9. 实施顺序与交付边界

1. **骨架与契约**：uv 项目、Python 3.12、领域模型、CLI、配置、测试和质量工具。
2. **只读探测**：URL 解析、`inspect`、yt-dlp 适配器、脱敏 fixture。
3. **原字幕闭环**：选择、下载、解析、SRT/JSON/清单、原子输出。
4. **ASR 闭环**：环境预检、音轨、FFmpeg、faster-whisper、清理。
5. **编排与恢复**：多分 P、状态、退出码、重试、幂等、取消。
6. **真实验证**：四类样本、人工质量抽查、Windows 运行说明。

**实现交接：** 上述核心功能和用户旅程已形成可运行的本地 CLI。CUDA 环境和更高质量模型属于可选运行配置；ASR 准确率仍需通过目标视频样本评估。

## 10. 当前实现与验证证据

已落地 `inspect`、`extract`、`compose`、原字幕/内嵌 SRT 提取、ASR 降级、多分 P、原子输出、结果复用、失败清单、取消清理和 Markdown 文字稿聚合。B 站适配器会忽略 yt-dlp 返回的 `danmaku`，并支持其直接放在 `data` 字段中的 SRT；`ai-*` 字幕会标记为平台自动字幕。

已执行并通过：

```powershell
uv run pytest --cov=bili_subtitle --cov-report=term-missing
# 82 passed，总覆盖率 86.22%

uv run ruff check .
uv run mypy src
uv run bili-subtitle inspect BV1GJ411x7h7
```

真实只读探测已成功取得公开视频元数据；faster-whisper CPU 前置检查通过。还验证了无字幕且禁止 ASR 时返回 `NO_SUBTITLE`，以及默认 ASR 在 FFmpeg 缺失时于下载音频前返回 `FFMPEG_NOT_FOUND`。修复全 P 探测后，`BV1AJen6SEVQ` 已确认共有 70 个分 P，完整解析到第 1～70 集；单 P 重跑生成 `progress.json` 后，也正确保留 `total_pages: 70` 和已校验跳过状态。自动化测试覆盖了首轮部分失败、第二轮跳过成功项并续提失败项的行为；真实任务先以 CPU 完成或跳过 37 集，随后自动选择 CUDA 续提，37 集均复用旧结果，其余 33 集全部 GPU 转写成功；最终 70 份 SRT/JSON 均存在，共 10,528 个有效字幕段，无失败、缺失或非法时间区间。并发测试验证了 3 个分 P 下载确实重叠、ASR 最大并发保持 1、结果按 P 号排列、账本并发更新有效，以及从串行切换到 3 并发仍能复用成功结果。

FFmpeg 9.0.2 已安装到 `D:\ALiSoft\Program\FFmpeg`，安装包 SHA-256 校验通过，实际生成的测试 WAV 经 ffprobe 验证为 16 kHz、单声道，项目 `FFmpegConverter.preflight()` 也已通过。`D:\ALiSoft\Program\FFmpeg\bin` 已加入当前用户 PATH，已打开的终端需重新打开才能直接识别 `ffmpeg`。

本机 RTX 5060 Ti 16 GB 已通过 CTranslate2 CUDA 检测。初次短静音测试只验证模型加载，后续真实语音暴露出 cuBLAS/cuDNN 缺失，已通过项目 `cuda` 可选依赖补齐，并新增 DLL 完整性检测。CLI 默认 `--device auto` 会自动选择可用 CUDA，否则回退 CPU；自动选择及旧 CPU 指纹迁移均有回归测试。

p2 真实基准使用同一视频、同一 `small` 模型：CPU/int8 总耗时 208.583 秒，CUDA/float16 总耗时 25.547 秒，约 8.16 倍提速。该耗时包含元数据、音频下载、转码和转写，不是纯 ASR 计算基准；不同精度下文本也不会逐字一致。p38～p70 共 33 集的源视频总时长为 20,191.6 秒，各分 P 总处理耗时之和为 2,447.9 秒，耗时/时长比约 0.121；该求和不是 3 分 P 并发下的实际墙钟时间。

真实完整闭环已使用 `BV1AJen6SEVQ` 第 1 分 P 验证：视频时长 118.677 秒，无可用字幕，程序完成音轨下载、FFmpeg 转码和 faster-whisper `small`/CPU 转写，最终生成 22 个有效英文字幕段，末段结束于 117.920 秒，结果位于 `output/BV1AJen6SEVQ/`。该视频标题为中文但语音主要为英文；强制 `--lang zh` 会产生明显误识别，最终使用 `--lang en` 才得到连贯结果，因此实际使用时应按语音而非标题选择语言，或省略 `--lang` 让引擎自动检测。同一结果 JSON 已通过 `compose` 实际生成 `p001.transcript.md`，包含视频关键字段和聚合正文。

测试时官方 Hugging Face 地址连接超时，单次命令通过 `HF_ENDPOINT=https://hf-mirror.com` 下载模型，缓存于 Git 忽略的 `models/`。依赖回归测试同时覆盖了 PyAV 音频解码兼容性。真实原字幕样本及更大范围 ASR 准确率仍应继续验收。
