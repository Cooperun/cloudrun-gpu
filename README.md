# `cloudrun-gpu` (`crgpu`)

GCP Cloud Run GPU 无服务器大模型生命周期管理纯 CLI 工具。

通过命令行一键完成：**输入容器镜像或 HuggingFace GGUF 模型 → 选择 GPU 卡型 → 设置并强制执行小时账单上限 → 自动配置零明文鉴权 → 快速拉起（`wake`）/ 立即休眠（`sleep`）/ 实时账单看门狗（`guard`）/ 端到端测速验证（`test`）**。

---

## 架构简介

```text
crgpu CLI (Typer + Rich)
 ├── ui.py         纯 CLI 表格/卡片渲染、预算拦截提示、凭据脱敏
 ├── cli.py        10 个子命令入口、交互式引导、纯 JSON 输出、懒加载引擎工厂
 └── contracts.py  冻结共享契约（Dataclass / Enum / Exception / Engine Protocol）
       │
       ▼
CrGpuEngine (Core)
 ├── pricing.py       us-central1 实测计费、区域冗余对比、静态小时预算与配额校验
 ├── auth.py          Keychain 密钥生成/读取、Bearer / Sidecar / IAM 三模式支持
 ├── gcloud.py        Cloud Build Zstd 构建、Cloud Run 部署/删除/探活
 ├── integrations.py  local-new-api 渠道同步 & resman 资源台账同步
 └── engine.py        完整服务生命周期与 guard 运行时账单看门狗
```

---

## 为什么使用 Zstd Container Image Streaming

传统在 Cloud Run GPU 上部署大模型常将模型放在 GCS 或直接打包普通 gzip 镜像，冷启动需要数十秒到数分钟。

`crgpu build` 使用 Cloud Build（`E2_HIGHCPU_8`）将 HuggingFace GGUF 模型（及可选多模态 `mmproj`）构建为 **Zstd 压缩 OCI 镜像** 推送至同区域 Artifact Registry：

- **流式按需拉取**：Cloud Run Container Image Streaming 直接从同区域 Artifact Registry 以 **~1 GB/s** 速率流式挂载容器层。
- **极速冷启动**：27B 级别模型容器冷启实测约 **~27 秒**即可返回 `/health` HTTP 200。
- **休眠保留镜像**：执行 `crgpu sleep` 立即删除 Cloud Run 实例停计 GPU 费用，仅保留 AR Zstd 镜像（`$0.10/GB/月`，首 0.5 GB 免费），下次 `crgpu wake` 约 30 秒即可恢复。

---

## GPU 卡型与实测计费（`us-central1`）

> 按 Cloud Run 实例计费（Instance-Based Billing）：vCPU `$0.000018/s`（`$0.0648/h`），内存 `$0.000002/GiB-s`（`$0.0072/GiB-h`）。默认关闭 GPU 区域冗余（`--no-zonal`），可节省约 **36%** GPU 费用。

| 卡型 ID | GPU / VRAM | CPU / RAM | 非冗余小时总价（默认） | 开启区域冗余时价 | 阶段 | 适用模型规模 |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| `l4-24g` | `1x nvidia-l4` · 24 GB | 4 vCPU / 16 GiB | **~$1.05/h** | ~$1.22/h | GA | 7B-14B Q4/Q8 · 27B Q4 |
| `rtx6000-48g` | `0.5x nvidia-rtx-pro-6000` · 48 GB | 10 vCPU / 40 GiB | **~$1.59/h** | ~$1.96/h | BETA | 27B-32B Q6/Q8 · 70B Q4 |
| `rtx6000-96g` | `1x nvidia-rtx-pro-6000` · 96 GB | 20 vCPU / 80 GiB | **~$3.19/h** | ~$3.92/h | BETA | 70B Q6/Q8 · 120B+ 大模型 |

- **Artifact Registry 存储**：`$0.10 / GB / 月`（每个结算账号首 0.5 GB 免费）
- **Cloud Build (`E2_HIGHCPU_8`)**：`$0.0156 / 分钟`

---

## 安装与运行

要求 Python `>= 3.11` 与 [`uv`](https://docs.astral.sh/uv/)：

```bash
# 克隆后安装依赖（含开发测试依赖）
uv sync --extra dev

# 通过 uv 直接运行 CLI
uv run crgpu --help

# 或安装为本地全局工具
uv tool install --editable .
crgpu --help
```

---

## 交互式方向键与勾选菜单（推荐）

在终端中直接输入 **`crgpu`**（或 **`crgpu menu`**），即可进入 `↑/↓` 方向键 + 空格勾选式控制台：
- **5 步引导式新模型部署**：
  1. **选模型 / 镜像**：自动展示已有 AR 镜像表，或按类型浏览热门开源 GGUF（全站实时热门 / 通用推理 / 代码 Agent / 多模态识图 / 去审查创意 / 轻量 L4 经济档），也支持实时搜索 HuggingFace 任意关键词。
  2. **选量化精度与显存匹配**：实时拉取仓库内所有 `.gguf` 文件的精确体积、预估显存占用、AR 月存储费与推荐卡型，并自动检测 `mmproj` 多模态视觉编码器。
  3. **先定预算再选卡**：超小时预算或超区域内存配额的卡型自动灰掉禁选，同时标出显存匹配推荐与余量。
  4. **空格勾选功能项（Checkbox）**：用空格一键勾选是否打包 `mmproj`、自动注册 `local-new-api` & 同步 `resman`、构完清理 GCS 暂存文件、以及是否开启区域冗余。
  5. **核对账单表并部署**：支持先 Dry-Run 预览脱敏 YAML 或直接构建并上线。
- **表格勾选批量休眠**：在主菜单选 `sleep` 可用空格多选多个服务一键停机停表。
- **快捷浏览/搜索命令**：
  ```bash
  crgpu catalog --category coding   # 按分类查看热门 GGUF 模型（支持 --offline / --json）
  crgpu search qwen3                # 实时搜索 HuggingFace GGUF 仓库（支持 --sort downloads / --json）
  ```

---

## 全部命令速查

所有子命令均支持非交互参数及 `--json` 输出纯净、无 ANSI 转义字符的机器可读 JSON，便于脚本与自动化集成。

### 1. 初始化全局配置 (`init`)

```bash
# 交互式初始化 ~/.config/crgpu/config.toml
crgpu init

# 非交互式一键初始化
crgpu init \
  --project my-gcp-project \
  --region us-central1 \
  --proxy http://127.0.0.1:7890 \
  --default-max-hourly 2.0 \
  --memory-quota 40 \
  --yes
```

### 2. 查看 GPU 卡型与小时预算匹配 (`presets`)

```bash
# 查看全部卡型与区域冗余对比
crgpu presets

# 传入小时账单上限，直观标记 ✅ 预算内 / ❌ 超预算
crgpu presets --max-hourly 1.2

# 查看开启区域冗余时的单价 / 输出 JSON
crgpu presets --zonal
crgpu presets --max-hourly 2.0 --json
```

### 3. 构建 HuggingFace GGUF Zstd 镜像 (`build`)

```bash
# 先预览 Cloud Build YAML（不触发云端构建）
crgpu build \
  --name qwen38-27b \
  --hf huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF \
  --gguf Huihui-Qwen3.8-27B-abliterated-UD-Q6_K_XL.gguf \
  --dry-run

# 正式提交构建（默认构建成功后自动清理 GCS 暂存文件；加 --keep-gcs 可保留）
crgpu build \
  --name qwen38-27b \
  --hf huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF \
  --gguf Huihui-Qwen3.8-27B-abliterated-UD-Q6_K_XL.gguf \
  --tag q6k-xl
```

### 4. 部署服务并强制执行小时账单限制 (`deploy`)

```bash
# 交互式部署：省略 --gpu 和 --max-hourly 时会自动展示卡型表引导选择并二次确认
crgpu deploy \
  --name qwen38-27b \
  --image us-central1-docker.pkg.dev/my-gcp-project/crgpu-models/qwen38-27b:latest

# 非交互式完整部署（带小时账单硬上限 + 自动休眠策略）
crgpu deploy \
  --name qwen38-27b \
  --image us-central1-docker.pkg.dev/my-gcp-project/crgpu-models/qwen38-27b:latest \
  --gpu rtx6000-48g \
  --max-hourly 2.0 \
  --auto-sleep 30 \
  --idle-sleep 10 \
  --auth bearer \
  --runner llama.cpp \
  --ctx-size 65536 \
  --n-parallel 2 \
  --yes

# 为无原生 API Key 鉴权的镜像（如 Ollama）启用 Sidecar Bearer 反向代理
crgpu deploy \
  --name ollama-qwen \
  --image us-central1-docker.pkg.dev/my-proj/models/ollama-qwen:latest \
  --gpu l4-24g \
  --max-hourly 1.2 \
  --auth sidecar \
  --runner ollama \
  --dry-run
```

### 5. 纳管已线上运行的 Cloud Run 服务 (`adopt`)

```bash
crgpu adopt qwen38-27b-abliterated \
  --gpu rtx6000-48g \
  --max-hourly 2.0 \
  --secret-ref keychain://resman/api/crgpu-qwen38-27b \
  --model-alias qwen38-27b \
  --channel-id 7
```

### 6. 快速拉起与看守 (`wake`)

```bash
# 若服务处于 SLEEPING，自动用保留的 AR 镜像重建并等待 /health 就绪
crgpu wake qwen38-27b --timeout 180

# 拉起就绪后自动进入 guard 小时账单看门狗循环（推荐交互使用）
crgpu wake qwen38-27b --watch --interval 30
```

### 7. 立即休眠停计 GPU 费 (`sleep`)

```bash
# 立即删除 Cloud Run 实例避免 ~15 分钟空闲尾费，保留 AR 镜像与 Keychain 凭据
crgpu sleep qwen38-27b --yes

# 休眠同时禁用 local-new-api 对应渠道
crgpu sleep qwen38-27b --disable-channel --yes
```

### 8. 运行小时账单看门狗 (`guard`)

```bash
# 持续轮询全部纳管服务，直至 Ctrl+C 或所有服务进入休眠
crgpu guard --interval 30

# 单次检查并退出（适合 cron / macOS launchd 定时守护）
crgpu guard --once
crgpu guard qwen38-27b --once --json
```

### 9. 查看服务状态与费用进度 (`status`)

```bash
# 实时刷新全部服务状态、会话已消费 / 小时上限、AR 存储月费与端点
crgpu status

# 离线查看本地缓存 / 机器可读 JSON
crgpu status qwen38-27b --offline
crgpu status --json
```

### 10. 端到端健康与鉴权测速验证 (`test`)

```bash
# 直连 Cloud Run 验证 /health、未鉴权 401 防护、/v1/models 与推理 tok/s
crgpu test qwen38-27b --prompt "只回复 OK 两个字母。" --max-tokens 64

# 经由 local-new-api 网关链路端到端验证
crgpu test qwen38-27b --via-newapi
```

---

## 小时账单双层防护说明

`crgpu` 通过**静态拦截 + 运行时看门狗**两道防线确保 GPU 账单绝不失控：

1. **第一层：部署前静态硬拦截 (`validate_hourly_budget`)**
   - 每次 `crgpu deploy` 在展示确认卡片与调用云端 API 之前，强制校验 `max_instances × hourly_rate <= max_hourly_usd` 与区域内存配额（默认 `40 GiB`）。
   - 默认关闭 GPU 区域冗余（`--no-zonal`，立省约 36%）并默认限制 `--max-instances 1`。
   - 一旦预计峰值时价超过 `--max-hourly`，立即抛出 `BudgetExceededError`（退出码 `2`），高亮列出原因与预算内可直接执行的替代卡型命令，不会触发任何云端部署。

2. **第二层：运行时主动看门狗 (`crgpu guard` / `crgpu wake --watch`)**
   - 实时追踪每个唤醒会话的运行时长与估算累计消费金额。
   - 达到告警阈值（默认 `80%`）输出 `WARN` 警示；当累计估算费用达到小时账单上限（`max_hourly_usd`，实际精度受 `--interval` 轮询间隔粒度影响）或会话运行时长超过 `--auto-sleep`（`auto_sleep_minutes`）时，**自动执行 `sleep` 删除 Cloud Run 实例**，立即终止 GPU/CPU/RAM 计费。
   - 关于 `idle_sleep_minutes`（`--idle-sleep`）：当前版本将其作为策略元数据持久保存，实际无请求自动缩容至 0 实例由 Cloud Run 平台原生接管；`guard` 主动看门狗基于会话时长（`auto_sleep_minutes`）与累计估算小时账单（`max_hourly_usd`）触发硬休眠。
   - 若看门狗遇到 Cloud Run 临时状态未知（`UNKNOWN`）或休眠失败（`sleep_failed`），连续模式会自动继续重试而不会误判休眠退出；`--once` 模式遇到 `sleep_failed` 则返回非零退出码（`5`），方便外部调度告警。
   - 可将 `crgpu guard --once` 配入 `cron` 或 macOS `launchd` 每分钟执行，即使终端关闭也能兜底止损；连续监控配合 `--json`（以及 `crgpu wake --watch --json`）按标准 **JSONL**（每行一条紧凑 JSON）输出。

---

## 鉴权模式对比与零明文安全原则

`crgpu` 严格遵守**零明文落盘与零明文日志**原则：本地 `~/.config/crgpu/services.json` 与所有终端/JSON 输出仅展示凭据引用（如 `keychain://resman/api/crgpu-<name>`），绝不打印、记录或持久化明文 API Key。

| 鉴权模式 (`--auth`) | 适用运行时 | 工作机制 | 优点 |
| :--- | :--- | :--- | :--- |
| **`bearer`**（默认） | `llama.cpp` / `vllm` / `sglang` | 自动生成 32 字节 URL-safe 随机密钥存入 macOS Keychain，通过 `LLAMA_API_KEY` / `VLLM_API_KEY` / `SGLANG_API_KEY` 注入容器 | 零额外延迟，原生兼容 OpenAI SDK 与 `local-new-api` |
| **`sidecar`** | `ollama` / `custom` | 自动生成 Cloud Run 多容器 YAML，由轻量反向代理 Sidecar（`+1 vCPU / +512 MiB`）拦截 `/v1/*` 校验 `Authorization: Bearer`，同时放行 `/health` 供启动探针使用；选择 `ollama` / `custom` 时会自动升级为该模式 | 无需修改上游镜像即可补齐生产级 Bearer 鉴权 |
| **`iam`** | 全部运行时 | 启用 Cloud Run 原生 IAM 鉴权（`invoker-iam-disabled=false`）；`crgpu test` 会自动将未鉴权 401 探测标记为 `N/A (IAM 边缘鉴权)` | 纯 GCP IAM 身份管控，无需维护 API Key |

---

## 生态集成（`local-new-api` 与 `resman`）

- **`local-new-api` 网关集成**：
  - `crgpu deploy` 默认启用 `--register-newapi`，部署成功后自动在本地 `local-new-api`（默认 `http://127.0.0.1:3000`）注册或更新对应 OpenAI 兼容渠道；
  - `crgpu sleep --disable-channel` 可在服务休眠时同步禁用对应渠道，避免网关路由到已休眠实例；
  - `crgpu test --via-newapi` 可一键验证从本地网关到 Cloud Run GPU 的全链路可用性。
- **`resman` 资源台账同步**：
  - `crgpu deploy` 默认启用 `--sync-resman`，自动触发 `resman collect newapi` 更新资源台账与成本视图；
  - 所有凭据严格以 `keychain://resman/api/crgpu-<name>` 引用形式登记，与 `resman` 密钥管理规范保持一致。

---

## 实测耗时与基准参考（Real-World Benchmarks）

以下全部为在 GCP `us-central1` 使用 `0.5 × NVIDIA RTX Pro 6000 Blackwell (MIG 2g.48gb, 48 GB VRAM · 10 vCPU · 40 GiB RAM · $1.59/h)` 实机跑出的真实数据（使用 `crgpu` 全链路 CLI）。

### 1. 全流程耗时对比（首次从零上线 vs 后续日常使用）

| 阶段 | 轻量多模态：`Gemma-3-4B-IT` (Q6_K 3.19 GB + mmproj 851 MB，AR 6.7 GB) | 大杯多模态：`Qwen3.8-27B-Abliterated` (UD-Q6_K_XL 24.8 GB + mmproj 931 MB，AR 28.4 GB) | 费用说明 |
| :--- | :---: | :---: | :--- |
| **1. `crgpu build`（一次性，Cloud Build `E2_HIGHCPU_8`）** | **3m 42s** | **12m 15s** | `$0.058` / `$0.19`（一次性） |
| **2. 首次 `crgpu deploy`（含新镜像首次流式索引 + GPU 调度）** | **2m 28s** | **~4m 50s** | 仅首次新 digest 建索引 |
| **3. 容器内加载进显存（Zstd Image Streaming）** | **5.2 秒**（第 1 次 `/health` 探针即过） | **26.7 秒**（第 4 次 `/health` 探针过） | ~1 GB/s 宿主机流式读取 |
| **4. 端到端 `crgpu test`（`/health` + 401 + `/v1/models` + 对话）** | **~7 秒** | **~10 秒** | — |
| **5. `crgpu sleep`（删服务立刻停表）** | **~5–10 秒** | **~5–10 秒** | 省下约 10–15 分钟空闲尾费（~$0.27–$0.40） |
| **首次全流程总计（`build` → `deploy` → `test`）** | **~6.5 分钟** | **~17.5 分钟** | 之后复用 AR 镜像，无需再 `build` |

### 2. 挂起后再拉起耗时对比（两种模式）

| 挂起模式 | 挂起方式与空闲费用 | 再次拉起方式 | 实测 / 预期拉起耗时 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **自动缩容（`IDLE_ZERO`）** | 无请求约 **10–15 分钟**后 Cloud Run 自动关停容器（实测 `10m 47s` 自动退出），缩容后算力 `$0/s` | 任意 OpenAI API 请求或 `crgpu wake` 自动唤醒 | 容器加载 **5.2s（4B）/ 26.7s（27B）** + GPU 调度约 10–25s → 合计约 **15–30s（4B）/ 40–55s（27B）** | 高频随手用，希望直接发请求就能自动唤醒 |
| **主动休眠（`crgpu sleep` → `SLEEPING`）** | 5–10 秒内删除 Cloud Run Service 立刻停表（省掉 10–15 分钟空闲尾费），保留 AR 镜像与 Keychain Key | `crgpu wake <name>` 自动复用已索引 AR 镜像重建服务并轮询 `/health` | 含 Service/Revision 重建 + GPU 调度 + 模型加载 → 约 **1–2.5 分钟** | 偶尔重度使用，用完立刻省掉空闲尾费 |

### 3. 真实推理性能与输出样例

| 指标 | `Gemma-3-4B-IT` (Q6_K + mmproj) | `Qwen3.8-27B-Abliterated` (UD-Q6_K_XL + mmproj) |
| :--- | :---: | :---: |
| **显存占用** | ~6.5 GiB / 48 GiB | ~28.0 GiB / 48 GiB（66/66 全层进 GPU + 64K KV） |
| **直连生成吞吐** | **168.4 tok/s**（延迟 `675 ms`） | **29.4 tok/s**（TTFT `1.25s`） |
| **经 `local-new-api` 网关** | **154.7 tok/s**（`1.55s` 返回 `OK`） | **29.1 tok/s**（关思考 `1.63–1.74s` 直出） |
| **12K 长上下文 Prefill** | — | **2,026.9 tok/s**（12,269 tokens 6.0s 灌入，大海捞针 100% 召回） |
| **多模态识图（`mmproj`）** | **1.11s** 准确识别红/蓝/绿三色与图中文字 `48GB OK` | **9.22s** 准确识别左红圆/中蓝方/右绿长方形与 `48GB OK` |
| **静态月存储费（AR）** | ~$0.62 / 月（6.7 GB） | ~$2.79 / 月（28.4 GB） |

#### `crgpu test --via-newapi` 实测输出样例

```text
╭──────────────── ✅ 端到端验证报告 · gemma3-4b-test ─────────────────╮
│ 目标端点             https://gemma3-4b-test-<hash>-uc.a.run.app     │
│ 1. /health 健康检查  ✅ PASS · 436 ms                               │
│ 2. 未鉴权 401 防护   ✅ PASS · 无 Token 请求已被 401 拦截           │
│ 3. /v1/models 列表   ✅ PASS · 模型列表可访问                       │
│ 4. 对话推理测速      ✅ PASS · 延迟 1552 ms · 吞吐 154.7 tok/s      │
│ 回复预览             OK                                             │
╰─────────────────────────────────────────────────────────────────────╯
```

#### 实测避坑贴士
- **思考档位控制**：像 `Qwen3.8` 这类内置 `reasoning_effort=xhigh` 的推理模型，客户端如设置了较小的 `max_tokens`（如 `512`/`1024`），思考过程可能耗尽额度导致正文为空；建议部署时通过 `--reasoning-effort low` 或调用时传 `"reasoning_effort": "none"`（快速直出）/ `"low"`（配合 `max_tokens >= 2048`）。
- **区域 GPU 配额**：新 GCP 项目在 `us-central1` 默认可能仅开放部分 GPU 配额（如已开通 `nvidia-rtx-pro-6000` 非冗余配额而 `nvidia-l4` 需先申请）；若部署遇配额拦截，`crgpu` 会直接透出脱敏后的 GCP `ERROR:` 原因供定位。

---

## 开发与测试

```bash
# 运行全量自动化测试（全 mock，无需联网或 GCP 凭据，当前 124 项用例）
uv run pytest -v

# 带覆盖率统计
uv run pytest --cov=crgpu --cov-report=term-missing

# 语法检查
uv run python -m py_compile src/crgpu/*.py
```
