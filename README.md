# `cloudrun-gpu` (`crgpu`)

GCP Cloud Run GPU 无服务器大模型生命周期管理 CLI 与全屏 TUI 控制台。

一键完成：**HuggingFace GGUF 浏览搜索 / 量化解析 → 实时显存与吞吐预测 → 小时账单上限硬拦截 → Cloud Build Zstd 流式镜像构建 → 零明文 Keychain 鉴权上线 → 快速唤醒 (`wake`) / 立刻停表 (`sleep`) / 运行时账单看门狗 (`guard`) / 通用生命周期 Hook**。

---

## 核心特性（v0.2）

- **全屏分栏 TUI (`crgpu` / `crgpu ui`)**：基于 [`Textual`](https://textual.textualize.io/) 构建（参考 `k9s` / `posting` / `harlequin` 交互范式），彻底告别线性列表问答：
  - `1 · Services`：顶部 KPI 状态条 + 左侧可 `Space` 多选勾选的服务表格 + 右侧实时详情、性能预测与**默认折叠的调用/测试样例**（操作按钮常驻置底不遮挡）+ 底部全局异步日志，支持 `w` 唤醒 / `s` 批量休眠 / `t` 测速 / `g` 看守 / `r` 刷新。
  - `2 · Deploy Studio`：单屏双栏工作台——左侧 7 类开源 GGUF 分类切换与 `/` 实时 HuggingFace 搜索 + 量化体积自动解析（自动剔除扩散模型、辅助 `imatrix`/`draft`/`patch` 及定制 fork 格式），右侧单选 GPU 卡型（自动标注实时 `✓有配额 / ✗无配额`）与小时预算，**每移动一行实时刷新显存占用条、预测 `tok/s` 与冷启耗时**，超预算/OOM/无配额直接前置拦截或一键跳转配额申请。
  - `3 · Budget & Perf`：跨 GPU 卡型预算、显存适配度、生成/Prefill 吞吐与 Zstd 冷启对比矩阵。
- **构建前 `<1s` GGUF 二进制头与权限预检**：提交 Cloud Build 前自动校验 Gated 仓库权限（401/403 引导一键网页 Agree）并仅拉取文件头 128 KB 解析 GGUF v2/v3 元数据，拦截残缺草稿头、差量补丁与多分片文件；若 Cloud Run 启动失败，自动拉取容器尾日志（脱敏）并给出 `SIGSEGV` / `OOM` / 内存配额冷却诊断。
- **GCP 配额直查与一键申请 (`crgpu quota`)**：直接通过官方 Cloud Quotas v1 REST API 查看当前区域 GPU 与内存配额及审批进度，支持 CLI（`crgpu quota request l4-24g` / `memory`）与 TUI 弹窗（快捷键 `k`）直接提交提额申请。
- **零明文调用样例自动输出**：`deploy` / `wake` / `test` 成功后自动输出 `crgpu test`、OpenAI 兼容接入参数与动态读取 Keychain 的 `curl` 调用样例，全程不打印明文密钥。
- **物理校准的部署性能与显存预测 (`crgpu predict`)**：基于 GPU 官方显存带宽（L4 300 GB/s · 0.5× RTX Pro 6000 ~799 GB/s · 1× RTX Pro 6000 1,597 GB/s）、MoE 活跃参数检测与 `us-central1` 实机基准校准，部署前即可预判是否 OOM、预计生成速度（`tok/s`）、Prefill 速度与 Zstd 冷启动耗时（±15% 误差）。
- **小时账单双层硬防护**：部署前静态拦截（超预算直接 `BudgetExceededError` 退出码 `2`）+ 运行时看门狗（`crgpu guard` / `crgpu wake --watch`）自动删服停表。
- **零定制耦合 · 通用生命周期 Hook**：不强绑定任何私有网关或台账系统；通过标准 `post_deploy_hook` / `post_wake_hook` / `post_sleep_hook` 将服务 URL、模型别名与凭据引用（不含明文 Key）以 `CRGPU_*` 环境变量传递给任意外部脚本（LiteLLM / Open WebUI / New API / Slack / 飞书 / 资产台账等），同时保留可选的 `gateway_type = "new-api"` 适配器。
- **零明文安全原则**：API Key 自动生成并写入 macOS Keychain（默认命名空间 `keychain://crgpu/api/crgpu-<name>`），配置文件、状态文件、日志与 `--json` 输出永不出现明文密钥。

---

## 架构简介

```text
crgpu (Typer + Textual + Rich)
 ├── tui.py / tui.tcss  全屏三标签分栏控制台（Services / Deploy Studio / Budget & Perf）
 ├── cli.py             非交互子命令、predict 性能预测、纯 JSON/JSONL 自动化输出
 ├── ui.py              Rich 表格与报告卡片、预算拦截提示、凭据与密钥脱敏
 ├── hf_catalog.py      HuggingFace GGUF 分类精选、实时搜索与量化文件解析
 └── contracts.py       共享数据契约（Dataclass / Enum / Exception / Engine Protocol）
       │
       ▼
CrGpuEngine (Core)
 ├── pricing.py         us-central1 计费、区域冗余对比、静态小时预算与配额校验
 ├── perf.py            显存占用 / 吐字速度 (tok/s) / Prefill / Zstd 冷启校准预测器
 ├── auth.py            macOS Keychain 密钥管理、Bearer / Sidecar / IAM 三鉴权模式
 ├── gcloud.py          Cloud Build Zstd 构建、Cloud Run 部署/删除/探活
 ├── integrations.py    通用生命周期 Hook 执行器 (HookRunner) + 可选网关适配器
 └── engine.py          完整服务生命周期与 guard 运行时账单看门狗
```

---

## 为什么使用 Zstd Container Image Streaming

传统在 Cloud Run GPU 上部署大模型常将模型放在 GCS 或直接打包普通 gzip 镜像，冷启动需要数十秒到数分钟。

`crgpu build` 使用 Cloud Build（`E2_HIGHCPU_8`）将 HuggingFace GGUF 模型（及可选多模态 `mmproj`）构建为 **Zstd 压缩 OCI 镜像** 推送至同区域 Artifact Registry：

- **流式按需拉取**：Cloud Run Container Image Streaming 直接从同区域 Artifact Registry 以 **~1 GB/s** 速率流式挂载容器层。
- **极速冷启动**：4B 模型实测 **5.2 秒**、27B 模型实测 **26.7 秒** 容器内完成加载并返回 `/health` HTTP 200。
- **休眠保留镜像**：执行 `crgpu sleep` 立即删除 Cloud Run 实例停计 GPU 费用，仅保留 AR Zstd 镜像（`$0.10/GB/月`，首 0.5 GB 免费），下次 `crgpu wake` 自动复用已有镜像重建。

---

## GPU 卡型与实测计费（`us-central1`）

> 按 Cloud Run 实例计费（Instance-Based Billing）：vCPU `$0.000018/s`（`$0.0648/h`），内存 `$0.000002/GiB-s`（`$0.0072/GiB-h`）。默认关闭 GPU 区域冗余（`--no-zonal`），可节省约 **36%** GPU 费用。

| 卡型 ID | GPU / VRAM / 显存带宽 | CPU / RAM | 非冗余小时总价（默认） | 开启区域冗余时价 | 阶段 | 适用模型规模 |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| `l4-24g` | `1x nvidia-l4` · 24 GB · 300 GB/s | 4 vCPU / 16 GiB | **~$1.05/h** | ~$1.22/h | GA | 4B-14B Q4/Q8 · 27B Q4 |
| `rtx6000-48g` | `0.5x nvidia-rtx-pro-6000` · 48 GB · ~799 GB/s | 10 vCPU / 40 GiB | **~$1.59/h** | ~$1.96/h | BETA | 27B-32B Q6/Q8 · 70B Q4 |
| `rtx6000-96g` | `1x nvidia-rtx-pro-6000` · 96 GB · 1,597 GB/s | 20 vCPU / 80 GiB | **~$3.19/h** | ~$3.92/h | BETA | 70B Q6/Q8 · 120B+ 大模型 |

- **Artifact Registry 存储**：`$0.10 / GB / 月`（每个结算账号首 0.5 GB 免费）
- **Cloud Build (`E2_HIGHCPU_8`)**：`$0.0156 / 分钟`

---

## 3 分钟快速开始（只需 1 条引导命令）

> **到底需要配几个登录？** 只需 **1 个必选登录（Google Cloud）**；不需要 `gcloud application-default login`（ADC），公开开源模型**无需** HuggingFace Token（仅带 `🔒` 的 Gated 模型需要），也无需手动去 GCP 控制台开 API 或建仓库。完整图文说明见 [`docs/SETUP.md`](docs/SETUP.md)。

要求 Python `>= 3.11`、[`uv`](https://docs.astral.sh/uv/) 与 `gcloud`（`brew install --cask google-cloud-sdk`）：

```bash
# 1. 安装 crgpu 为本地全局命令
uv tool install --force --editable .

# 2. 首次使用只需跑这一条命令（自动复用已有登录态/代理 -> 选项目 -> 自动开 API 与建 AR 仓库 -> HF 授权可回车跳过）
crgpu setup

# 3. 直接启动全屏控制台挑模型、看显存与 tok/s 预测、一键部署！
crgpu
```

<details>
<summary>开发模式运行（不安装全局工具）</summary>

```bash
uv sync --extra dev
uv run crgpu setup
uv run crgpu
```

</details>

---

## 全屏交互控制台（`crgpu` / `crgpu ui`）

在交互终端直接输入 `crgpu`（或 `crgpu ui --tab deploy`）即可进入全屏键盘驱动控制台：

| 快捷键 | 功能 |
| :---: | :--- |
| `1` / `2` / `3` | 一键切换 `Services` / `Deploy Studio` / `Budget & Perf` 三个工作台 |
| `↑` / `↓` | 直接在表格中移动光标，右侧实时刷新服务详情或选模性能/显存预测 |
| `Space` | 在 `Services` 表中勾选/取消勾选多个服务（`[✓]` / `[ ]`），配合 `s` 批量休眠 |
| `w` / `s` / `t` / `g` / `r` | 对选中/勾选服务执行 **Wake / Sleep / Test / Guard / Refresh**（后台异步执行不卡界面） |
| `/` | 任意页面直接跳到 `Deploy Studio` 搜索框，实时搜索 HuggingFace GGUF 仓库 |
| `c` | 打开 **Google Cloud 鉴权与初始化引导**（检查登录/结算/API/AR、浏览器 OAuth 登录、一键建仓库） |
| `h` | 打开 **HuggingFace 登录授权弹窗**（配置 Read Token 解锁带 `🔒` 标记的 Gated 模型） |
| `k` | 打开 **GCP 配额申请弹窗**（直接调 Cloud Quotas v1 API 申请 GPU/内存配额，或一键切换可用卡型） |
| `q` | 退出控制台（在输入框打字时自动屏蔽，不会误触退出） |

---

## 部署性能与显存预测（`crgpu predict`）

部署前即可用一行命令估算任意模型在三种 GPU 上的显存占用（权重 + KV Cache + mmproj + 计算缓冲）、吐字速度、Prefill 速度与 Zstd 冷启耗时：

```bash
# 对比 27B 多模态模型在全部 GPU 卡型上的性能、显存与 $2.00/h 预算匹配
crgpu predict \
  --size-gb 24.83 \
  --mmproj-gb 0.93 \
  --ctx-size 65536 \
  --model "Qwen3.8-27B" \
  --max-hourly 2.0

# 识别 MoE 稀疏模型（显存按全量 22 GB 算，吐字速度按活跃参数 3B 加速估算）
crgpu predict --size-gb 22.0 --ctx-size 65536 --model "Qwen3-Coder-30B-A3B"

# 脚本集成：输出纯 JSON
crgpu predict --size-gb 3.19 --mmproj-gb 0.85 --gpu rtx6000-48g --json
```

### 物理校准对比（预测值 vs `us-central1` 实机实测）

| 模型（`rtx6000-48g`） | 显存预测 / 实测 | 吐字速度预测 / 实测 | 12K Prefill 预测 / 实测 | Zstd 冷启预测 / 实测 |
| :--- | :---: | :---: | :---: | :---: |
| `Gemma-3-4B-IT` (Q6_K 3.19 GB + mmproj 0.85 GB) | `5.5 GiB` / `~6.5 GiB` | `151–192` / **`168.4 tok/s`** | — | `~5.4s` / **`5.2s`** |
| `Qwen3.8-27B` (UD-Q6_K_XL 24.83 GB + mmproj 0.93 GB, 64K ctx) | `28.9 GiB` / **`28.0 GiB`** | `25–32` / **`29.4 tok/s`** | `1,724–2,480` / **`2,027 tok/s`** | `~26.6s` / **`26.7s`** |

---

## 全部 CLI 子命令速查

所有子命令均支持非交互参数及 `--json` 输出纯净、无 ANSI 转义字符的机器可读 JSON，便于脚本与 CI/CD 集成。

### 1. 一键引导、体检与精细配置 (`setup` / `doctor` / `gcp-login` / `init`)

```bash
# 新手一站式入口：登录 Google -> 选项目 -> 自动开 API 与建 AR 仓 -> 可选 HF Token（回车跳过）
crgpu setup
crgpu setup --no-browser          # 远程 SSH / 无浏览器环境

# 随时一键检查 Google Cloud + HF 授权与基础设施是否全部就绪
crgpu doctor
crgpu doctor --json

# 单独重登/切换 GCP 项目，或手动调整 config.toml（含可选 post_deploy_hook）
crgpu gcp-login --reauth
crgpu init \
  --project my-gcp-project \
  --region us-central1 \
  --default-max-hourly 2.0 \
  --memory-quota 40 \
  --post-deploy-hook "./examples/hooks/post-deploy-example.sh" \
  --yes

# 查看当前区域 GPU & 内存配额，或直接通过 Cloud Quotas v1 API 申请提额
crgpu quota
crgpu quota request l4-24g --value 3 --dry-run   # 先预演请求体
crgpu quota request l4-24g --value 3             # 正式申请 L4 非冗余配额
crgpu quota request memory --value 80            # 申请区域内存配额至 80 GiB
```

### 2. 浏览/搜索开源模型、配置 HF 登录与查看卡型价格 (`catalog` / `search` / `hf-login` / `presets`)

```bash
crgpu catalog --category coding   # 按分类查看热门 GGUF（带 🔒 标出需登录授权的 Gated 仓库）
crgpu search qwen3                # 实时搜索 HuggingFace GGUF（支持 --sort downloads / --json）
crgpu hf-login                    # 安全绑定 HF Read Token（存本机 Keychain + 同步 GCP Secret Manager，零明文）
crgpu hf-login --status           # 查看当前 HuggingFace 登录与 Secret Manager 同步状态
crgpu presets --max-hourly 2.0    # 查看全部 GPU 卡型小时单价与预算匹配（支持 --zonal / --json）
```

### 3. 构建 HuggingFace GGUF Zstd 镜像 (`build`)

```bash
# 预览 Cloud Build YAML（不提交云端构建）
crgpu build \
  --name gemma3-4b \
  --hf unsloth/gemma-3-4b-it-GGUF \
  --gguf gemma-3-4b-it-Q6_K.gguf \
  --mmproj mmproj-F16.gguf \
  --dry-run

# 正式提交构建（构完自动清理 GCS 暂存文件；加 --keep-gcs 可保留）
crgpu build \
  --name gemma3-4b \
  --hf unsloth/gemma-3-4b-it-GGUF \
  --gguf gemma-3-4b-it-Q6_K.gguf \
  --mmproj mmproj-F16.gguf \
  --tag q6k
```

### 4. 部署服务并强制执行小时账单限制 (`deploy`)

```bash
# 交互终端下直接运行 `crgpu deploy` 会自动打开全屏 Deploy Studio；
# 传参时可执行完全非交互式部署：
crgpu deploy \
  --name gemma3-4b \
  --image us-central1-docker.pkg.dev/my-gcp-project/crgpu-models/gemma3-4b:q6k \
  --gpu rtx6000-48g \
  --max-hourly 2.0 \
  --auto-sleep 30 \
  --auth bearer \
  --runner llama.cpp \
  --ctx-size 32768 \
  --reasoning-effort low \
  --yes

# 为无原生 API Key 鉴权的镜像（如 Ollama）自动挂载 Sidecar Bearer 反向代理
crgpu deploy \
  --name ollama-qwen \
  --image us-central1-docker.pkg.dev/my-gcp-project/crgpu-models/ollama-qwen:latest \
  --gpu l4-24g \
  --max-hourly 1.2 \
  --auth sidecar \
  --runner ollama \
  --dry-run
```

### 5. 纳管已有服务 / 唤醒 / 休眠 / 看门狗 / 状态 / 测速

```bash
# 纳管已在线上运行的 Cloud Run 服务
crgpu adopt my-model \
  --gpu rtx6000-48g \
  --max-hourly 2.0 \
  --secret-ref keychain://crgpu/api/crgpu-my-model

# 快速拉起并自动进入小时账单看门狗（每 30s 检查一次）
crgpu wake my-model --timeout 180 --watch --interval 30

# 立即删服停计 GPU 费（保留 AR 镜像与 Keychain 密钥）
crgpu sleep my-model --yes

# 定时/持续看守全部纳管服务（--once 适合 cron / launchd；--json 输出 JSONL）
crgpu guard --once
crgpu guard --interval 30

# 查看服务状态、会话已消费 vs 小时上限、AR 存储月费与端点
crgpu status
crgpu status --offline --json

# 端到端验证 /health、未鉴权 401 防护、/v1/models 与对话测速
crgpu test my-model --prompt "只回复 OK 两个字母。" --max-tokens 64
```

---

## 通用生命周期 Hook 与可选网关适配

`crgpu` 核心流程完全厂商中立，不强依赖任何第三方网关或资产台账。当你需要对接自己的网关（如 LiteLLM、Open WebUI、One API / New API）、发送 Slack/飞书通知或登记内部资产台账时，在 `~/.config/crgpu/config.toml` 配置任意可执行脚本即可：

```toml
post_deploy_hook = "/path/to/your-hook.sh"
post_wake_hook = "/path/to/your-hook.sh"
post_sleep_hook = "/path/to/your-hook.sh"
```

Hook 以 `shlex.split` 安全参数列表执行（禁用 `shell=True`），仅透传以下非敏感元数据环境变量（**绝不暴露明文 API Key**）：

- `CRGPU_EVENT`（`deploy` / `wake` / `sleep`）
- `CRGPU_SERVICE_NAME` / `CRGPU_MODEL_ALIAS` / `CRGPU_SERVICE_URL`
- `CRGPU_PRESET_ID` / `CRGPU_AUTH_MODE` / `CRGPU_MAX_HOURLY`
- `CRGPU_SECRET_REF`（凭据位置引用，如 `keychain://crgpu/api/crgpu-<name>`，如需读取密钥由你的脚本自行向 Keychain 请求）

完整参考脚本见 [`examples/hooks/post-deploy-example.sh`](examples/hooks/post-deploy-example.sh)。

> **可选内置网关适配器**：如果你本地运行了兼容 New API 的 OpenAI 网关，也可在 `config.toml` 中显式设置 `gateway_type = "new-api"` 与 `new_api_url`，或在命令中附加 `--register-newapi` / `--disable-channel` / `--via-newapi` 按需开启。

---

## 小时账单双层防护与鉴权安全

1. **部署前静态硬拦截 (`validate_hourly_budget`)**：强制校验 `max_instances × hourly_rate <= max_hourly_usd` 与区域内存配额（默认 `40 GiB`），超限即抛出 `BudgetExceededError`（退出码 `2`）并给出预算内替代卡型。
2. **运行时看门狗 (`crgpu guard` / `crgpu wake --watch`)**：达 80% 告警，达小时上限或超 `--auto-sleep` 自动执行 `sleep` 删服停表；遇 `UNKNOWN` 或 `sleep_failed` 自动持续重试，`--once` 返回非零退出码 `5`。
3. **三鉴权模式**：
   - `bearer`（默认）：原生注入 `LLAMA_API_KEY` / `VLLM_API_KEY` / `SGLANG_API_KEY`，零额外延迟。
   - `sidecar`：`ollama` / `custom` 自动升级，注入轻量 Bearer 代理 Sidecar（`+1 vCPU / +512 MiB`）拦截 `/v1/*` 同时放行 `/health`。
   - `iam`：Cloud Run 原生 GCP IAM 身份鉴权。

---

## 实测耗时与基准参考（Real-World Benchmarks）

以下全部为在 GCP `us-central1` 使用 `0.5 × NVIDIA RTX Pro 6000 Blackwell (MIG 2g.48gb, 48 GB VRAM · 10 vCPU · 40 GiB RAM · $1.59/h)` 实机跑出的真实数据。

### 1. 全流程耗时对比（首次从零上线 vs 后续日常使用）

| 阶段 | 轻量多模态：`Gemma-3-4B-IT` (Q6_K 3.19 GB + mmproj 851 MB，AR 6.7 GB) | 大杯多模态：`Qwen3.8-27B-Abliterated` (UD-Q6_K_XL 24.8 GB + mmproj 931 MB，AR 28.4 GB) | 费用说明 |
| :--- | :---: | :---: | :--- |
| **1. `crgpu build`（一次性，Cloud Build `E2_HIGHCPU_8`）** | **3m 42s** | **12m 15s** | `$0.058` / `$0.19`（一次性） |
| **2. 首次 `crgpu deploy`（含首次流式索引 + GPU 调度）** | **2m 28s** | **~4m 50s** | 仅首次新 digest 建索引 |
| **3. 容器内加载进显存（Zstd Image Streaming）** | **5.2 秒**（第 1 次探针即过） | **26.7 秒**（第 4 次探针过） | ~1 GB/s 宿主机流式读取 |
| **4. 端到端 `crgpu test`（`/health` + 401 + `/v1/models` + 对话）** | **~7 秒** | **~10 秒** | — |
| **5. `crgpu sleep`（删服务立刻停表）** | **~5–10 秒** | **~5–10 秒** | 省下 ~10–15 分钟空闲尾费（~$0.27–$0.40） |
| **首次全流程总计（`build` → `deploy` → `test`）** | **~6.5 分钟** | **~17.5 分钟** | 之后复用 AR 镜像，无需再 `build` |

### 2. 挂起后再拉起耗时对比（两种模式）

| 挂起模式 | 挂起方式与空闲费用 | 再次拉起方式 | 实测 / 预期拉起耗时 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **自动缩容（`IDLE_ZERO`）** | 无请求约 **10–15 分钟**后 Cloud Run 自动关停容器（实测 `10m 47s`），算力 `$0/s` | 任意 OpenAI API 请求或 `crgpu wake` 自动唤醒 | 容器加载 **5.2s（4B）/ 26.7s（27B）** + GPU 调度约 10–25s → 合计 **15–30s（4B）/ 40–55s（27B）** | 高频随手用，希望直接发请求自动唤醒 |
| **主动休眠（`crgpu sleep` → `SLEEPING`）** | 5–10 秒内删除 Cloud Run Service 立刻停表，保留 AR 镜像与 Keychain Key | `crgpu wake <name>` 自动复用已索引 AR 镜像重建服务并轮询 `/health` | 含 Service/Revision 重建 + GPU 调度 + 模型加载 → 约 **1–2.5 分钟** | 偶尔重度使用，用完立刻省掉空闲尾费 |

### 3. 真实推理性能与 `crgpu test` 输出样例

| 指标 | `Gemma-3-4B-IT` (Q6_K + mmproj) | `Qwen3.8-27B-Abliterated` (UD-Q6_K_XL + mmproj) |
| :--- | :---: | :---: |
| **显存占用** | ~6.5 GiB / 48 GiB | ~28.0 GiB / 48 GiB（66/66 全层进 GPU + 64K KV） |
| **直连生成吞吐** | **168.4 tok/s**（延迟 `675 ms`） | **29.4 tok/s**（TTFT `1.25s`） |
| **12K 长上下文 Prefill** | — | **2,026.9 tok/s**（12,269 tokens 6.0s 灌入，大海捞针 100% 召回） |
| **多模态识图（`mmproj`）** | **1.11s** 准确识别颜色与图中文字 `48GB OK` | **9.22s** 准确识别空间布局与图中文字 `48GB OK` |
| **静态月存储费（AR）** | ~$0.62 / 月（6.7 GB） | ~$2.79 / 月（28.4 GB） |

```text
╭──────────────── ✅ 端到端验证报告 · gemma3-4b-test ─────────────────╮
│ 目标端点             https://gemma3-4b-test-<hash>-uc.a.run.app     │
│ 1. /health 健康检查  ✅ PASS · 436 ms                               │
│ 2. 未鉴权 401 防护   ✅ PASS · 无 Token 请求已被 401 拦截           │
│ 3. /v1/models 列表   ✅ PASS · 模型列表可访问                       │
│ 4. 对话推理测速      ✅ PASS · 延迟 675 ms · 吞吐 168.4 tok/s       │
│ 回复预览             OK                                             │
╰─────────────────────────────────────────────────────────────────────╯
```

---

## 开发与测试

```bash
# 运行全量自动化测试（全 mock，含 Textual Pilot TUI 交互测试，145 项用例）
uv run pytest -v

# 带覆盖率统计
uv run pytest --cov=crgpu --cov-report=term-missing

# 语法检查
uv run python -m py_compile src/crgpu/*.py
```
