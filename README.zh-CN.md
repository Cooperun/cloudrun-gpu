# `cloudrun-gpu` (`crgpu`)

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" />
  <img alt="GCP Cloud Run GPU" src="https://img.shields.io/badge/GCP-Cloud%20Run%20GPU-4285F4?logo=googlecloud&logoColor=white" />
  <img alt="Tests" src="https://img.shields.io/badge/Tests-145%20passed-22C55E" />
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-F59E0B" />
</p>

**在 Google Cloud Run GPU 上一键部署、测速、限预算、快速唤醒与立刻停表的无服务器 OpenAI 兼容大模型 CLI & 全屏 Textual 控制台，全程零明文密钥落盘。**

> 浏览搜索 HuggingFace GGUF → 实时显存与 `tok/s` 预测 → 小时账单上限硬拦截 → `<1s` GGUF 二进制头预检 → Cloud Build Zstd 流式镜像构建（~1 GB/s 冷启加载）→ Keychain 零明文鉴权上线 → 自动输出可复制 `curl` / OpenAI 接入样例 → 用完秒级 `sleep` 停计 GPU 费用。

---

## 为什么做 `crgpu`？

在 Cloud Run GPU 上按需跑开源大模型（缩容到 0 算力 `$0/s`）极具性价比，**但裸用官方命令有几个非常痛的坑**：

| 裸用 Cloud Run GPU 的痛点 | `crgpu` 的解法 |
| :--- | :--- |
| **冷启动慢**：GCS FUSE 或普通 gzip 镜像动辄等几分钟 | 通过 Cloud Build 将 GGUF（及可选多模态 `mmproj`）打包为同区域 **Zstd OCI 镜像**，利用 Cloud Run Container Image Streaming 以 **~1 GB/s** 流式加载（4B 实测 **5.2 秒**、27B 实测 **26.7 秒**）。 |
| **空闲尾费浪费**：聊完后容器还要挂着 10–15 分钟才缩零（每次多烧 ~$0.3–$0.4） | **`crgpu sleep`** 秒级删除 Cloud Run 服务立刻停计 GPU/CPU/RAM 费用，同时保留 AR 镜像与 Keychain 密钥；下次 **`crgpu wake`** 按需重建。 |
| **忘关失控账单**：脚本异常或忘了休眠导致账单飙升 | **小时账单双层硬防护**：部署前静态拦截（超预算直接 `BudgetExceededError`）+ 运行时看门狗（`crgpu guard` / `crgpu wake --watch`）到上限或超时自动休眠。 |
| **白等 10 分钟才发现选错文件**：野生仓库混着 `imatrix`、`MTP-draft` 草稿头、差量 `patch`、定制 fork 量化、403 Gated 或 0 配额显卡 | **`<1s` 构建前五重预检**：过滤扩散/辅助/定制 fork 文件、探测 Gated 权限并支持一键网页 Agree、仅拉取前 **128 KB 解析 GGUF 二进制头**（校验张量数 vs 层数、分片数与架构）、实时校验 GPU 配额；若容器启动异常，自动拉取脱敏尾日志并输出 `SIGSEGV` / `OOM` / 内存冷却诊断。 |
| **查配额、提配额要在 GCP 网页翻半天** | **`crgpu quota`** 直接对接 **Google Cloud Quotas v1 API**，一条命令查看审批状态并提交 GPU / 区域内存提额申请（TUI 同样内置弹窗）。 |
| **API Key 明文到处散落**（Shell 历史、YAML、配置文件） | **零明文安全设计**：Bearer Key 存入 macOS Keychain（`keychain://crgpu/api/...`），HF Token 通过标准输入（`--data-file=-`）同步到 GCP Secret Manager，日志、YAML 预览与 `--json` 输出全程自动脱敏。 |

---

## 3 分钟快速上手（只需 1 条引导命令）

> **只需要 1 次必选登录（`gcloud auth login`）**。不需要配 `gcloud auth application-default login`（ADC），公开开源模型**无需** HuggingFace Token，也无需手动去 GCP 网页开 API 或建 Artifact Registry 仓库。详细图文引导见 [`docs/SETUP.md`](docs/SETUP.md)。

**环境要求**：macOS（Keychain 密钥存储；IAM 模式跨平台可用）、Python `>= 3.11`、[`uv`](https://docs.astral.sh/uv/) 与 [`gcloud` CLI](https://cloud.google.com/sdk/docs/install)（`brew install --cask google-cloud-sdk`），以及一个已绑定结算账号的 GCP 项目。

```bash
# 1. 克隆并安装为全局命令
git clone https://github.com/Cooperun/cloudrun-gpu.git
cd cloudrun-gpu
uv tool install --force --editable .

# 2. 首次使用只需跑这一条命令（Google 登录 -> 选项目 -> 自动开 API 与建 AR 仓 -> 可选 HF Token）
crgpu setup

# 3. 启动全屏控制台，挑模型、看显存与 tok/s 预测、一键部署！
crgpu
```

---

## 全屏交互控制台（`crgpu` / `crgpu ui`）

基于 [`Textual`](https://textual.textualize.io/) 构建（参考 `k9s` / `posting` / `harlequin` 键盘交互），三标签分栏布局 + 底部全局异步日志：

```text
┌─ crgpu v0.2.0 · Cloud Run GPU · Serverless Control Plane ─────────────────────────────────┐
│ [1 · Services]  [2 · Deploy Studio]  [3 · Budget & Perf]                                  │
├──────────────────────────────────────────┬────────────────────────────────────────────────┤
│ KPI: project-id (us-central1) │ 上限 $2/h│ 服务: 2 (在线 1 / 休眠 1)                      │
├──────────────────────────────────────────┼────────────────────────────────────────────────┤
│ 托管服务列表 (Space 多选批量休眠)        │ 实时详情与性能预测                             │
│ [✓] my-model   ● RUNNING  rtx6000-48g    │   状态、时价 vs 上限、显存条、预测 tok/s       │
│ [ ] qwen-27b   ○ SLEEP    rtx6000-48g    │   ▸ 🚀 调用与测试样例（默认折叠，点击展开）    │
│                                          │ ────────────────────────────────────────────── │
│                                          │ [Wake] [Sleep] [Test] [Guard] [Refresh] (置底) │
├──────────────────────────────────────────┴────────────────────────────────────────────────┤
│ 实时任务与操作日志（构建进度计时、崩溃诊断、上线后自动输出可复制 curl 与测试命令）        │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

| 工作台 | 核心能力 |
| :--- | :--- |
| **`1 · Services`** | `Space` 多选服务批量休眠；右侧常驻详情与性能估算 + **默认折叠的调用/测试样例**（底部操作按钮常驻置底绝不遮挡）；单键异步 `Wake / Sleep / Test / Guard / Refresh`。 |
| **`2 · Deploy Studio`** | 7 类开源 GGUF 精选+实时榜与 `/` 即搜；自动解析精确单文件量化体积与 `mmproj`；卡型单选框自动标注实时 **`✓有配额 / ✗无配额`**；光标每移动一行实时刷新显存条、预测 `tok/s` 与冷启耗时，超预算/OOM/无配额前置拦截或一键申请配额。 |
| **`3 · Budget & Perf`** | 跨 `l4-24g` / `rtx6000-48g` / `rtx6000-96g` 横向对比小时价、显存适配、生成/Prefill 吞吐与 Zstd 冷启耗时。 |

### 快捷键一览

| 快捷键 | 功能 |
| :---: | :--- |
| `1` / `2` / `3` | 一键切换 `Services` / `Deploy Studio` / `Budget & Perf` |
| `↑` / `↓` | 切换选中行，右侧实时刷新服务详情或选模性能/显存预测 |
| `Space` | 在 `Services` 表中勾选/取消勾选服务（配合 `s` 批量休眠） |
| `w` / `s` / `t` / `g` / `r` | 后台异步执行 **Wake / Sleep / Test / Guard / Refresh** |
| `/` | 任意页面直接聚焦到 HuggingFace GGUF 搜索框 |
| `c` | 打开 **Google Cloud 鉴权与初始化引导**（8 项体检、浏览器登录、一键建仓库） |
| `h` | 打开 **HuggingFace 登录授权弹窗**（配置 Read Token 解锁 `🔒` Gated 仓库） |
| `k` | 打开 **GCP 配额申请弹窗**（直接调 Cloud Quotas v1 API 提额，或一键切换可用卡型） |
| `q` | 退出控制台（在输入框打字时自动屏蔽） |

---

## GPU 卡型计费与真实云端实测基准（`us-central1`）

> 按 Cloud Run 实例计费：vCPU `$0.0648/vCPU-h`，内存 `$0.0072/GiB-h`。默认关闭区域冗余（`--no-zonal`），省约 **36%** GPU 费；Artifact Registry 存储 `$0.10/GB/月`（首 0.5 GB 免费）；Cloud Build（`E2_HIGHCPU_8`）`$0.0156/分钟`。

| 卡型 ID | GPU · 显存 · 带宽 | CPU / 内存 | 非冗余时价（默认） | 区域冗余时价 | 阶段 | 适用规模 |
| :--- | :--- | :---: | ---: | ---: | :---: | :--- |
| `l4-24g` | `1x nvidia-l4` · 24 GB · 300 GB/s | 4 vCPU / 16 GiB | **~$1.05/h** | ~$1.22/h | GA | 4B–14B Q4/Q8 · 27B Q4 |
| `rtx6000-48g` | `0.5x nvidia-rtx-pro-6000` · 48 GB · ~799 GB/s | 10 vCPU / 40 GiB | **~$1.59/h** | ~$1.96/h | BETA | 27B–32B Q6/Q8 · MoE · 70B Q4 |
| `rtx6000-96g` | `1x nvidia-rtx-pro-6000` · 96 GB · 1,597 GB/s | 20 vCPU / 80 GiB | **~$3.19/h** | ~$3.92/h | BETA | 70B Q6/Q8 · 120B+ 大模型 |

### 5 款不同架构真实实机端到端实测（`rtx6000-48g`, `us-central1`, `llama.cpp` CUDA Blackwell）

| 模型 | 量化与体积 | 多模态 (`mmproj`) | 仓库类型 | Zstd 构建费 | 实测吐字速度 | 实测亮点 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Gemma-3-4B-IT` | `Q6_K` (3.2 GB) | ✅ 851 MB | 公开 | ~$0.058 | **168.4 tok/s** | 容器内加载 **5.2 秒** · 识图 1.11s |
| `Qwen3-VL-4B-Instruct` | `Q4_K_M` (2.5 GB) | ✅ 840 MB | 公开 | ~$0.049 | **30.7 tok/s** | 首次部署 **50 秒**全流程上线 |
| `Ternary-Bonsai-2.5-27B` | `Q2_0` (7.7 GB) | ✅ 930 MB | 公开 | ~$0.099 | **70.3 tok/s** | **28 秒**上线 · 自动跳过 fork 专用 `PTQ1_0` |
| `Inkling-2-Mini-Abliterated` | `Mix-12G` (11.6 GB) / `UD-Q4_K_XL` (17.6 GB) | MoE 文本 | Gated & 公开 | ~$0.117 | **76–98 tok/s** | 128×1.8B `inkling2_loop` 新架构实测通 |
| `Qwen3.8-27B-Abliterated` | `UD-Q6_K_XL` (24.8 GB) | ✅ 931 MB | 公开 | ~$0.19 | **29.4 tok/s** | 加载 **26.7 秒** · 12K Prefill **2,027 tok/s** · 28.0 GiB 显存 |

---

## 构建前五重预检与配额直申

每次点击部署或运行 `crgpu build` 前，自动执行五道零成本安全闸门：

1. **目录与量化过滤**：自动排除生图/视频扩散仓库、纯分片仓库、独立辅助文件（`imatrix` / `MTP-draft` / `mtp-*` / `dspark-*` / 差量 `patch` / `engram`）及官方 `llama.cpp` 不支持的定制 fork 量化（`PTQ1_0` / `PQ2_0` / `NariQ`）。
2. **`<1s` Gated 权限预检**：通过 `HEAD` 提前识别 `401`（未登录）与 `403 GatedRepo`（未在网页点 Agree），弹窗一键跳转协议页并即时复验。
3. **`<1s` GGUF 二进制头校验**：仅通过 HTTP `Range` 拉取文件前 **128 KB** 解析 GGUF v2/v3 元数据，拦截伪装成正常权重的补丁、残缺草稿头（`tensor_count < block_count * 2`）、未命名分片（`split.count > 1`）与非文本架构。
4. **实时配额检查 + CLI/TUI 一键提额**：直接调用 Google Cloud Quotas v1 API 查询并提交申请：
   ```bash
   crgpu quota                                # 查看当前区域 GPU 与内存配额及审批状态
   crgpu quota request l4-24g --value 3       # 申请 3 张 NVIDIA L4 非冗余配额
   crgpu quota request memory --value 80      # 将区域总内存从 40 GiB 申请提到 80 GiB
   crgpu quota request l4-24g --dry-run       # 仅预演 API 请求体，不实际提交
   ```
5. **自动崩溃与冷却期诊断**：若 Cloud Run 启动失败，自动拉取脱敏容器尾日志并给出中文诊断提示（`SIGSEGV`、`OOM`、架构不支持、40 GiB 区域内存删服后 3–5 分钟冷却提示并自动清理新建失败空壳）。

---

## 全部 CLI 子命令速查

所有子命令均支持非交互参数及 `--json` 纯净机器可读输出。

### 1. 引导、体检与配额 (`setup` / `doctor` / `gcp-login` / `quota`)
```bash
crgpu setup                       # 新手一站式 3 步引导（登录 -> 选项目建仓 -> 可选 HF）
crgpu setup --no-browser          # 远程 SSH / 无浏览器环境
crgpu doctor                      # 8 项全量体检（gcloud、登录、项目、结算、API、AR、GPU 配额、HF）
crgpu gcp-login --reauth          # 重登或切换 GCP 项目
crgpu quota                       # 查看实时 GPU / 内存配额与提额审批进度
crgpu quota request l4-24g -v 3   # 直接向 GCP 提交 GPU 或内存提额申请
```

### 2. 选模、HF 授权与性能预测 (`catalog` / `search` / `hf-login` / `presets` / `predict`)
```bash
crgpu catalog --category coding   # 分类热门 GGUF（🔒 标出需登录授权的 Gated 仓库）
crgpu search qwen3                # 实时搜索 HuggingFace GGUF
crgpu hf-login                    # 绑定 HF Read Token（Keychain + GCP Secret Manager，零明文）
crgpu presets --max-hourly 2.0    # 查看全部 GPU 卡型小时单价与预算匹配
crgpu predict --size-gb 24.8 --mmproj-gb 0.93 --ctx-size 65536 --model "Qwen3.8-27B" --max-hourly 2.0
```

### 3. 构建、部署与完整生命周期 (`build` / `deploy` / `test` / `sleep` / `wake` / `guard` / `status`)
```bash
# 从 HuggingFace GGUF 构建 Zstd 流式镜像（支持 --dry-run 预览 YAML）
crgpu build \
  --name gemma3-4b \
  --hf unsloth/gemma-3-4b-it-GGUF \
  --gguf gemma-3-4b-it-Q6_K.gguf \
  --mmproj mmproj-F16.gguf \
  --tag q6k

# 部署上线（强制小时上限校验，上线后自动打印可复制调用样例）
crgpu deploy \
  --name gemma3-4b \
  --image gemma3-4b:q6k \
  --gpu rtx6000-48g \
  --max-hourly 2.0 \
  --auto-sleep 30 \
  --ctx-size 32768 \
  --yes

# 端到端验证（/health + 401 防护 + /v1/models + 对话测速 + 调用样例）
crgpu test gemma3-4b --prompt "用一句话介绍你自己" --max-tokens 128

# 立刻删服停计 GPU 费（保留 AR 镜像与 Keychain 密钥）
crgpu sleep gemma3-4b --yes

# 按需唤醒并可选挂载实时账单看门狗
crgpu wake gemma3-4b --timeout 180 --watch --interval 30

# 定时/持续看守（--once 适合 cron / launchd；--json 输出 JSONL）
crgpu guard --once

# 查看所有纳管服务状态与累计会话费用（--offline 不触发远端查询）
crgpu status
```

---

## 鉴权安全与通用生命周期 Hook

- **三鉴权模式（零明文落盘）**：
  - `bearer`（默认）：自动生成 32 字节随机 Key 写入 macOS Keychain（`keychain://crgpu/api/crgpu-<name>`），通过匿名管道注入 `LLAMA_API_KEY` / `VLLM_API_KEY` / `SGLANG_API_KEY`。
  - `sidecar`：`ollama` / `custom` 自动升级，注入轻量 Bearer 代理 Sidecar 拦截 `/v1/*` 同时放行 `/health`。
  - `iam`：Cloud Run 原生 GCP IAM 身份鉴权。
- **厂商中立生命周期 Hook**：在 `~/.config/crgpu/config.toml` 配置 `post_deploy_hook` / `post_wake_hook` / `post_sleep_hook`，以 `shlex.split`（禁用 `shell=True`）安全执行任意脚本（对接 LiteLLM、Open WebUI、New API、飞书/Slack 通知等），仅传非敏感 `CRGPU_*` 元数据环境变量，**绝不暴露明文 API Key**。参考示例：[`examples/hooks/post-deploy-example.sh`](examples/hooks/post-deploy-example.sh)。

---

## 开发与测试

```bash
# 安装开发依赖并运行全量 145 项单元与 Textual Pilot 交互测试（全 mock，零云端费用）
uv sync --extra dev
uv run pytest -v

# 带覆盖率报告
uv run pytest --cov=crgpu --cov-report=term-missing
```

---

## 开源协议

MIT License — 详见 [`LICENSE`](LICENSE)。
