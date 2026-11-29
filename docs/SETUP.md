# `crgpu` 3 分钟零门槛上手与鉴权指南

很多人第一次用 Google Cloud + HuggingFace 部署大模型时，最怕“要装一堆工具、登好几个账号、在控制台点十几个菜单”。

**在 `crgpu` 里，这些全部被收敛成 1 条命令：`crgpu setup`。**

---

## 一眼看懂：到底哪些要配，哪些完全不用配？

| 类别 | 项目 | 是否需要 | 说明 |
| :---: | :--- | :---: | :--- |
| **唯一必选** | **Google Cloud 登录 (`gcloud auth login`)** | **✅ 必选（1 次）** | `crgpu setup` 会自动检测你本机是否已登录；未登录时拉起浏览器点一次同意即可，之后自动选项目、开 API、建镜像仓。 |
| **按需可选** | **HuggingFace Read Token** | **⚪ 可选** | **90%+ 开源 GGUF 模型免登录直接部署**。只有带 `🔒` 标记的 Gated 仓库（如 Llama / Gemma 官方仓、部分社区协议仓）才需要；随时在 TUI 按 `h` 或运行 `crgpu hf-login` 补配即可。 |
| **完全不用** | `gcloud auth application-default login` (ADC) | **❌ 不需要** | ADC 是给 Python/Terraform SDK 用的；`crgpu` 直接走 `gcloud` CLI，**不需要**配 ADC。 |
| **完全不用** | 手动去 GCP 控制台开 API / 建 AR 仓库 | **❌ 不需要** | `crgpu setup` 自动开启 Cloud Run / Cloud Build / Artifact Registry / Secret Manager 并自动创建镜像仓与 GHCR 代理仓。 |
| **完全不用** | 手动生成/粘贴模型 API Key | **❌ 不需要** | 每次部署自动生成 32 字节随机 Key 写入本机 macOS Keychain，本地配置与日志全程零明文。 |
| **完全不用** | 外部网关（New API / LiteLLM）或资产台账 | **❌ 不需要** | 核心开箱即用；部署完直接返回标准 OpenAI 兼容端点，需要对接外部系统时再按需配 `post_deploy_hook`。 |

---

## 3 分钟完整步骤

### 第 1 步：准备环境（只需做一次）

```bash
# 1. 安装 Google Cloud CLI（如已安装可跳过）
brew install --cask google-cloud-sdk

# 2. 安装 crgpu（要求 Python >= 3.11 与 uv）
git clone https://github.com/Cooperun/cloudrun-gpu.git
cd cloudrun-gpu
uv tool install --force --editable .
```

> **前置条件**：你需要有一个已关联有效结算账号（Billing Account）的 GCP 项目（新注册 GCP 通常送 `$300` 免费试用金）。

---

### 第 2 步：运行一条命令完成全部鉴权与云端初始化

```bash
crgpu setup
```

它会按 3 步自动帮你搞定（如果本机已经有代理、`gcloud` 登录态或 `huggingface-cli` 缓存，全部自动复用）：

1. **`[1/3]` Google 账号登录**：已登录自动跳过；未登录则弹出浏览器完成 Google OAuth（远程 SSH 无浏览器加 `--no-browser`）。
2. **`[2/3]` 选 GCP 项目 & 自动初始化**：列出你有权访问的 GCP 项目直接选号、确认默认小时账单上限（回车默认 `$2.00/h`），然后自动开启必需的 4 个 GCP API 并创建同区域 Artifact Registry 镜像仓与 GHCR 代理仓。
3. **`[3/3]` HuggingFace 授权（可选）**：**直接回车跳过**即可开始部署全部公开模型；如果本机已有 `HF_TOKEN` 或 `~/.cache/huggingface/token`，会问你是否一键复用并安全同步至 GCP Secret Manager。

看到最后的 `crgpu doctor` 表格里 Google Cloud 项全部为 `✅ OK`，就完全就绪了！

---

### 第 3 步：启动全屏控制台部署第一个模型

```bash
crgpu
```

1. 按 **`2`** 进入 `Deploy Studio`（选分类或按 `/` 搜索任意 HuggingFace GGUF）。
2. 上下键选中模型与量化档位，右侧**实时看到显存占用条、预测 `tok/s`、冷启时间与小时单价**。
3. 点 **`构建并部署`** → 弹窗核对无误点确认 → 底部全局日志区实时显示进度与耗时。
4. 用完回到 `1 · Services` 选中服务按 **`s`** 立刻停表（或开启 `crgpu guard` / `crgpu wake --watch` 到点自动休眠）。

---

## 常见问题（FAQ）

### Q1：`gcloud auth login` 和 `gcloud auth application-default login` 有啥区别？
- `gcloud auth login` 存的是 CLI 凭据（`~/.config/gcloud/credentials.db`），**`crgpu` 只用这个**。
- `gcloud auth application-default login`（ADC）存的是代码 SDK 凭据（`application_default_credentials.json`），只有在你自己写 Python/Go SDK 代码或跑 Terraform 时才需要，用 `crgpu` 完全不用管它。

### Q2：遇到带 `🔒` 标记的模型构建报 401 怎么办？
1. 在浏览器打开该模型的 HuggingFace 页面，点一下 **Agree / Request Access** 同意许可协议；
2. 前往 [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) 创建一个 **Read** 权限 Token；
3. 在 `crgpu` 终端里按 **`h`**（或命令行跑 `crgpu hf-login`）粘贴即可——Token 会写入本机 Keychain 并通过标准输入同步到 GCP Secret Manager，YAML 与日志全程零明文。

### Q3：国内网络需要代理怎么办？
只要你的终端已设置 `HTTPS_PROXY`（如 `http://127.0.0.1:7890`），`crgpu setup` 会自动探测并写入 `~/.config/crgpu/config.toml`；也可以随时通过 `crgpu init --proxy http://127.0.0.1:7890 --yes` 手动更新。

### Q4：怎么随时检查环境哪里没配好？
运行 **`crgpu doctor`**（或在 TUI 里按 **`c`**），8 项状态（含实时 Cloud Run GPU 配额）和对应修复命令一目了然。

### Q5：遇到某张显卡配额为 0（如 `l4-24g`）或区域内存上限不够怎么办？
无需手动去 GCP 网页翻配额表，直接在命令行申请即可（自动走 Google Cloud Quotas v1 API）：
```bash
crgpu quota                             # 查看当前区域 GPU / 内存配额与审批状态
crgpu quota request l4-24g --value 3    # 申请 3 张 NVIDIA L4 非冗余配额
crgpu quota request memory --value 80   # 将区域总内存从 40 GiB 申请提到 80 GiB
```
在全屏 TUI 里遇到无配额拦截时，按钮也会自动变为 **`申请该卡配额`**（或随时按 **`k`**），弹窗里可直接提交 API 申请或一键切换到当前已有配额的卡型。
