# `cloudrun-gpu` (`crgpu`)

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" />
  <img alt="GCP Cloud Run GPU" src="https://img.shields.io/badge/GCP-Cloud%20Run%20GPU-4285F4?logo=googlecloud&logoColor=white" />
  <img alt="Tests" src="https://img.shields.io/badge/Tests-145%20passed-22C55E" />
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-F59E0B" />
</p>

**Deploy, benchmark, cap, wake, and sleep serverless OpenAI-compatible LLMs & VLMs on Google Cloud Run GPU — from one keyboard-driven Textual TUI or scriptable CLI, with zero plaintext secrets on disk.**

> Browse HuggingFace GGUF models → predict VRAM & `tok/s` → enforce hourly spend caps → validate GGUF binary headers in `<1s` → build Zstd streaming OCI images (~1 GB/s cold load) → deploy with OS Keychain auth → print copy-ready `curl` / OpenAI client snippets → `sleep` in seconds to stop GPU billing immediately.

---

## Why `crgpu`?

Running open-weight LLMs on Cloud Run GPU is remarkably cheap when scaled to zero, **until you hit the sharp edges**:

| Pain Point on Raw Cloud Run GPU | How `crgpu` Solves It |
| :--- | :--- |
| **Slow cold starts** from GCS FUSE or standard gzip images (minutes) | Packages GGUF (+ `mmproj`) via Cloud Build into **Zstd OCI images** in regional Artifact Registry — Cloud Run Container Image Streaming mounts weights at **~1 GB/s** (**5.2s** for 4B, **26.7s** for 27B). |
| **10–15 min idle billing tail** after every chat session (~$0.30–$0.40 wasted per burst) | **`crgpu sleep`** deletes the Cloud Run service in seconds to stop GPU/CPU/RAM billing immediately while retaining the AR image and Keychain key; **`crgpu wake`** recreates it on demand. |
| **Runaway GPU bills** if a script or forgotten instance stays hot | **Two-layer hard hourly spend cap**: static pre-deploy block (`BudgetExceededError`) + runtime watchdog (`crgpu guard` / `crgpu wake --watch`) that auto-sleeps at cap or timeout. |
| **Wasted 10-min builds** on broken GGUFs (`imatrix`, `MTP-draft`, delta `patch`, fork-only quants, 403 gated repos, or zero GPU quota) | **`<1s` pre-flight gate**: filters non-LLM/auxiliary/fork-only files, probes HF gated access, reads the **first 128 KB binary GGUF header** (`tensor_count` vs `block_count`, `split.count`, `arch`), checks live GPU quotas, and automatically surfaces Cloud Run crash logs (`SIGSEGV` / `OOM` / quota cooldown) on startup failure. |
| **Painful GCP quota hunting** in the web console | **`crgpu quota`** lists live GPU & memory quotas and submits quota increase requests directly via the **Google Cloud Quotas v1 API** (CLI + TUI modal). |
| **Plaintext API keys** scattered across shell history, YAML, and configs | **Zero-plaintext design**: Bearer keys live in macOS Keychain (`keychain://crgpu/api/...`), HuggingFace tokens sync to GCP Secret Manager via `stdin` (`--data-file=-`), and all logs, YAML previews, and `--json` outputs redact secrets automatically. |

---

## 3-Minute Quick Start

> **Only 1 mandatory login (`gcloud auth login`).** You do **not** need `gcloud auth application-default login` (ADC), you do **not** need a HuggingFace token for public open-weight models, and you do **not** need to manually enable GCP APIs or create Artifact Registry repos.

**Prerequisites**: macOS (for Keychain credential storage; IAM mode works cross-platform), Python `>= 3.11`, [`uv`](https://docs.astral.sh/uv/), and [`gcloud` CLI](https://cloud.google.com/sdk/docs/install) (`brew install --cask google-cloud-sdk`) with a billing-enabled GCP project.

```bash
# 1. Clone and install `crgpu` globally
git clone https://github.com/Cooperun/cloudrun-gpu.git
cd cloudrun-gpu
uv tool install --force --editable .

# 2. One-command onboarding: Google login -> pick project -> enable APIs & AR repos -> optional HF token
crgpu setup

# 3. Launch the full-screen interactive console
crgpu
```

> Detailed walkthrough & FAQ (Chinese): [`docs/SETUP.md`](docs/SETUP.md)

---

## Full-Screen Interactive TUI (`crgpu` / `crgpu ui`)

Inspired by `k9s`, `posting`, and `harlequin`, `crgpu` provides a three-tab reactive [`Textual`](https://textual.textualize.io/) workspace with a persistent global activity log:

```text
┌─ crgpu v0.2.0 · Cloud Run GPU · Serverless Control Plane ─────────────────────────────────┐
│ [1 · Services]  [2 · Deploy Studio]  [3 · Budget & Perf]                                  │
├──────────────────────────────────────────┬────────────────────────────────────────────────┤
│ KPI: project-id (us-central1) │ Cap $2/h │ Services: 2 (1 running / 1 sleeping)           │
├──────────────────────────────────────────┼────────────────────────────────────────────────┤
│ Managed Services (Space to multi-select) │ Live Inspector & Perf Estimate                 │
│ [✓] my-model   ● RUNNING  rtx6000-48g    │   Status, $/h vs Cap, VRAM bar, tok/s          │
│ [ ] qwen-27b   ○ SLEEP    rtx6000-48g    │   ▸ 🚀 Call & Test Snippets (collapsed)        │
│                                          │ ────────────────────────────────────────────── │
│                                          │ [Wake] [Sleep] [Test] [Guard] [Refresh] (pin)  │
├──────────────────────────────────────────┴────────────────────────────────────────────────┤
│ Live Activity Log (build progress, elapsed timer, crash diagnostics, copy-ready curl)     │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

| Tab | What You Can Do |
| :--- | :--- |
| **`1 · Services`** | Multi-select services (`Space`) for batch `Sleep`, inspect live cost & calibrated `tok/s`, expand copy-ready `curl` / OpenAI client snippets (collapsed by default above pinned action buttons), and trigger async `Wake / Sleep / Test / Guard / Refresh`. |
| **`2 · Deploy Studio`** | Browse 7 curated + live HuggingFace GGUF categories or press `/` to search; inspect exact single-file quant sizes & `mmproj`; see live GPU quota badges (`✓` / `✗`) on each preset; watch real-time VRAM bar, `tok/s`, cold-start estimate, and budget guard update as you move the cursor. |
| **`3 · Budget & Perf`** | Compare `l4-24g`, `rtx6000-48g`, and `rtx6000-96g` side by side across hourly cost, VRAM fit, decode/prefill throughput, and Zstd cold-load latency. |

### Keyboard Shortcuts

| Key | Action |
| :---: | :--- |
| `1` / `2` / `3` | Switch between `Services`, `Deploy Studio`, and `Budget & Perf` |
| `↑` / `↓` | Navigate rows (updates live inspector / VRAM & `tok/s` telemetry in real time) |
| `Space` | Toggle multi-select checkbox on a service |
| `w` / `s` / `t` / `g` / `r` | Run **Wake / Sleep / Test / Guard / Refresh** asynchronously |
| `/` | Jump to HuggingFace GGUF search box from any tab |
| `c` | Open **GCP Auth & Bootstrap** modal (doctor check, browser login, API/AR setup) |
| `h` | Open **HuggingFace Auth** modal (unlock `🔒` gated repos via Keychain + Secret Manager) |
| `k` | Open **GCP Cloud Quotas** modal (request GPU/memory quota via API or 1-click switch card) |
| `q` | Quit (safely ignored while typing in input fields) |

---

## GPU Presets & Real-World Benchmarks (`us-central1`)

> Instance-based billing (`us-central1`): vCPU `$0.0648/vCPU-h`, RAM `$0.0072/GiB-h`. GPU zonal redundancy is **disabled by default (`--no-zonal`)**, saving **~36%** on GPU cost. Artifact Registry storage is `$0.10/GB/month` (first 0.5 GB free); Cloud Build (`E2_HIGHCPU_8`) is `$0.0156/min`.

| Preset ID | Accelerator · VRAM · Bandwidth | CPU / RAM | Hourly (Non-Zonal) | Hourly (Zonal) | Stage | Sweet Spot |
| :--- | :--- | :---: | ---: | ---: | :---: | :--- |
| `l4-24g` | `1x nvidia-l4` · 24 GB · 300 GB/s | 4 vCPU / 16 GiB | **~$1.05/h** | ~$1.22/h | GA | 4B–14B Q4/Q8 · 27B Q4 |
| `rtx6000-48g` | `0.5x nvidia-rtx-pro-6000` · 48 GB · ~799 GB/s | 10 vCPU / 40 GiB | **~$1.59/h** | ~$1.96/h | BETA | 27B–32B Q6/Q8 · MoE · 70B Q4 |
| `rtx6000-96g` | `1x nvidia-rtx-pro-6000` · 96 GB · 1,597 GB/s | 20 vCPU / 80 GiB | **~$3.19/h** | ~$3.92/h | BETA | 70B Q6/Q8 · 120B+ models |

### Measured End-to-End Performance (`rtx6000-48g`, `us-central1`, `llama.cpp` CUDA Blackwell)

| Model | Quant & Size | Multimodal (`mmproj`) | Auth Source | Zstd Build Cost | Measured Decode | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Gemma-3-4B-IT` | `Q6_K` (3.2 GB) | ✅ 851 MB | Public | ~$0.058 | **168.4 tok/s** | **5.2s** container cold load · 1.11s vision OCR |
| `Qwen3-VL-4B-Instruct` | `Q4_K_M` (2.5 GB) | ✅ 840 MB | Public | ~$0.049 | **30.7 tok/s** | **50s** first deploy end-to-end |
| `Ternary-Bonsai-2.5-27B` | `Q2_0` (7.7 GB) | ✅ 930 MB | Public | ~$0.099 | **70.3 tok/s** | **28s** deploy · auto-skips fork-only `PTQ1_0` |
| `Inkling-2-Mini-Abliterated` | `Mix-12G` (11.6 GB) / `UD-Q4_K_XL` (17.6 GB) | Text MoE | Gated & Public | ~$0.117 | **76–98 tok/s** | `inkling2_loop` 128×1.8B MoE |
| `Qwen3.8-27B-Abliterated` | `UD-Q6_K_XL` (24.8 GB) | ✅ 931 MB | Public | ~$0.19 | **29.4 tok/s** | **26.7s** cold load · **2,027 tok/s** 12K prefill · 28.0 GiB VRAM |

---

## Pre-Flight Reliability & Quota Management

Before spending a minute or a cent on Cloud Build or Cloud Run, `crgpu` enforces five automated safety gates:

1. **Catalog & Quant Hygiene**: Filters out diffusion/video repos (`text-to-image`, `image-to-video`, `diffusers`), split-only repos, standalone auxiliary files (`imatrix`, `MTP-draft`, `mtp-*`, `dspark-*`, delta `patch`, `engram`), and custom-fork-only quants (`PTQ1_0`, `PQ2_0`, `NariQ`).
2. **`<1s` Gated Access Probe**: Sends an authenticated `HEAD` check to catch `401` (missing token) and `403 GatedRepo` (license agreement not yet accepted on HuggingFace) with a 1-click browser Agree flow.
3. **`<1s` Binary GGUF Header Verification**: Downloads only the first **128 KB** via HTTP `Range` and parses GGUF v2/v3 metadata to reject disguised delta patches, draft heads (`tensor_count < block_count * 2`), `general.type=imatrix`, unnamed split shards (`split.count > 1`), and non-LLM architectures (`wan`, `dflash`, `clip`).
4. **Live GPU & Memory Quota Gate + Direct API Requests**: Discovers live Cloud Run quotas and lets you request increases straight from the terminal via Google Cloud Quotas v1:
   ```bash
   crgpu quota                                # List GPU & regional memory quotas + approval status
   crgpu quota request l4-24g --value 3       # Request 3x NVIDIA L4 (non-zonal) via Cloud Quotas v1
   crgpu quota request memory --value 80      # Raise regional memory from 40 GiB -> 80 GiB
   crgpu quota request l4-24g --dry-run       # Preview exact API payload without submitting
   ```
5. **Automatic Crash & Cooldown Diagnostics**: When a Cloud Run revision fails startup, `crgpu` automatically fetches and redacts the tail revision logs and appends an actionable diagnosis (`SIGSEGV`, `OOM`, unsupported architecture, or 40 GiB regional memory post-delete cooldown + orphan shell cleanup).

---

## CLI Command Reference

Every command supports non-interactive flags and `--json` for clean, ANSI-free automation.

### 1. Setup, Diagnostics & Quotas
```bash
crgpu setup                       # Guided 3-step onboarding (Google login, project/API/AR bootstrap, optional HF)
crgpu setup --no-browser          # Headless / SSH environments
crgpu doctor                      # 8-point audit (gcloud, auth, project, billing, APIs, AR repos, GPU quotas, HF)
crgpu gcp-login --reauth          # Re-authenticate or switch GCP project
crgpu quota                       # Show live Cloud Run GPU & memory quotas + pending requests
crgpu quota request l4-24g -v 3   # Submit a quota increase directly via Cloud Quotas v1 API
```

### 2. Discover Models, Authenticate HuggingFace & Predict Performance
```bash
crgpu catalog --category coding   # Curated + live HF GGUF models (🔒 marks gated repos)
crgpu search qwen3                # Live HuggingFace GGUF search (--sort downloads / --json)
crgpu hf-login                    # Store HF Read Token in Keychain + sync to GCP Secret Manager via stdin
crgpu presets --max-hourly 2.0    # Inspect GPU presets & hourly pricing
crgpu predict --size-gb 24.8 --mmproj-gb 0.93 --ctx-size 65536 --model "Qwen3.8-27B" --max-hourly 2.0
```

### 3. Build, Deploy & Full Lifecycle
```bash
# Build a Zstd OCI image from HuggingFace GGUF (+ optional mmproj)
crgpu build \
  --name gemma3-4b \
  --hf unsloth/gemma-3-4b-it-GGUF \
  --gguf gemma-3-4b-it-Q6_K.gguf \
  --mmproj mmproj-F16.gguf \
  --tag q6k

# Deploy with hard hourly cap & automatic Bearer Keychain auth (prints copy-ready curl snippets on success)
crgpu deploy \
  --name gemma3-4b \
  --image gemma3-4b:q6k \
  --gpu rtx6000-48g \
  --max-hourly 2.0 \
  --auto-sleep 30 \
  --ctx-size 32768 \
  --yes

# End-to-end verification (/health + 401 auth guard + /v1/models + chat tok/s + usage snippets)
crgpu test gemma3-4b --prompt "Explain quantum tunneling in one sentence." --max-tokens 128

# Stop GPU billing immediately (keeps AR Zstd image & Keychain key)
crgpu sleep gemma3-4b --yes

# Recreate / wake on demand (optionally attach runtime spend watchdog)
crgpu wake gemma3-4b --timeout 180 --watch --interval 30

# Watchdog for cron / launchd (auto-sleeps services exceeding hourly cap or auto-sleep window)
crgpu guard --once

# Inspect all managed services (use --offline to skip live GCP calls)
crgpu status
```

---

## Authentication, Security & Lifecycle Hooks

### Three Auth Modes (Zero Plaintext on Disk or Logs)
- **`bearer` (default)**: Auto-generates a 32-byte URL-safe key, stores it in OS Keychain (`keychain://crgpu/api/crgpu-<name>`), and injects `LLAMA_API_KEY` / `VLLM_API_KEY` / `SGLANG_API_KEY` over an anonymous stdin pipe into `gcloud run services replace`.
- **`sidecar`**: Automatically enabled for runners without native API keys (`ollama`, `custom`), injecting a lightweight Bearer proxy sidecar (`+1 vCPU / +512 MiB`) that protects `/v1/*` while leaving `/health` reachable for Cloud Run startup probes.
- **`iam`**: Native Cloud Run IAM authentication (`invoker-iam-disabled: false`).

### Vendor-Neutral Lifecycle Hooks
Connect `crgpu` to LiteLLM, Open WebUI, Slack, Discord, or any internal gateway without modifying code. Configure executable hooks in `~/.config/crgpu/config.toml`:

```toml
post_deploy_hook = "/path/to/your-hook.sh"
post_wake_hook = "/path/to/your-hook.sh"
post_sleep_hook = "/path/to/your-hook.sh"
```

Hooks run safely via `shlex.split` (`shell=False`) and receive only non-sensitive metadata (`CRGPU_EVENT`, `CRGPU_SERVICE_NAME`, `CRGPU_MODEL_ALIAS`, `CRGPU_SERVICE_URL`, `CRGPU_PRESET_ID`, `CRGPU_AUTH_MODE`, `CRGPU_MAX_HOURLY`, `CRGPU_SECRET_REF` — **never raw API keys**). See [`examples/hooks/post-deploy-example.sh`](examples/hooks/post-deploy-example.sh).

---

## Architecture & Development

```text
src/crgpu/
 ├── tui.py / tui.tcss   Full-screen 3-tab Textual TUI & modals (Confirm / HF / GCP / Quota)
 ├── cli.py              Typer CLI, setup wizard, quota subcommands, --json automation
 ├── ui.py               Rich tables, budget cards, zero-secret curl/OpenAI usage snippets
 ├── hf_catalog.py       HF GGUF catalog, auxiliary/fork filters, 128KB binary header parser
 ├── engine.py           Orchestration core, doctor, bootstrap, Cloud Quotas v1 client
 ├── gcloud.py           Cloud Build Zstd OCI builder, Cloud Run YAML, Secret Manager, log tail
 ├── perf.py             Bandwidth-calibrated VRAM / tok/s / cold-load predictor
 ├── pricing.py          us-central1 pricing, hard hourly cap gate, guard evaluation
 ├── auth.py             macOS Keychain storage & secret redaction
 ├── models.py           TOML config & atomic JSON state store (with secret assertions)
 ├── integrations.py     Safe HookRunner & optional gateway adapters
 └── contracts.py        Shared dataclasses, enums, exceptions, and protocol
```

```bash
# Install dev dependencies & run all 145 unit + Textual Pilot TUI tests (fully mocked, no GCP cost)
uv sync --extra dev
uv run pytest -v

# With coverage
uv run pytest --cov=crgpu --cov-report=term-missing
```

---

## License

MIT — see [`LICENSE`](LICENSE).
