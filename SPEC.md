# `cloudrun-gpu` (`crgpu`) Architecture Specification (v0.2)

## Design Goals
Provide a vendor-neutral, zero-plaintext-secret CLI & full-screen Textual TUI (`crgpu`) to manage serverless LLM/VLM deployments on Google Cloud Run GPU:

1. **Fast Zstd OCI Streaming Builds**: Package HuggingFace GGUF weights (plus optional multimodal `mmproj`) via Cloud Build (`E2_HIGHCPU_8`) into Zstd-compressed OCI images in regional Artifact Registry so Cloud Run Container Image Streaming mounts weights at ~1 GB/s (~5s for 4B, ~27s for 27B).
2. **Pre-Flight Reliability Gates**:
   - Exclude non-LLM diffusion/video repos, split-only repos, standalone draft/MTP/patch/imatrix auxiliary GGUFs, and custom-fork-only quants.
   - Verify HuggingFace permissions (`401`/`403 GatedRepo`/`404`) and inspect leading 128 KB binary GGUF v2/v3 headers (`general.type`, `general.architecture`, `split.count`, `tensor_count >= block_count * 2`) before submitting Cloud Build.
   - Discover live Cloud Run GPU & regional memory quotas via GCP Service Usage / Cloud Quotas v1 APIs and allow direct quota increase requests (`crgpu quota request`).
3. **Hard Hourly Spend Caps & Fast Sleep/Wake**:
   - Static pre-deploy cap enforcement (`max_instances * hourly_rate <= max_hourly_usd`), non-zonal default (~36% GPU cost savings), regional memory quota check, and VRAM OOM guard.
   - Runtime watchdog (`crgpu guard` / `crgpu wake --watch`) with 80% warning and automatic `sleep` (service deletion to stop GPU billing immediately while retaining the AR Zstd image and Keychain secret).
4. **Zero-Plaintext Authentication**:
   - `bearer` (default): 32-byte URL-safe key stored in OS Keychain (`keychain://crgpu/api/crgpu-<name>`), passed via runner env (`LLAMA_API_KEY` / `VLLM_API_KEY` / `SGLANG_API_KEY`).
   - `sidecar`: Automatic multi-container Bearer auth proxy sidecar for runners without native API keys (`ollama`, `custom`).
   - `iam`: Native Cloud Run IAM authentication (`invoker-iam-disabled: false`).
   - HuggingFace gated tokens stored in OS Keychain and synced to GCP Secret Manager via stdin (`--data-file=-`).
5. **Vendor-Neutral Extensibility**:
   - Lifecycle hooks (`post_deploy_hook`, `post_wake_hook`, `post_sleep_hook`) executed safely via `shlex.split` without `shell=True`, receiving only non-sensitive `CRGPU_*` metadata environment variables.
   - Optional OpenAI gateway adapter (`gateway_type = "new-api"`) disabled by default.

## Verified GCP Pricing Reference (`us-central1`, Instance-Based Billing)
- vCPU: `$0.000018 / vCPU-sec` (`$0.0648 / vCPU-hr`)
- Memory: `$0.000002 / GiB-sec` (`$0.0072 / GiB-hr`)
- `l4-24g` (`1x nvidia-l4`, 24 GB VRAM, 4 vCPU, 16 GiB RAM): `~$1.05/h` non-zonal · `~$1.22/h` zonal
- `rtx6000-48g` (`0.5x nvidia-rtx-pro-6000`, 48 GB VRAM, 10 vCPU, 40 GiB RAM, BETA): `~$1.59/h` non-zonal · `~$1.96/h` zonal
- `rtx6000-96g` (`1x nvidia-rtx-pro-6000`, 96 GB VRAM, 20 vCPU, 80 GiB RAM, BETA): `~$3.19/h` non-zonal · `~$3.92/h` zonal
- Artifact Registry Storage: `$0.10 / GB / month` (first 0.5 GB free per billing account)
- Cloud Build (`E2_HIGHCPU_8`): `$0.0156 / minute`

## Module Layout
- `src/crgpu/contracts.py`: Shared dataclasses, enums, exceptions, and engine protocol
- `src/crgpu/models.py`: Local TOML config and atomic JSON state persistence (with secret-leak assertions)
- `src/crgpu/pricing.py`: Hourly/storage pricing, budget cap enforcement, and guard evaluation
- `src/crgpu/perf.py`: Bandwidth-calibrated VRAM, decode/prefill throughput, and cold-load predictor
- `src/crgpu/auth.py`: macOS Keychain secret manager and secret redaction
- `src/crgpu/hf_catalog.py`: Curated & live HuggingFace GGUF catalog, auxiliary/fork filters, and binary GGUF header parser
- `src/crgpu/gcloud.py`: Cloud Build Zstd OCI builder, Cloud Run YAML renderer, Secret Manager sync, and revision log reader
- `src/crgpu/integrations.py`: Safe lifecycle `HookRunner` and optional gateway/inventory adapters
- `src/crgpu/engine.py`: Core orchestration engine, `doctor`, `bootstrap_gcp`, and Cloud Quotas v1 client
- `src/crgpu/ui.py`, `src/crgpu/cli.py`, `src/crgpu/tui.py`, `src/crgpu/tui.tcss`: Rich CLI, Textual TUI, and zero-secret usage snippet renderers
