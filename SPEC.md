# `cloudrun-gpu` (`crgpu`) Architecture & Frozen Specification

## Goal
Package the verified GCP Cloud Run GPU deployment workflow into a clean, pure-CLI Python tool (`crgpu`) supporting:
1. **Image or HuggingFace input**: Deploy an existing Artifact Registry / external Docker image in ~30s, or build a Zstd-compressed OCI image from HuggingFace GGUF (+ optional `mmproj`) via Cloud Build (`E2_HIGHCPU_8`) so Cloud Run Container Image Streaming achieves ~1 GB/s (~27s cold start).
2. **GPU preset selection**: `l4-24g` (24 GB), `rtx6000-48g` (0.5x Blackwell, 48 GB), `rtx6000-96g` (1x Blackwell, 96 GB).
3. **Hourly spend cap ("小时账单限制")**:
   - **Static gate at deploy/config time**: Validates `max_instances * hourly_rate <= max_hourly_usd` (refuses with `BudgetExceededError` + cheaper preset recommendations if exceeded), disables GPU zonal redundancy by default (36% savings), enforces regional memory quota (`40 GiB` default in `us-central1`).
   - **Active runtime budget watchdog (`crgpu guard`)**: Tracks live uptime since wake, computes accrued session USD, warns at `warn_ratio` (default 80%), and automatically executes `sleep` when accrued USD hits `max_hourly_usd` or uptime exceeds `auto_sleep_minutes`.
4. **Fast wake & fast sleep**:
   - `crgpu wake <name>`: If sleeping (service deleted), recreates Cloud Run service from retained AR Zstd image (~30s); otherwise warms `/health` until HTTP 200.
   - `crgpu sleep <name>`: Deletes Cloud Run service within seconds to stop GPU/CPU/RAM billing immediately (avoiding the ~15-min idle tail), while keeping the Artifact Registry Zstd image, Keychain secret, and local service record intact.
5. **Authentication (Zero plaintext secrets on disk or logs)**:
   - `bearer` (default): Generates 32-byte URL-safe random token, stores in macOS Keychain (`keychain://resman/api/crgpu-<name>`), passes `LLAMA_API_KEY` / `VLLM_API_KEY` / `SGLANG_API_KEY`.
   - `sidecar`: For runners without native API key auth (e.g., Ollama / custom), generates a Cloud Run multi-container YAML with a lightweight reverse-proxy sidecar enforcing `Authorization: Bearer <key>` on `/v1/*` while allowing `/health` for Cloud Run startup probes.
   - `iam`: Enables Cloud Run native IAM auth (`invoker-iam-disabled: false`).
6. **Ecosystem integration**: Auto-registers/updates/disables channels in `local-new-api` (`http://127.0.0.1:3000`) and syncs `resman collect newapi`.

## Verified GCP Pricing (`us-central1`, Instance-Based Billing)
- vCPU: `$0.000018 / vCPU-sec` (`$0.0648 / vCPU-hr`)
- Memory: `$0.000002 / GiB-sec` (`$0.0072 / GiB-hr`)
- `l4-24g` (`1 x nvidia-l4`, 4 vCPU, 16 GiB):
  - Non-zonal GPU: `$0.0001867 / sec` (`$0.6721 / hr`) -> Total **`~$1.05 / hr`**
  - Zonal-redundant GPU: `$0.0002333 / sec` (`$0.8399 / hr`)
- `rtx6000-48g` (`0.5 x nvidia-rtx-pro-6000`, 10 vCPU, 40 GiB, BETA):
  - Non-zonal GPU: `$0.00018261 / sec` (`$0.6574 / hr`) -> Total **`~$1.59 / hr`**
  - Zonal-redundant GPU: `$0.000284565 / sec` (`$1.0244 / hr`)
- `rtx6000-96g` (`1 x nvidia-rtx-pro-6000`, 20 vCPU, 80 GiB, BETA):
  - Non-zonal GPU: `$0.00036522 / sec` (`$1.3148 / hr`) -> Total **`~$3.19 / hr`**
  - Zonal-redundant GPU: `$0.00056913 / sec` (`$2.0489 / hr`)
- Artifact Registry Storage: `$0.10 / GB / month` (first 0.5 GB free per billing account)
- Cloud Build `E2_HIGHCPU_8`: `$0.0156 / minute`

## Strict File Ownership (Hybrid Team)
- **Frozen (Coordinator only)**: `pyproject.toml`, `.gitignore`, `SPEC.md`, `src/crgpu/__init__.py`, `src/crgpu/contracts.py`
- **Track 1 (`codex`, core engine)**:
  - `src/crgpu/models.py`
  - `src/crgpu/pricing.py`
  - `src/crgpu/auth.py`
  - `src/crgpu/gcloud.py`
  - `src/crgpu/integrations.py`
  - `src/crgpu/engine.py`
  - `tests/test_pricing_and_guard.py`, `tests/test_auth.py`, `tests/test_gcloud_builder.py`, `tests/test_integrations.py`, `tests/test_engine.py`
- **Track 2 (`antigravity`, CLI & UX)**:
  - `src/crgpu/ui.py`
  - `src/crgpu/cli.py`
  - `tests/test_cli.py`
  - `README.md`
