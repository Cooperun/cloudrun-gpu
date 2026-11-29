#!/usr/bin/env bash
# Example crgpu lifecycle hook (configure in ~/.config/crgpu/config.toml):
#   post_deploy_hook = "/path/to/post-deploy-example.sh"
#   post_sleep_hook  = "/path/to/post-deploy-example.sh"
#
# Environment variables provided by crgpu (NEVER contains plaintext API keys):
#   CRGPU_EVENT         - "deploy" | "wake" | "sleep"
#   CRGPU_SERVICE_NAME  - Cloud Run service name
#   CRGPU_SERVICE_URL   - HTTPS service endpoint (empty on sleep)
#   CRGPU_MODEL_ALIAS   - OpenAI model alias
#   CRGPU_PRESET_ID     - GPU preset ID (e.g. rtx6000-48g)
#   CRGPU_AUTH_MODE     - "bearer" | "sidecar" | "iam"
#   CRGPU_SECRET_REF    - Keychain reference (e.g. keychain://crgpu/api/my-model)
#   CRGPU_MAX_HOURLY    - Configured hourly spend cap in USD

set -euo pipefail

echo "[crgpu hook] event=${CRGPU_EVENT:-unknown} service=${CRGPU_SERVICE_NAME:-} url=${CRGPU_SERVICE_URL:-none} preset=${CRGPU_PRESET_ID:-}"

# Example: send a Slack/Discord/Feishu webhook, update a LiteLLM proxy config,
# register with One-API / New-API, or sync your personal asset inventory.
# To read the API key securely inside a local hook on macOS without storing it on disk:
#   ACCOUNT="${CRGPU_SECRET_REF##*/}"
#   API_KEY="$(security find-generic-password -s crgpu.api -a "$ACCOUNT" -w)"
