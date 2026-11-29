"""Frozen shared interface contracts between core engine (Codex) and CLI (Antigravity).

DO NOT modify signatures or field names without coordinator approval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Protocol


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AuthMode(StrEnum):
    BEARER = "bearer"    # Native runner API key (LLAMA_API_KEY / VLLM_API_KEY / SGLANG_API_KEY)
    SIDECAR = "sidecar"  # Multi-container Bearer auth proxy sidecar (for Ollama / custom images)
    IAM = "iam"          # GCP Cloud Run IAM auth (invoker-iam-disabled=false)


class RunnerType(StrEnum):
    LLAMA_CPP = "llama.cpp"
    VLLM = "vllm"
    SGLANG = "sglang"
    OLLAMA = "ollama"
    CUSTOM = "custom"


class RuntimeState(StrEnum):
    RUNNING = "running"      # Cloud Run service deployed & has >=1 active/warm instance or ready
    IDLE_ZERO = "idle_zero"  # Cloud Run service deployed with minScale=0, currently scaled to zero
    SLEEPING = "sleeping"    # Cloud Run service deleted/suspended to stop billing immediately; AR image retained
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CrGpuError(Exception):
    """Base error for crgpu."""


class BudgetExceededError(CrGpuError):
    """Raised when configuration or active runtime spend exceeds hourly cap."""

    def __init__(
        self,
        message: str,
        *,
        estimated_hourly_usd: float,
        max_hourly_usd: float,
        suggested_presets: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.estimated_hourly_usd = estimated_hourly_usd
        self.max_hourly_usd = max_hourly_usd
        self.suggested_presets = suggested_presets or []


class QuotaExceededError(CrGpuError):
    """Raised when deployment would violate regional memory/GPU quota."""


class AuthError(CrGpuError):
    """Raised on Keychain / authentication errors."""


class GcloudError(CrGpuError):
    """Raised when a gcloud subprocess fails."""

    def __init__(self, message: str, *, returncode: int = 1, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


class ServiceNotFoundError(CrGpuError):
    """Raised when a managed service name is not registered locally."""


# ---------------------------------------------------------------------------
# Core Data Models (Frozen Field Names)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuPreset:
    id: str                         # "l4-24g", "rtx6000-48g", "rtx6000-96g"
    label: str                      # Human-readable label
    accelerator: str                # Cloud Run accelerator name, e.g. "nvidia-rtx-pro-6000"
    gpu_count: str                  # "1", "0.5", "1"
    vram_gb: int                    # 24, 48, 96
    cpu: int                        # vCPUs (e.g. 8, 10, 20)
    memory_gi: int                  # Memory GiB (e.g. 32, 40, 80)
    gpu_usd_per_sec: float          # Non-zonal GPU $/s in us-central1 (scaled by gpu_count)
    gpu_zonal_usd_per_sec: float    # Zonal-redundant GPU $/s in us-central1 (scaled by gpu_count)
    launch_stage: str               # "GA" or "BETA"
    recommended_for: str            # Short model-size guidance
    notes: str = ""


@dataclass(frozen=True)
class CostEstimate:
    preset_id: str
    max_instances: int
    zonal_redundancy: bool
    gpu_usd_per_hour: float
    cpu_usd_per_hour: float
    memory_usd_per_hour: float
    per_instance_usd_per_hour: float
    max_total_usd_per_hour: float
    per_instance_usd_per_second: float
    storage_gb: float = 0.0
    storage_usd_per_month: float = 0.0


@dataclass
class HourlyBudgetPolicy:
    max_hourly_usd: float                 # Hard hourly ceiling in USD (e.g. 2.0)
    auto_sleep_minutes: int = 30          # Auto-sleep after N minutes since wake if still active (0=disabled)
    idle_sleep_minutes: int = 10          # Auto-sleep after N minutes with no requests (0=disabled)
    warn_ratio: float = 0.80              # Emit warning at 80% of max_hourly_usd
    enforce_single_instance: bool = True  # Force max_instances=1 unless cap allows more
    disable_zonal_redundancy: bool = True # Save ~36% GPU cost by default


@dataclass
class GlobalConfig:
    project_id: str = "my-gcp-project"
    project_number: str = "123456789012"
    region: str = "us-central1"
    ar_repo: str = "crgpu-models"
    ghcr_proxy_repo: str = "ghcr-proxy"
    staging_bucket: str = "crgpu-staging-123456789012"
    service_account: str = ""             # Optional, e.g. "123456789012-compute@developer.gserviceaccount.com"
    gcloud_bin: str = ""                  # Empty => auto-discover
    gcloud_python: str = ""               # Empty => auto-discover
    proxy_url: str = ""                   # e.g. "http://127.0.0.1:7890"
    regional_memory_quota_gi: int = 40    # us-central1 default quota
    billing_hard_cap_name: str = ""       # Optional GCP Billing hard spend cap label
    # Optional HuggingFace auth metadata (NEVER stores plaintext tokens; token lives in Keychain + GCP Secret Manager)
    hf_token_secret_name: str = ""        # e.g. "crgpu-hf-token" in GCP Secret Manager
    hf_username: str = ""                 # Verified HuggingFace username (display only)
    # Generic lifecycle hooks (shell command/script path; receives safe CRGPU_* env vars, never raw keys)
    post_deploy_hook: str = ""
    post_wake_hook: str = ""
    post_sleep_hook: str = ""
    # Optional OpenAI gateway adapter ("none" by default for clean open-source usage; supports "new-api")
    gateway_type: str = "none"
    new_api_url: str = ""
    new_api_creds_file: str = ""
    new_api_gateway_env: str = ""
    resman_project_dir: str = ""
    default_max_hourly_usd: float = 2.0


@dataclass
class BuildRequest:
    name: str                             # Short artifact/model name
    hf_repo: str                          # e.g. "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF"
    gguf_file: str                        # e.g. "Huihui-Qwen3.8-27B-abliterated-UD-Q6_K_XL.gguf"
    mmproj_file: str | None = None        # Optional multimodal projector GGUF
    base_image: str = ""                  # Empty => default llama.cpp:server-cuda via ghcr-proxy
    tag: str = "latest"
    machine_type: str = "E2_HIGHCPU_8"
    disk_size_gb: int = 200
    cleanup_gcs: bool = True              # Delete staging GGUF from GCS after successful build
    dry_run: bool = False


@dataclass
class BuildResult:
    build_id: str
    image_uri: str
    status: str
    duration_seconds: float
    estimated_build_usd: float
    cleaned_gcs: bool
    log_url: str = ""
    dry_run_yaml: str = ""


@dataclass
class DeployRequest:
    name: str                             # Cloud Run service name (lowercase, [a-z0-9-])
    image: str                            # Full AR URI, short "repo/img:tag", or external image
    preset_id: str                        # "l4-24g" | "rtx6000-48g" | "rtx6000-96g"
    budget: HourlyBudgetPolicy
    runner: RunnerType = RunnerType.LLAMA_CPP
    auth_mode: AuthMode = AuthMode.BEARER
    model_alias: str = ""                 # OpenAI model id exposed to clients; defaults to name
    model_path: str = ""                  # Inside container (e.g. /models/model.gguf)
    mmproj_path: str = ""                 # Optional inside container
    ctx_size: int = 65536
    n_parallel: int = 2
    reasoning_effort: str = ""            # Optional override: "", "none", "low", "medium", "high"
    port: int = 8080
    max_instances: int = 1
    concurrency: int = 4
    timeout_seconds: int = 600
    extra_env: dict[str, str] = field(default_factory=dict)
    run_hooks: bool = True
    register_new_api: bool = False
    sync_resman: bool = False
    reuse_existing_key: bool = True
    dry_run: bool = False


@dataclass
class ServiceRecord:
    """Persisted in ~/.config/crgpu/services.json. NEVER stores raw secrets."""

    name: str
    image: str
    preset_id: str
    runner: RunnerType
    auth_mode: AuthMode
    secret_ref: str                       # e.g. "keychain://crgpu/api/crgpu-my-model"
    model_alias: str
    region: str
    project_id: str
    url: str = ""
    budget: HourlyBudgetPolicy = field(default_factory=lambda: HourlyBudgetPolicy(max_hourly_usd=2.0))
    state: RuntimeState = RuntimeState.SLEEPING
    max_instances: int = 1
    ctx_size: int = 65536
    n_parallel: int = 2
    reasoning_effort: str = ""
    model_path: str = ""
    mmproj_path: str = ""
    port: int = 8080
    concurrency: int = 4
    timeout_seconds: int = 600
    extra_env: dict[str, str] = field(default_factory=dict)
    new_api_channel_id: int | None = None
    last_woken_at: str | None = None      # ISO-8601 UTC timestamp
    last_slept_at: str | None = None      # ISO-8601 UTC timestamp
    last_revision: str = ""
    storage_gb: float = 0.0
    created_at: str = ""
    updated_at: str = ""


@dataclass
class DeployResult:
    record: ServiceRecord
    cost: CostEstimate
    deployed: bool
    new_api_registered: bool = False
    resman_synced: bool = False
    dry_run_yaml: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class WakeResult:
    name: str
    url: str
    ready: bool
    redeployed: bool                      # True if recreated from SLEEPING state
    elapsed_seconds: float
    health_status_code: int
    hourly_rate_usd: float
    max_hourly_usd: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class SleepResult:
    name: str
    was_active: bool
    service_deleted: bool
    image_retained: str
    new_api_channel_disabled: bool = False
    estimated_saved_idle_usd: float = 0.0


@dataclass
class GuardTickResult:
    name: str
    state: RuntimeState
    uptime_seconds: float
    accrued_usd: float
    max_hourly_usd: float
    ratio: float                          # accrued_usd / max_hourly_usd
    action: str                           # "ok" | "warn" | "slept_budget" | "slept_idle" | "skipped"
    message: str


@dataclass
class ServiceStatus:
    record: ServiceRecord
    live_state: RuntimeState
    live_ready: bool
    live_url: str
    cost: CostEstimate
    uptime_seconds: float
    accrued_session_usd: float
    budget_ratio: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class TestResult:
    name: str
    url: str
    health_ok: bool
    health_ms: float
    unauth_rejected_401: bool
    models_ok: bool
    chat_ok: bool
    chat_latency_ms: float
    reply_preview: str = ""
    tokens_per_sec: float | None = None
    error: str = ""


@dataclass
class GcpDoctorCheck:
    key: str            # "gcloud" | "auth" | "project" | "billing" | "apis" | "ar_repos" | "hf_auth"
    label: str
    status: str         # "ok" | "warn" | "fail"
    detail: str
    hint: str = ""


@dataclass
class GcpDoctorReport:
    ok: bool
    gcloud_path: str
    active_account: str
    project_id: str
    project_number: str
    region: str
    billing_enabled: bool | None
    missing_apis: list[str] = field(default_factory=list)
    missing_ar_repos: list[str] = field(default_factory=list)
    checks: list[GcpDoctorCheck] = field(default_factory=list)


ProgressCallback = Callable[[str], None]


# ---------------------------------------------------------------------------
# Frozen Engine Protocol
# ---------------------------------------------------------------------------


class CrGpuEngineProtocol(Protocol):
    config: GlobalConfig

    def list_presets(self) -> list[GpuPreset]: ...
    def get_preset(self, preset_id: str) -> GpuPreset: ...
    def estimate_cost(
        self,
        preset_id: str,
        *,
        max_instances: int = 1,
        zonal_redundancy: bool = False,
        storage_gb: float = 0.0,
    ) -> CostEstimate: ...
    def validate_hourly_budget(
        self,
        preset_id: str,
        budget: HourlyBudgetPolicy,
        *,
        max_instances: int = 1,
    ) -> CostEstimate: ...
    def save_config(self, config: GlobalConfig) -> str: ...
    def load_config(self) -> GlobalConfig: ...
    def list_services(self) -> list[ServiceRecord]: ...
    def get_service(self, name: str) -> ServiceRecord: ...
    def build_image(
        self,
        req: BuildRequest,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> BuildResult: ...
    def deploy(
        self,
        req: DeployRequest,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> DeployResult: ...
    def adopt(
        self,
        name: str,
        *,
        preset_id: str,
        max_hourly_usd: float,
        secret_ref: str,
        model_alias: str = "",
        new_api_channel_id: int | None = None,
    ) -> ServiceRecord: ...
    def wake(
        self,
        name: str,
        *,
        timeout_seconds: int = 180,
        on_progress: ProgressCallback | None = None,
    ) -> WakeResult: ...
    def sleep(
        self,
        name: str,
        *,
        disable_new_api_channel: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> SleepResult: ...
    def status(self, name: str | None = None, *, refresh_live: bool = True) -> list[ServiceStatus]: ...
    def guard_once(
        self,
        name: str | None = None,
        *,
        now_ts: float | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> list[GuardTickResult]: ...
    def test_service(
        self,
        name: str,
        *,
        prompt: str = "只回复 OK 两个字母。",
        max_tokens: int = 64,
        via_new_api: bool = False,
    ) -> TestResult: ...
    def format_status_dict(self, statuses: list[ServiceStatus]) -> list[dict[str, Any]]: ...
