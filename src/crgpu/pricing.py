"""Cloud Run instance-based spend estimates using the frozen us-central1 rates."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import Decimal

from .contracts import (
    BudgetExceededError, CostEstimate, CrGpuError, GlobalConfig, GpuPreset, GuardTickResult,
    HourlyBudgetPolicy, QuotaExceededError, RuntimeState, ServiceRecord,
)

CPU_PER_SECOND = Decimal("0.000018")
MEMORY_PER_SECOND = Decimal("0.000002")
STORAGE_PER_GB_MONTH = Decimal("0.10")
STORAGE_FREE_GB = Decimal("0.5")
BUILD_PER_MINUTE = 0.0156
SIDECAR_CPU = 1
SIDECAR_MEMORY_MI = 512

_PRESETS = {
    "l4-24g": GpuPreset(
        "l4-24g", "NVIDIA L4 · 24 GB", "nvidia-l4", "1", 24, 4, 16,
        0.0001867, 0.0002333, "GA", "Small and mid-size quantized models",
    ),
    "rtx6000-48g": GpuPreset(
        "rtx6000-48g", "RTX PRO 6000 · 48 GB", "nvidia-rtx-pro-6000", "0.5", 48, 10, 40,
        0.00018261, 0.000284565, "BETA", "Mid-size quantized models and longer contexts",
    ),
    "rtx6000-96g": GpuPreset(
        "rtx6000-96g", "RTX PRO 6000 · 96 GB", "nvidia-rtx-pro-6000", "1", 96, 20, 80,
        0.00036522, 0.00056913, "BETA", "Larger quantized models and longer contexts",
    ),
}


def list_presets() -> list[GpuPreset]:
    return list(_PRESETS.values())


def get_preset(preset_id: str) -> GpuPreset:
    try:
        return _PRESETS[preset_id]
    except KeyError:
        raise CrGpuError(f"Unknown GPU preset. Choose from {', '.join(_PRESETS)}.") from None


def estimate_cost(
    preset_id: str, *, max_instances: int = 1, zonal_redundancy: bool = False,
    storage_gb: float = 0.0, sidecar: bool = False,
) -> CostEstimate:
    preset = get_preset(preset_id)
    if type(max_instances) is not int or max_instances < 1:
        raise CrGpuError("max_instances must be a positive integer.")
    if not math.isfinite(storage_gb) or storage_gb < 0:
        raise CrGpuError("storage_gb must be finite and nonnegative.")
    gpu = Decimal(str(preset.gpu_zonal_usd_per_sec if zonal_redundancy else preset.gpu_usd_per_sec))
    cpu = CPU_PER_SECOND * (preset.cpu + (SIDECAR_CPU if sidecar else 0))
    memory = MEMORY_PER_SECOND * (
        preset.memory_gi + (Decimal(SIDECAR_MEMORY_MI) / 1024 if sidecar else 0)
    )
    second = gpu + cpu + memory
    hour = second * 3600
    storage_cost = max(Decimal(str(storage_gb)) - STORAGE_FREE_GB, 0) * STORAGE_PER_GB_MONTH
    return CostEstimate(
        preset_id, max_instances, zonal_redundancy, float(gpu * 3600), float(cpu * 3600),
        float(memory * 3600), float(hour), float(hour * max_instances), float(second),
        storage_gb, float(storage_cost),
    )


def validate_hourly_budget(
    preset_id: str, budget: HourlyBudgetPolicy, max_instances: int = 1, *,
    config: GlobalConfig | None = None, sidecar: bool = False, storage_gb: float = 0.0,
) -> CostEstimate:
    config = config if config is not None else GlobalConfig()
    cap = budget.max_hourly_usd
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
        raise CrGpuError("max_hourly_usd must be a finite positive number.")
    if not math.isfinite(budget.warn_ratio) or not 0 < budget.warn_ratio <= 1:
        raise CrGpuError("warn_ratio must be greater than zero and at most one.")
    if any(type(minutes) is not int or minutes < 0 for minutes in (budget.auto_sleep_minutes, budget.idle_sleep_minutes)):
        raise CrGpuError("Sleep durations must be nonnegative whole minutes.")
    zonal = not budget.disable_zonal_redundancy
    estimate = estimate_cost(
        preset_id, max_instances=max_instances, zonal_redundancy=zonal, storage_gb=storage_gb, sidecar=sidecar,
    )
    if estimate.max_total_usd_per_hour > cap:
        suggestions = [
            preset.id for preset in list_presets()
            if estimate_cost(preset.id, max_instances=max_instances, zonal_redundancy=zonal, sidecar=sidecar)
            .max_total_usd_per_hour <= cap
        ]
        raise BudgetExceededError(
            f"{preset_id} at {max_instances} instance(s) costs up to "
            f"${estimate.max_total_usd_per_hour:.6f}/hour, exceeding the ${cap:.6f}/hour cap.",
            estimated_hourly_usd=estimate.max_total_usd_per_hour, max_hourly_usd=cap,
            suggested_presets=suggestions,
        )
    memory = (get_preset(preset_id).memory_gi + (SIDECAR_MEMORY_MI / 1024 if sidecar else 0)) * max_instances
    if memory > config.regional_memory_quota_gi:
        raise QuotaExceededError(
            f"{preset_id} at {max_instances} instance(s) requires {memory:g} GiB, exceeding "
            f"the {config.region} regional memory quota of {config.regional_memory_quota_gi} GiB. "
            "Choose a smaller preset, reduce max_instances, or update the configured quota after an increase."
        )
    return estimate


def evaluate_guard_tick(
    record: ServiceRecord, estimate: CostEstimate, live_state: RuntimeState, now_ts: float,
) -> GuardTickResult:
    cap = record.budget.max_hourly_usd
    if live_state == RuntimeState.SLEEPING or not record.last_woken_at:
        return GuardTickResult(record.name, live_state, 0, 0, cap, 0, "skipped", "No active wake session.")

    woke_at = datetime.fromisoformat(record.last_woken_at)
    if woke_at.tzinfo is None:
        woke_at = woke_at.replace(tzinfo=timezone.utc)
    uptime = max(0.0, now_ts - woke_at.timestamp())
    # Cloud Run service metadata cannot report live instance counts. Charge the maximum configured rate.
    accrued = estimate.max_total_usd_per_hour * (uptime / 3600)
    ratio = accrued / cap
    if ratio >= 1 or math.isclose(ratio, 1, rel_tol=1e-9):
        action, message = "slept_budget", f"Estimated session spend ${accrued:.4f} reached the ${cap:.4f} cap."
    elif record.budget.auto_sleep_minutes and uptime >= record.budget.auto_sleep_minutes * 60:
        action, message = "slept_idle", f"Wake session reached {record.budget.auto_sleep_minutes} minutes."
    elif ratio >= record.budget.warn_ratio or math.isclose(ratio, record.budget.warn_ratio, rel_tol=1e-9):
        action, message = "warn", f"Estimated session spend reached {ratio:.0%} of the cap."
    else:
        action, message = "ok", f"Estimated session spend is ${accrued:.4f}."
    return GuardTickResult(record.name, live_state, uptime, accrued, cap, ratio, action, message)
