from datetime import datetime, timezone

import pytest

from crgpu.contracts import (
    AuthMode, BudgetExceededError, CrGpuError, GlobalConfig, HourlyBudgetPolicy,
    QuotaExceededError, RunnerType, RuntimeState, ServiceRecord,
)
from crgpu.pricing import estimate_cost, evaluate_guard_tick, get_preset, list_presets, validate_hourly_budget


@pytest.mark.parametrize(
    "preset,cpu,memory,base,zonal,hourly",
    [
        ("l4-24g", 4, 16, 0.0001867, 0.0002333, 1.04652),
        ("rtx6000-48g", 10, 40, 0.00018261, 0.000284565, 1.593396),
        ("rtx6000-96g", 20, 80, 0.00036522, 0.00056913, 3.186792),
    ],
)
def test_presets_and_precise_hourly_rates(preset, cpu, memory, base, zonal, hourly):
    definition = get_preset(preset)
    assert definition.cpu == cpu
    assert definition.memory_gi == memory
    assert definition.gpu_usd_per_sec == base
    assert definition.gpu_zonal_usd_per_sec == zonal
    cost = estimate_cost(preset, max_instances=2, storage_gb=17.5)
    assert cost.gpu_usd_per_hour == pytest.approx(base * 3600)
    assert cost.cpu_usd_per_hour == pytest.approx(cpu * 0.0648)
    assert cost.memory_usd_per_hour == pytest.approx(memory * 0.0072)
    assert cost.per_instance_usd_per_hour == hourly
    assert cost.max_total_usd_per_hour == 2 * hourly
    assert cost.per_instance_usd_per_second == pytest.approx(hourly / 3600)
    assert cost.storage_usd_per_month == 1.7
    assert estimate_cost(preset, zonal_redundancy=True).gpu_usd_per_hour == pytest.approx(zonal * 3600)


def test_list_presets_and_storage_free_tier():
    assert [(item.id, item.gpu_count, item.vram_gb, item.launch_stage) for item in list_presets()] == [
        ("l4-24g", "1", 24, "GA"), ("rtx6000-48g", "0.5", 48, "BETA"), ("rtx6000-96g", "1", 96, "BETA"),
    ]
    assert estimate_cost("l4-24g", storage_gb=0.5).storage_usd_per_month == 0
    assert estimate_cost("l4-24g", storage_gb=0.6).storage_usd_per_month == 0.01


def test_budget_suggestions_use_instance_count_and_redundancy():
    with pytest.raises(BudgetExceededError) as err:
        validate_hourly_budget("rtx6000-96g", HourlyBudgetPolicy(2))
    assert err.value.estimated_hourly_usd == 3.186792
    assert err.value.max_hourly_usd == 2
    assert err.value.suggested_presets == ["l4-24g", "rtx6000-48g"]
    with pytest.raises(BudgetExceededError) as redundant:
        validate_hourly_budget("rtx6000-48g", HourlyBudgetPolicy(3, disable_zonal_redundancy=False), 2)
    assert redundant.value.suggested_presets == ["l4-24g"]
    assert validate_hourly_budget("l4-24g", HourlyBudgetPolicy(1.04652)).max_total_usd_per_hour == 1.04652


@pytest.mark.parametrize("cap", [0, -1, float("nan"), float("inf"), True])
def test_invalid_caps(cap):
    with pytest.raises(CrGpuError, match="max_hourly_usd"):
        validate_hourly_budget("l4-24g", HourlyBudgetPolicy(cap))


@pytest.mark.parametrize("instances", [0, -1, 1.25, True])
def test_invalid_instance_counts(instances):
    with pytest.raises(CrGpuError, match="max_instances"):
        estimate_cost("l4-24g", max_instances=instances)


@pytest.mark.parametrize("preset,instances", [("rtx6000-96g", 1), ("rtx6000-48g", 2)])
def test_regional_memory_quota(preset, instances):
    with pytest.raises(QuotaExceededError, match="80 GiB.*us-central1.*40 GiB"):
        validate_hourly_budget(preset, HourlyBudgetPolicy(5), instances)
    validate_hourly_budget(preset, HourlyBudgetPolicy(5), instances, config=GlobalConfig(regional_memory_quota_gi=80))


@pytest.mark.parametrize("instances,quota", [(1, 40), (2, 80)])
def test_sidecar_memory_counts_against_regional_quota_for_each_instance(instances, quota):
    policy = HourlyBudgetPolicy(5)
    config = GlobalConfig(regional_memory_quota_gi=quota)
    validate_hourly_budget("rtx6000-48g", policy, instances, config=config)
    required = 40.5 * instances
    with pytest.raises(QuotaExceededError, match=rf"requires {required:g} GiB"):
        validate_hourly_budget("rtx6000-48g", policy, instances, config=config, sidecar=True)
    config.regional_memory_quota_gi = 41 * instances
    validate_hourly_budget("rtx6000-48g", policy, instances, config=config, sidecar=True)


@pytest.mark.parametrize("elapsed,auto_sleep,expected", [(3599, 0, "ok"), (3600, 0, "warn"), (4500, 0, "slept_budget"), (600, 10, "slept_idle"), (4500, 10, "slept_budget")])
def test_guard_thresholds_and_precedence(elapsed, auto_sleep, expected):
    cost = estimate_cost("l4-24g", max_instances=2)
    record = ServiceRecord("m", "image", "l4-24g", RunnerType.LLAMA_CPP, AuthMode.IAM, "", "m", "us-central1", "p")
    record.budget = HourlyBudgetPolicy(cost.max_total_usd_per_hour * 1.25, auto_sleep_minutes=auto_sleep)
    now = 1_750_000_000
    record.last_woken_at = datetime.fromtimestamp(now, timezone.utc).isoformat()
    tick = evaluate_guard_tick(record, cost, RuntimeState.RUNNING, now + elapsed)
    assert tick.action == expected
    assert tick.uptime_seconds == elapsed
    assert tick.ratio == pytest.approx(elapsed / 4500)
    assert evaluate_guard_tick(record, cost, RuntimeState.SLEEPING, now + elapsed).action == "skipped"
