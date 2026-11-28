"""Comprehensive CLI and UI tests for `crgpu` using an in-memory FakeEngine."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Any

import pytest
from typer.testing import CliRunner

from crgpu.cli import (
    EXIT_AUTH_ERROR,
    EXIT_BUDGET_EXCEEDED,
    EXIT_GCLOUD_ERROR,
    EXIT_NOT_FOUND,
    EXIT_QUOTA_EXCEEDED,
    EXIT_SLEEP_FAILED,
    app,
    set_engine_factory,
)
from crgpu.contracts import (
    AuthError,
    AuthMode,
    BudgetExceededError,
    BuildRequest,
    BuildResult,
    CostEstimate,
    DeployRequest,
    DeployResult,
    GcloudError,
    GlobalConfig,
    GpuPreset,
    GuardTickResult,
    HourlyBudgetPolicy,
    ProgressCallback,
    QuotaExceededError,
    RunnerType,
    RuntimeState,
    ServiceNotFoundError,
    ServiceRecord,
    ServiceStatus,
    SleepResult,
    TestResult as ServiceTestResult,
    WakeResult,
)
from crgpu.ui import mask_secret_ref, redact_text, render_budget_exceeded

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CANARY_SECRET = "sk-crgpu-CANARY-PLAINTEXT-SECRET-9f8e7d6c5b4a"

VCPU_USD_PER_SEC = 0.000018
MEM_USD_PER_SEC = 0.000002


def _default_presets() -> list[GpuPreset]:
    return [
        GpuPreset(
            id="l4-24g",
            label="NVIDIA L4 24GB",
            accelerator="nvidia-l4",
            gpu_count="1",
            vram_gb=24,
            cpu=4,
            memory_gi=16,
            gpu_usd_per_sec=0.0001867,
            gpu_zonal_usd_per_sec=0.0002333,
            launch_stage="GA",
            recommended_for="7B-14B Q4/Q8 · 27B Q4",
        ),
        GpuPreset(
            id="rtx6000-48g",
            label="RTX PRO 6000 0.5x (48GB)",
            accelerator="nvidia-rtx-pro-6000",
            gpu_count="0.5",
            vram_gb=48,
            cpu=10,
            memory_gi=40,
            gpu_usd_per_sec=0.00018261,
            gpu_zonal_usd_per_sec=0.000284565,
            launch_stage="BETA",
            recommended_for="27B-32B Q6/Q8 · 70B Q4",
        ),
        GpuPreset(
            id="rtx6000-96g",
            label="RTX PRO 6000 1x (96GB)",
            accelerator="nvidia-rtx-pro-6000",
            gpu_count="1",
            vram_gb=96,
            cpu=20,
            memory_gi=80,
            gpu_usd_per_sec=0.00036522,
            gpu_zonal_usd_per_sec=0.00056913,
            launch_stage="BETA",
            recommended_for="70B Q6/Q8 · 120B+ 大模型",
        ),
    ]


class FakeEngine:
    """In-memory implementation of CrGpuEngineProtocol for fast, deterministic CLI tests."""

    def __init__(self) -> None:
        self.config = GlobalConfig()
        self._presets = {p.id: p for p in _default_presets()}
        self._services: dict[str, ServiceRecord] = {}
        self._secrets: dict[str, str] = {}
        self._guard_plan: list[list[GuardTickResult]] = []
        self._test_override: dict[str, ServiceTestResult] = {}
        self._build_status_override: str | None = None
        self._wake_override: dict[str, WakeResult] = {}
        self.deploy_calls: list[DeployRequest] = []
        self.build_calls: list[BuildRequest] = []
        self.wake_calls: list[tuple[str, int]] = []
        self.sleep_calls: list[tuple[str, bool]] = []
        self.status_calls: list[tuple[str | None, bool]] = []
        self.test_calls: list[tuple[str, str, int, bool]] = []
        self.saved_config_path = "/tmp/fake-crgpu/config.toml"

    def list_presets(self) -> list[GpuPreset]:
        return list(self._presets.values())

    def get_preset(self, preset_id: str) -> GpuPreset:
        if preset_id not in self._presets:
            raise ValueError(f"未知卡型: {preset_id}")
        return self._presets[preset_id]

    def estimate_cost(
        self,
        preset_id: str,
        *,
        max_instances: int = 1,
        zonal_redundancy: bool = False,
        storage_gb: float = 0.0,
    ) -> CostEstimate:
        p = self.get_preset(preset_id)
        gpu_sec = p.gpu_zonal_usd_per_sec if zonal_redundancy else p.gpu_usd_per_sec
        gpu_hr = gpu_sec * 3600.0
        cpu_hr = p.cpu * VCPU_USD_PER_SEC * 3600.0
        mem_hr = p.memory_gi * MEM_USD_PER_SEC * 3600.0
        per_inst_hr = gpu_hr + cpu_hr + mem_hr
        storage_month = max(0.0, storage_gb - 0.5) * 0.10
        return CostEstimate(
            preset_id=p.id,
            max_instances=max_instances,
            zonal_redundancy=zonal_redundancy,
            gpu_usd_per_hour=round(gpu_hr, 4),
            cpu_usd_per_hour=round(cpu_hr, 4),
            memory_usd_per_hour=round(mem_hr, 4),
            per_instance_usd_per_hour=round(per_inst_hr, 4),
            max_total_usd_per_hour=round(per_inst_hr * max_instances, 4),
            per_instance_usd_per_second=round(per_inst_hr / 3600.0, 6),
            storage_gb=storage_gb,
            storage_usd_per_month=round(storage_month, 2),
        )

    def validate_hourly_budget(
        self,
        preset_id: str,
        budget: HourlyBudgetPolicy,
        *,
        max_instances: int = 1,
    ) -> CostEstimate:
        p = self.get_preset(preset_id)
        if p.memory_gi * max_instances > self.config.regional_memory_quota_gi:
            raise QuotaExceededError(
                f"需要内存 {p.memory_gi * max_instances} GiB 超过区域配额 {self.config.regional_memory_quota_gi} GiB"
            )
        est = self.estimate_cost(
            preset_id,
            max_instances=max_instances,
            zonal_redundancy=not budget.disable_zonal_redundancy,
        )
        if est.max_total_usd_per_hour > budget.max_hourly_usd + 1e-9:
            suggested = [
                cand.id
                for cand in self._presets.values()
                if self.estimate_cost(cand.id, max_instances=1, zonal_redundancy=False).max_total_usd_per_hour
                <= budget.max_hourly_usd + 1e-9
            ]
            raise BudgetExceededError(
                f"卡型 {preset_id} 预计峰值 ${est.max_total_usd_per_hour:.2f}/h 超出小时账单上限 ${budget.max_hourly_usd:.2f}/h",
                estimated_hourly_usd=est.max_total_usd_per_hour,
                max_hourly_usd=budget.max_hourly_usd,
                suggested_presets=suggested,
            )
        return est

    def save_config(self, config: GlobalConfig) -> str:
        self.config = config
        return self.saved_config_path

    def load_config(self) -> GlobalConfig:
        return self.config

    def list_services(self) -> list[ServiceRecord]:
        return list(self._services.values())

    def get_service(self, name: str) -> ServiceRecord:
        if name not in self._services:
            raise ServiceNotFoundError(f"未找到托管服务: {name}")
        return self._services[name]

    def build_image(
        self,
        req: BuildRequest,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> BuildResult:
        self.build_calls.append(req)
        if on_progress:
            on_progress(f"准备构建 {req.name} ({req.hf_repo}/{req.gguf_file})")
        uri = f"{self.config.region}-docker.pkg.dev/{self.config.project_id}/{self.config.ar_repo}/{req.name}:{req.tag}"
        yaml_body = (
            f"steps:\n"
            f"- name: gcr.io/cloud-builders/docker\n"
            f"  args: ['build', '-t', '{uri}', '.']\n"
            f"options:\n"
            f"  machineType: '{req.machine_type}'\n"
        )
        status_val = self._build_status_override or ("DRY_RUN" if req.dry_run else "SUCCESS")
        return BuildResult(
            build_id="dry-run" if req.dry_run else "bld-20261128-001",
            image_uri=uri,
            status=status_val,
            duration_seconds=0.0 if req.dry_run else 245.0,
            estimated_build_usd=0.0 if req.dry_run else 0.0637,
            cleaned_gcs=req.cleanup_gcs,
            log_url="" if req.dry_run else "https://console.cloud.google.com/cloud-build/builds/bld-001",
            dry_run_yaml=yaml_body if req.dry_run else "",
        )

    def deploy(
        self,
        req: DeployRequest,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> DeployResult:
        self.deploy_calls.append(req)
        cost = self.validate_hourly_budget(
            req.preset_id,
            req.budget,
            max_instances=req.max_instances,
        )
        if on_progress:
            on_progress(f"正在生成 Cloud Run 部署清单 ({req.name})...")

        secret_ref = (
            "iam://cloud-run"
            if req.auth_mode == AuthMode.IAM
            else f"keychain://resman/api/crgpu-{req.name}"
        )
        self._secrets[secret_ref] = CANARY_SECRET

        url = f"https://{req.name}-123456789012.{self.config.region}.run.app"
        record = ServiceRecord(
            name=req.name,
            image=req.image,
            preset_id=req.preset_id,
            runner=req.runner,
            auth_mode=req.auth_mode,
            secret_ref=secret_ref,
            model_alias=req.model_alias or req.name,
            region=self.config.region,
            project_id=self.config.project_id,
            url=url,
            budget=req.budget,
            state=RuntimeState.SLEEPING if req.dry_run else RuntimeState.RUNNING,
            max_instances=req.max_instances,
            ctx_size=req.ctx_size,
            n_parallel=req.n_parallel,
            reasoning_effort=req.reasoning_effort,
            model_path=req.model_path,
            mmproj_path=req.mmproj_path,
            storage_gb=22.4,
            new_api_channel_id=12 if req.register_new_api and not req.dry_run else None,
        )

        if not req.dry_run:
            self._services[req.name] = record

        dry_yaml = ""
        if req.dry_run:
            dry_yaml = (
                f"apiVersion: serving.knative.dev/v1\n"
                f"kind: Service\n"
                f"metadata:\n"
                f"  name: {req.name}\n"
                f"spec:\n"
                f"  template:\n"
                f"    spec:\n"
                f"      containers:\n"
                f"      - image: {req.image}\n"
            )

        return DeployResult(
            record=record,
            cost=self.estimate_cost(
                req.preset_id,
                max_instances=req.max_instances,
                zonal_redundancy=not req.budget.disable_zonal_redundancy,
                storage_gb=22.4,
            ),
            deployed=not req.dry_run,
            new_api_registered=req.register_new_api and not req.dry_run,
            resman_synced=req.sync_resman and not req.dry_run,
            dry_run_yaml=dry_yaml,
            warnings=["BETA GPU 卡型已自动关闭区域冗余以节省费用"] if req.preset_id.startswith("rtx") else [],
        )

    def adopt(
        self,
        name: str,
        *,
        preset_id: str,
        max_hourly_usd: float,
        secret_ref: str,
        model_alias: str = "",
        new_api_channel_id: int | None = None,
    ) -> ServiceRecord:
        self.get_preset(preset_id)
        self._secrets[secret_ref] = CANARY_SECRET
        record = ServiceRecord(
            name=name,
            image=f"{self.config.region}-docker.pkg.dev/{self.config.project_id}/{self.config.ar_repo}/{name}:latest",
            preset_id=preset_id,
            runner=RunnerType.LLAMA_CPP,
            auth_mode=AuthMode.BEARER,
            secret_ref=secret_ref,
            model_alias=model_alias or name,
            region=self.config.region,
            project_id=self.config.project_id,
            url=f"https://{name}-123456789012.{self.config.region}.run.app",
            budget=HourlyBudgetPolicy(max_hourly_usd=max_hourly_usd),
            state=RuntimeState.IDLE_ZERO,
            new_api_channel_id=new_api_channel_id,
            storage_gb=24.0,
        )
        self._services[name] = record
        return record

    def wake(
        self,
        name: str,
        *,
        timeout_seconds: int = 180,
        on_progress: ProgressCallback | None = None,
    ) -> WakeResult:
        self.wake_calls.append((name, timeout_seconds))
        rec = self.get_service(name)
        if name in self._wake_override:
            return self._wake_override[name]
        redeployed = rec.state == RuntimeState.SLEEPING
        if on_progress:
            on_progress("正在重建 Cloud Run 实例..." if redeployed else "正在预热 /health...")
        rec.state = RuntimeState.RUNNING
        cost = self.estimate_cost(rec.preset_id, max_instances=rec.max_instances)
        return WakeResult(
            name=name,
            url=rec.url,
            ready=True,
            redeployed=redeployed,
            elapsed_seconds=27.4 if redeployed else 18.2,
            health_status_code=200,
            hourly_rate_usd=cost.per_instance_usd_per_hour,
            max_hourly_usd=rec.budget.max_hourly_usd,
        )

    def sleep(
        self,
        name: str,
        *,
        disable_new_api_channel: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> SleepResult:
        self.sleep_calls.append((name, disable_new_api_channel))
        rec = self.get_service(name)
        was_active = rec.state != RuntimeState.SLEEPING
        if on_progress:
            on_progress(f"正在删除 Cloud Run 实例 {name}（保留 AR 镜像）...")
        rec.state = RuntimeState.SLEEPING
        cost = self.estimate_cost(rec.preset_id, max_instances=rec.max_instances)
        saved = round(cost.per_instance_usd_per_hour * 0.25, 3) if was_active else 0.0
        return SleepResult(
            name=name,
            was_active=was_active,
            service_deleted=was_active,
            image_retained=rec.image,
            new_api_channel_disabled=disable_new_api_channel,
            estimated_saved_idle_usd=saved,
        )

    def status(
        self,
        name: str | None = None,
        *,
        refresh_live: bool = True,
    ) -> list[ServiceStatus]:
        self.status_calls.append((name, refresh_live))
        records = [self.get_service(name)] if name else list(self._services.values())
        out: list[ServiceStatus] = []
        for rec in records:
            cost = self.estimate_cost(
                rec.preset_id,
                max_instances=rec.max_instances,
                zonal_redundancy=not rec.budget.disable_zonal_redundancy,
                storage_gb=rec.storage_gb,
            )
            uptime = 900.0 if rec.state == RuntimeState.RUNNING else 0.0
            accrued = round(cost.per_instance_usd_per_second * uptime, 4)
            ratio = accrued / rec.budget.max_hourly_usd if rec.budget.max_hourly_usd > 0 else 0.0
            out.append(
                ServiceStatus(
                    record=rec,
                    live_state=rec.state,
                    live_ready=(rec.state == RuntimeState.RUNNING),
                    live_url=rec.url,
                    cost=cost,
                    uptime_seconds=uptime,
                    accrued_session_usd=accrued,
                    budget_ratio=ratio,
                )
            )
        return out

    def guard_once(
        self,
        name: str | None = None,
        *,
        now_ts: float | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> list[GuardTickResult]:
        if self._guard_plan:
            ticks = self._guard_plan.pop(0)
            if name:
                return [t for t in ticks if t.name == name]
            return ticks

        records = [self.get_service(name)] if name else list(self._services.values())
        ticks = []
        for rec in records:
            if rec.state == RuntimeState.SLEEPING:
                ticks.append(
                    GuardTickResult(
                        name=rec.name,
                        state=RuntimeState.SLEEPING,
                        uptime_seconds=0.0,
                        accrued_usd=0.0,
                        max_hourly_usd=rec.budget.max_hourly_usd,
                        ratio=0.0,
                        action="skipped",
                        message="服务已休眠，无需计费防护",
                    )
                )
            else:
                ticks.append(
                    GuardTickResult(
                        name=rec.name,
                        state=rec.state,
                        uptime_seconds=600.0,
                        accrued_usd=0.265,
                        max_hourly_usd=rec.budget.max_hourly_usd,
                        ratio=0.265 / rec.budget.max_hourly_usd,
                        action="ok",
                        message="运行正常，费用处于安全区间",
                    )
                )
        return ticks

    def test_service(
        self,
        name: str,
        *,
        prompt: str = "只回复 OK 两个字母。",
        max_tokens: int = 64,
        via_new_api: bool = False,
    ) -> ServiceTestResult:
        self.test_calls.append((name, prompt, max_tokens, via_new_api))
        rec = self.get_service(name)
        if name in self._test_override:
            return self._test_override[name]
        return ServiceTestResult(
            name=name,
            url=self.config.new_api_url if via_new_api else rec.url,
            health_ok=True,
            health_ms=118.4,
            unauth_rejected_401=True,
            models_ok=True,
            chat_ok=True,
            chat_latency_ms=412.6,
            reply_preview="OK",
            tokens_per_sec=54.3,
        )

    def format_status_dict(self, statuses: list[ServiceStatus]) -> list[dict[str, Any]]:
        return [
            {
                "name": st.record.name,
                "state": st.live_state.value,
                "preset_id": st.record.preset_id,
                "url": st.live_url,
                "secret_ref": st.record.secret_ref,
                "uptime_seconds": st.uptime_seconds,
                "accrued_session_usd": st.accrued_session_usd,
                "max_hourly_usd": st.record.budget.max_hourly_usd,
                "budget_ratio": round(st.budget_ratio, 4),
                "storage_gb": st.cost.storage_gb,
                "storage_usd_per_month": st.cost.storage_usd_per_month,
            }
            for st in statuses
        ]


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture()
def fake_engine() -> FakeEngine:
    engine = FakeEngine()
    set_engine_factory(lambda: engine)
    yield engine
    set_engine_factory(None)


def _assert_clean_json(output: str) -> Any:
    assert not ANSI_RE.search(output), f"ANSI escape leaked into JSON output: {output!r}"
    assert CANARY_SECRET not in output
    return json.loads(output)


# ---------------------------------------------------------------------------
# Tests: help & version
# ---------------------------------------------------------------------------


def test_help_and_version(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    subcommands = (
        "init",
        "presets",
        "build",
        "deploy",
        "adopt",
        "wake",
        "sleep",
        "guard",
        "status",
        "test",
    )
    for cmd in subcommands:
        assert cmd in res.output
        sub_help = runner.invoke(app, [cmd, "--help"])
        assert sub_help.exit_code == 0

    ver = runner.invoke(app, ["--version"])
    assert ver.exit_code == 0
    assert "crgpu" in ver.output


def test_init_interactive_prompts(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(
        app,
        ["init"],
        input="interactive-proj\nus-central1\n\nhttp://127.0.0.1:7890\n1.75\n40\n\n\n\n",
    )
    assert res.exit_code == 0
    assert fake_engine.config.project_id == "interactive-proj"
    assert fake_engine.config.default_max_hourly_usd == pytest.approx(1.75)
    assert fake_engine.config.proxy_url == "http://127.0.0.1:7890"


# ---------------------------------------------------------------------------
# Tests: presets
# ---------------------------------------------------------------------------


def test_presets_table_and_budget_filter(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(app, ["presets", "--max-hourly", "1.2"])
    assert res.exit_code == 0
    assert "l4-24g" in res.output
    assert "rtx6000-48g" in res.output
    assert "rtx6000-96g" in res.output
    assert "✅" in res.output
    assert "❌" in res.output
    assert CANARY_SECRET not in res.output


def test_presets_json_and_zonal(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(app, ["presets", "--max-hourly", "1.2", "--json"])
    assert res.exit_code == 0
    data = _assert_clean_json(res.output)
    assert data["max_hourly_usd"] == 1.2
    assert data["zonal_redundancy"] is False
    by_id = {item["preset"]["id"]: item for item in data["presets"]}
    assert by_id["l4-24g"]["within_budget"] is True
    assert by_id["rtx6000-48g"]["within_budget"] is False
    assert by_id["rtx6000-96g"]["within_budget"] is False

    res_zonal = runner.invoke(app, ["presets", "--zonal", "--json"])
    assert res_zonal.exit_code == 0
    zonal_data = _assert_clean_json(res_zonal.output)
    z_by_id = {item["preset"]["id"]: item for item in zonal_data["presets"]}
    assert z_by_id["rtx6000-48g"]["estimate"]["per_instance_usd_per_hour"] > by_id["rtx6000-48g"]["estimate"]["per_instance_usd_per_hour"]


# ---------------------------------------------------------------------------
# Tests: init
# ---------------------------------------------------------------------------


def test_init_non_interactive_yes(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(
        app,
        [
            "init",
            "--project",
            "my-gcp-proj",
            "--region",
            "us-central1",
            "--proxy",
            "http://127.0.0.1:7890",
            "--default-max-hourly",
            "1.8",
            "--memory-quota",
            "40",
            "--yes",
        ],
    )
    assert res.exit_code == 0
    assert fake_engine.config.project_id == "my-gcp-proj"
    assert fake_engine.config.proxy_url == "http://127.0.0.1:7890"
    assert fake_engine.config.default_max_hourly_usd == pytest.approx(1.8)
    assert "my-gcp-proj" in res.output

    res_json = runner.invoke(app, ["init", "--yes", "--json"])
    assert res_json.exit_code == 0
    payload = _assert_clean_json(res_json.output)
    assert payload["ok"] is True
    assert payload["config"]["project_id"] == "my-gcp-proj"


# ---------------------------------------------------------------------------
# Tests: build
# ---------------------------------------------------------------------------


def test_build_dry_run_and_json(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(
        app,
        [
            "build",
            "--name",
            "qwen38-27b",
            "--hf",
            "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
            "--gguf",
            "model-Q6_K.gguf",
            "--mmproj",
            "mmproj.gguf",
            "--tag",
            "v1",
            "--keep-gcs",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0
    assert "Cloud Build YAML" in res.output
    assert "E2_HIGHCPU_8" in res.output
    assert fake_engine.build_calls[-1].cleanup_gcs is False
    assert fake_engine.build_calls[-1].mmproj_file == "mmproj.gguf"

    res_json = runner.invoke(
        app,
        [
            "build",
            "--name",
            "qwen38-27b",
            "--hf",
            "owner/repo",
            "--gguf",
            "model.gguf",
            "--dry-run",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    payload = _assert_clean_json(res_json.output)
    assert payload["status"] == "DRY_RUN"
    assert "steps:" in payload["dry_run_yaml"]
    assert payload["cleaned_gcs"] is True


# ---------------------------------------------------------------------------
# Tests: deploy
# ---------------------------------------------------------------------------


def test_deploy_success_and_no_secret_leak(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "qwen38-27b",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/qwen38-27b:latest",
            "--gpu",
            "rtx6000-48g",
            "--max-hourly",
            "2.0",
            "--auto-sleep",
            "30",
            "--idle-sleep",
            "10",
            "--yes",
        ],
    )
    assert res.exit_code == 0
    assert "部署成功" in res.output
    assert "keychain://resman/api/crgpu-qwen38-27b" in res.output
    assert CANARY_SECRET not in res.output
    assert len(fake_engine.deploy_calls) == 1


def test_deploy_budget_exceeded_blocks_and_suggests_preset(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    res = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "qwen38-27b",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/qwen38-27b:latest",
            "--gpu",
            "rtx6000-48g",
            "--max-hourly",
            "1.2",
            "--yes",
        ],
    )
    assert res.exit_code == EXIT_BUDGET_EXCEEDED
    assert len(fake_engine.deploy_calls) == 0
    assert "BudgetExceededError" in res.output
    assert "l4-24g" in res.output
    assert "--gpu l4-24g" in res.output
    assert "Traceback" not in res.output

    res_json = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "qwen38-27b",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/qwen38-27b:latest",
            "--gpu",
            "rtx6000-48g",
            "--max-hourly",
            "1.2",
            "--yes",
            "--json",
        ],
    )
    assert res_json.exit_code == EXIT_BUDGET_EXCEEDED
    err_data = _assert_clean_json(res_json.output)
    assert err_data["ok"] is False
    assert err_data["error_type"] == "BudgetExceededError"
    assert "l4-24g" in err_data["suggested_presets"]


def test_deploy_quota_exceeded_friendly_error(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    res = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "huge-70b",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/huge:latest",
            "--gpu",
            "rtx6000-96g",
            "--max-hourly",
            "5.0",
            "--yes",
        ],
    )
    assert res.exit_code == EXIT_QUOTA_EXCEEDED
    assert "QuotaExceededError" in res.output
    assert "Traceback" not in res.output


def test_deploy_dry_run_sidecar_and_json(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res_dry = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "ollama-svc",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/ollama:latest",
            "--preset",
            "l4-24g",
            "--max-hourly",
            "1.5",
            "--auth",
            "sidecar",
            "--runner",
            "ollama",
            "--dry-run",
        ],
    )
    assert res_dry.exit_code == 0
    assert "DRY-RUN" in res_dry.output
    assert "Cloud Run Service YAML" in res_dry.output
    assert fake_engine.deploy_calls[-1].auth_mode == AuthMode.SIDECAR
    assert fake_engine.deploy_calls[-1].runner == RunnerType.OLLAMA
    assert fake_engine.deploy_calls[-1].dry_run is True

    res_json = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "ollama-svc",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/ollama:latest",
            "--gpu",
            "l4-24g",
            "--max-hourly",
            "1.5",
            "--auth",
            "sidecar",
            "--runner",
            "ollama",
            "--yes",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    data = _assert_clean_json(res_json.output)
    assert data["deployed"] is True
    assert data["record"]["auth_mode"] == "sidecar"
    assert data["record"]["secret_ref"] == "keychain://resman/api/crgpu-ollama-svc"


def test_deploy_interactive_selection_and_cancel(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    # Interactive: enter max-hourly (default 2.0), pick l4-24g, decline confirm
    res_cancel = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "interactive-svc",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/img:latest",
        ],
        input="\nl4-24g\nn\n",
    )
    assert res_cancel.exit_code != 0
    assert "已取消部署" in res_cancel.output
    assert len(fake_engine.deploy_calls) == 0

    # Interactive: confirm deploy
    res_ok = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "interactive-svc",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/img:latest",
        ],
        input="1.8\nl4-24g\ny\n",
    )
    assert res_ok.exit_code == 0
    assert len(fake_engine.deploy_calls) == 1
    assert fake_engine.deploy_calls[0].preset_id == "l4-24g"
    assert fake_engine.deploy_calls[0].budget.max_hourly_usd == pytest.approx(1.8)


# ---------------------------------------------------------------------------
# Tests: adopt, wake, sleep
# ---------------------------------------------------------------------------


def test_adopt_service(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(
        app,
        [
            "adopt",
            "qwen38-27b-abliterated",
            "--gpu",
            "rtx6000-48g",
            "--max-hourly",
            "2.0",
            "--secret-ref",
            "keychain://resman/api/crgpu-qwen38-27b",
            "--model-alias",
            "qwen38-27b",
            "--channel-id",
            "7",
        ],
    )
    assert res.exit_code == 0
    assert "qwen38-27b-abliterated" in res.output
    assert "keychain://resman/api/crgpu-qwen38-27b" in res.output
    assert CANARY_SECRET not in res.output

    res_json = runner.invoke(
        app,
        [
            "adopt",
            "qwen38-27b-abliterated",
            "--gpu",
            "rtx6000-48g",
            "--max-hourly",
            "2.0",
            "--secret-ref",
            "keychain://resman/api/crgpu-qwen38-27b",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    data = _assert_clean_json(res_json.output)
    assert data["ok"] is True
    assert data["record"]["name"] == "qwen38-27b-abliterated"


def test_wake_cold_and_rebuild_from_sleeping(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    fake_engine.adopt(
        "qwen38-27b",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-qwen38-27b",
    )

    # First wake from IDLE_ZERO (not redeployed)
    res_idle = runner.invoke(app, ["wake", "qwen38-27b"])
    assert res_idle.exit_code == 0
    assert "热/冷启动已有服务" in res_idle.output
    assert CANARY_SECRET not in res_idle.output

    # Sleep then wake from SLEEPING (redeployed=True)
    res_sleep = runner.invoke(app, ["sleep", "qwen38-27b", "--disable-channel", "--yes"])
    assert res_sleep.exit_code == 0
    assert "已休眠" in res_sleep.output
    assert fake_engine.sleep_calls[-1] == ("qwen38-27b", True)

    res_rebuild = runner.invoke(app, ["wake", "qwen38-27b", "--json"])
    assert res_rebuild.exit_code == 0
    wake_data = _assert_clean_json(res_rebuild.output)
    assert wake_data["ready"] is True
    assert wake_data["redeployed"] is True

    # Sleep JSON output
    res_sleep_json = runner.invoke(app, ["sleep", "qwen38-27b", "--yes", "--json"])
    assert res_sleep_json.exit_code == 0
    sleep_data = _assert_clean_json(res_sleep_json.output)
    assert sleep_data["service_deleted"] is True
    assert sleep_data["estimated_saved_idle_usd"] > 0


def test_wake_missing_service_returns_not_found(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    res = runner.invoke(app, ["wake", "does-not-exist"])
    assert res.exit_code == EXIT_NOT_FOUND
    assert "ServiceNotFoundError" in res.output
    assert "Traceback" not in res.output


# ---------------------------------------------------------------------------
# Tests: guard
# ---------------------------------------------------------------------------


def test_guard_once_ok_warn_and_slept_budget(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    ticks = [
        GuardTickResult(
            name="svc-ok",
            state=RuntimeState.RUNNING,
            uptime_seconds=600.0,
            accrued_usd=0.25,
            max_hourly_usd=2.0,
            ratio=0.125,
            action="ok",
            message="运行正常",
        ),
        GuardTickResult(
            name="svc-warn",
            state=RuntimeState.RUNNING,
            uptime_seconds=3100.0,
            accrued_usd=1.70,
            max_hourly_usd=2.0,
            ratio=0.85,
            action="warn",
            message="已达 85% 小时预算上限",
        ),
        GuardTickResult(
            name="svc-slept",
            state=RuntimeState.SLEEPING,
            uptime_seconds=3600.0,
            accrued_usd=2.02,
            max_hourly_usd=2.0,
            ratio=1.01,
            action="slept_budget",
            message="触发小时账单硬上限，已自动休眠",
        ),
    ]
    fake_engine._guard_plan.append(ticks)

    res = runner.invoke(app, ["guard", "--once"])
    assert res.exit_code == 0
    assert "svc-ok" in res.output
    assert "svc-warn" in res.output
    assert "svc-slept" in res.output
    assert "OK" in res.output
    assert "WARN" in res.output
    assert "SLEPT_BUDGET" in res.output
    assert CANARY_SECRET not in res.output

    # JSON mode
    fake_engine._guard_plan.append(ticks)
    res_json = runner.invoke(app, ["guard", "--once", "--json"])
    assert res_json.exit_code == 0
    data = _assert_clean_json(res_json.output)
    assert [item["action"] for item in data] == ["ok", "warn", "slept_budget"]


# ---------------------------------------------------------------------------
# Tests: status
# ---------------------------------------------------------------------------


def test_status_table_offline_and_json(runner: CliRunner, fake_engine: FakeEngine) -> None:
    fake_engine.adopt(
        "svc-running",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-svc-running",
    )
    fake_engine.wake("svc-running")
    fake_engine.adopt(
        "svc-sleeping",
        preset_id="l4-24g",
        max_hourly_usd=1.2,
        secret_ref="keychain://resman/api/crgpu-svc-sleeping",
    )
    fake_engine.sleep("svc-sleeping")

    res = runner.invoke(app, ["status"])
    assert res.exit_code == 0
    assert "svc-running" in res.output
    assert "svc-sleeping" in res.output
    assert "RUNNING" in res.output
    assert "SLEEPING" in res.output
    assert "keychain://resman/api/crgpu-svc-running" in res.output
    assert CANARY_SECRET not in res.output
    assert fake_engine.status_calls[-1] == (None, True)

    res_offline = runner.invoke(app, ["status", "svc-running", "--offline", "--json"])
    assert res_offline.exit_code == 0
    assert fake_engine.status_calls[-1] == ("svc-running", False)
    data = _assert_clean_json(res_offline.output)
    assert len(data) == 1
    assert data[0]["name"] == "svc-running"
    assert data[0]["state"] == "running"
    assert data[0]["secret_ref"] == "keychain://resman/api/crgpu-svc-running"


# ---------------------------------------------------------------------------
# Tests: test command
# ---------------------------------------------------------------------------


def test_e2e_test_command_pass_and_fail(runner: CliRunner, fake_engine: FakeEngine) -> None:
    fake_engine.adopt(
        "qwen38-27b",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-qwen38-27b",
    )

    res = runner.invoke(app, ["test", "qwen38-27b", "--prompt", "你好", "--max-tokens", "32"])
    assert res.exit_code == 0
    assert "/health" in res.output
    assert "401" in res.output
    assert "54.3 tok/s" in res.output
    assert CANARY_SECRET not in res.output
    assert fake_engine.test_calls[-1] == ("qwen38-27b", "你好", 32, False)

    res_json = runner.invoke(app, ["test", "qwen38-27b", "--via-newapi", "--json"])
    assert res_json.exit_code == 0
    assert fake_engine.test_calls[-1][3] is True
    data = _assert_clean_json(res_json.output)
    assert data["health_ok"] is True
    assert data["unauth_rejected_401"] is True
    assert data["tokens_per_sec"] == pytest.approx(54.3)

    # Failing 401 guard must return non-zero exit code
    fake_engine._test_override["qwen38-27b"] = ServiceTestResult(
        name="qwen38-27b",
        url="https://qwen38-27b.run.app",
        health_ok=True,
        health_ms=100.0,
        unauth_rejected_401=False,
        models_ok=True,
        chat_ok=True,
        chat_latency_ms=400.0,
        error="未鉴权请求返回 200，存在公网裸奔风险",
    )
    res_fail = runner.invoke(app, ["test", "qwen38-27b"])
    assert res_fail.exit_code != 0
    assert "FAIL" in res_fail.output


# ---------------------------------------------------------------------------
# Tests: Secret Masking Security Guarantees
# ---------------------------------------------------------------------------


def test_mask_secret_ref_never_exposes_plaintext(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    assert mask_secret_ref("keychain://resman/api/crgpu-demo") == "keychain://resman/api/crgpu-demo"
    assert mask_secret_ref("iam://cloud-run") == "iam://cloud-run"
    assert mask_secret_ref(CANARY_SECRET) == "[REDACTED]"
    assert mask_secret_ref("raw-plaintext-api-key-123456") == "[REDACTED]"
    assert CANARY_SECRET not in mask_secret_ref(CANARY_SECRET)

    # Even if someone accidentally passes a raw secret to `adopt --secret-ref`, CLI output must never echo it!
    res = runner.invoke(
        app,
        [
            "adopt",
            "leaky-test",
            "--gpu",
            "l4-24g",
            "--max-hourly",
            "1.5",
            "--secret-ref",
            CANARY_SECRET,
        ],
    )
    assert res.exit_code == 0
    assert CANARY_SECRET not in res.output
    assert "[REDACTED]" in res.output

    res_json = runner.invoke(app, ["status", "leaky-test", "--json"])
    assert res_json.exit_code == 0
    data = _assert_clean_json(res_json.output)
    assert data[0]["secret_ref"] == "[REDACTED]"


def test_wake_watch_and_guard_loop_exit_when_slept(
    runner: CliRunner,
    fake_engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("crgpu.cli.time.sleep", lambda _secs: None)
    fake_engine.adopt(
        "qwen38-27b",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-qwen38-27b",
    )
    fake_engine._guard_plan.extend(
        [
            [
                GuardTickResult(
                    name="qwen38-27b",
                    state=RuntimeState.RUNNING,
                    uptime_seconds=1800.0,
                    accrued_usd=1.65,
                    max_hourly_usd=2.0,
                    ratio=0.825,
                    action="warn",
                    message="接近小时账单上限",
                )
            ],
            [
                GuardTickResult(
                    name="qwen38-27b",
                    state=RuntimeState.SLEEPING,
                    uptime_seconds=3600.0,
                    accrued_usd=2.01,
                    max_hourly_usd=2.0,
                    ratio=1.005,
                    action="slept_budget",
                    message="已触发小时账单上限并自动休眠",
                )
            ],
        ]
    )

    res = runner.invoke(app, ["wake", "qwen38-27b", "--watch", "--interval", "1"])
    assert res.exit_code == 0
    assert "WARN" in res.output
    assert "SLEPT_BUDGET" in res.output
    assert "看门狗自动退出" in res.output


def test_sleep_interactive_cancel(runner: CliRunner, fake_engine: FakeEngine) -> None:
    fake_engine.adopt(
        "qwen38-27b",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-qwen38-27b",
    )
    res = runner.invoke(app, ["sleep", "qwen38-27b"], input="n\n")
    assert res.exit_code != 0
    assert "已取消休眠" in res.output
    assert len(fake_engine.sleep_calls) == 0


def test_auth_and_gcloud_errors_redact_secrets_and_no_traceback(
    runner: CliRunner,
    fake_engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_auth(*_args: Any, **_kwargs: Any) -> Any:
        raise AuthError(f"Keychain 解锁失败: Bearer {CANARY_SECRET}")

    monkeypatch.setattr(fake_engine, "wake", _raise_auth)
    res_auth = runner.invoke(app, ["wake", "svc-a"])
    assert res_auth.exit_code == EXIT_AUTH_ERROR
    assert "AuthError" in res_auth.output
    assert "Traceback" not in res_auth.output
    assert CANARY_SECRET not in res_auth.output

    def _raise_gcloud(*_args: Any, **_kwargs: Any) -> Any:
        raise GcloudError(
            "gcloud run deploy 失败",
            returncode=1,
            stderr=f"ERROR: LLAMA_API_KEY={CANARY_SECRET} rejected",
        )

    monkeypatch.setattr(fake_engine, "sleep", _raise_gcloud)
    res_gcloud = runner.invoke(app, ["sleep", "svc-a", "--yes"])
    assert res_gcloud.exit_code == EXIT_GCLOUD_ERROR
    assert "GcloudError" in res_gcloud.output
    assert "Traceback" not in res_gcloud.output
    assert CANARY_SECRET not in res_gcloud.output


def test_no_color_terminal_compatibility(runner: CliRunner, fake_engine: FakeEngine) -> None:
    res = runner.invoke(app, ["presets", "--max-hourly", "1.5"], env={"NO_COLOR": "1"})
    assert res.exit_code == 0
    assert not ANSI_RE.search(res.output)
    assert "l4-24g" in res.output


# ---------------------------------------------------------------------------
# Cross-Review Regression Tests
# ---------------------------------------------------------------------------


def test_wake_watch_invalid_interval_fails_before_cloud_call(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    fake_engine.adopt(
        "qwen38-27b",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-qwen38-27b",
    )
    res = runner.invoke(app, ["wake", "qwen38-27b", "--watch", "--interval", "0"])
    assert res.exit_code != 0
    assert len(fake_engine.wake_calls) == 0
    assert "Traceback" not in res.output


def test_wake_watch_json_emits_strict_jsonl(
    runner: CliRunner,
    fake_engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("crgpu.cli.time.sleep", lambda _secs: None)
    fake_engine.adopt(
        "qwen38-27b",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-qwen38-27b",
    )
    fake_engine._guard_plan.extend(
        [
            [
                GuardTickResult(
                    name="qwen38-27b",
                    state=RuntimeState.RUNNING,
                    uptime_seconds=600.0,
                    accrued_usd=0.26,
                    max_hourly_usd=2.0,
                    ratio=0.13,
                    action="ok",
                    message="正常",
                )
            ],
            [
                GuardTickResult(
                    name="qwen38-27b",
                    state=RuntimeState.SLEEPING,
                    uptime_seconds=3600.0,
                    accrued_usd=2.01,
                    max_hourly_usd=2.0,
                    ratio=1.005,
                    action="slept_budget",
                    message="达到上限自动休眠",
                )
            ],
        ]
    )

    res = runner.invoke(app, ["wake", "qwen38-27b", "--watch", "--interval", "1", "--json"])
    assert res.exit_code == 0
    assert not ANSI_RE.search(res.output)
    lines = [line for line in res.output.splitlines() if line.strip()]
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["ready"] is True
    assert parsed[0]["name"] == "qwen38-27b"
    assert parsed[1]["action"] == "ok"
    assert parsed[2]["action"] == "slept_budget"


def test_wake_redeployed_not_ready_warns_and_still_guards_when_watch(
    runner: CliRunner,
    fake_engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("crgpu.cli.time.sleep", lambda _secs: None)
    fake_engine.adopt(
        "qwen38-27b",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-qwen38-27b",
    )
    fake_engine._wake_override["qwen38-27b"] = WakeResult(
        name="qwen38-27b",
        url="https://qwen38-27b.run.app",
        ready=False,
        redeployed=True,
        elapsed_seconds=180.0,
        health_status_code=503,
        hourly_rate_usd=1.59,
        max_hourly_usd=2.0,
    )

    # Non-watch: warns about live billing + hints `crgpu sleep` and exits non-zero
    res_nowatch = runner.invoke(app, ["wake", "qwen38-27b"])
    assert res_nowatch.exit_code != 0
    assert "持续计费" in res_nowatch.output
    assert "crgpu sleep qwen38-27b" in res_nowatch.output

    # With --watch: still enters guard loop to protect budget even though wake timed out
    fake_engine._guard_plan.append(
        [
            GuardTickResult(
                name="qwen38-27b",
                state=RuntimeState.SLEEPING,
                uptime_seconds=300.0,
                accrued_usd=0.13,
                max_hourly_usd=2.0,
                ratio=0.065,
                action="slept_budget",
                message="已自动休眠止损",
            )
        ]
    )
    res_watch = runner.invoke(app, ["wake", "qwen38-27b", "--watch", "--interval", "1"])
    assert res_watch.exit_code != 0
    assert "持续计费" in res_watch.output
    assert "SLEPT_BUDGET" in res_watch.output
    assert "看门狗自动退出" in res_watch.output


def test_guard_retries_unknown_and_sleep_failed_and_emits_jsonl(
    runner: CliRunner,
    fake_engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("crgpu.cli.time.sleep", lambda _secs: None)
    # 1. --once with sleep_failed exits with code 5 (non-zero)
    fake_engine._guard_plan.append(
        [
            GuardTickResult(
                name="svc-a",
                state=RuntimeState.RUNNING,
                uptime_seconds=3650.0,
                accrued_usd=2.05,
                max_hourly_usd=2.0,
                ratio=1.025,
                action="sleep_failed",
                message="gcloud delete 超时",
            )
        ]
    )
    res_once = runner.invoke(app, ["guard", "--once"])
    assert res_once.exit_code == EXIT_SLEEP_FAILED
    assert "SLEEP_FAILED" in res_once.output

    # 2. Continuous mode must NOT exit on UNKNOWN or sleep_failed; retries until SLEEPING
    fake_engine._guard_plan.extend(
        [
            [
                GuardTickResult(
                    name="svc-a",
                    state=RuntimeState.UNKNOWN,
                    uptime_seconds=1200.0,
                    accrued_usd=0.53,
                    max_hourly_usd=2.0,
                    ratio=0.265,
                    action="warn",
                    message="describe 临时失败",
                )
            ],
            [
                GuardTickResult(
                    name="svc-a",
                    state=RuntimeState.RUNNING,
                    uptime_seconds=3650.0,
                    accrued_usd=2.05,
                    max_hourly_usd=2.0,
                    ratio=1.025,
                    action="sleep_failed",
                    message="首次休眠失败，等待重试",
                )
            ],
            [
                GuardTickResult(
                    name="svc-a",
                    state=RuntimeState.SLEEPING,
                    uptime_seconds=3680.0,
                    accrued_usd=2.06,
                    max_hourly_usd=2.0,
                    ratio=1.03,
                    action="slept_budget",
                    message="重试成功，已确认休眠",
                )
            ],
        ]
    )
    res_jsonl = runner.invoke(app, ["guard", "--interval", "1", "--json"])
    assert res_jsonl.exit_code == 0
    assert not ANSI_RE.search(res_jsonl.output)
    lines = [line for line in res_jsonl.output.splitlines() if line.strip()]
    assert len(lines) == 3
    rounds = [json.loads(line) for line in lines]
    assert rounds[0][0]["state"] == "unknown"
    assert rounds[1][0]["action"] == "sleep_failed"
    assert rounds[2][0]["state"] == "sleeping"


def test_build_failure_statuses_exit_nonzero(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    for status in ("FAILURE", "TIMEOUT", "CANCELLED", "UNKNOWN"):
        fake_engine._build_status_override = status
        res = runner.invoke(
            app,
            [
                "build",
                "--name",
                "qwen38-27b",
                "--hf",
                "owner/repo",
                "--gguf",
                "model.gguf",
            ],
        )
        assert res.exit_code != 0
        assert "构建失败" in res.output
        assert status in res.output

        res_json = runner.invoke(
            app,
            [
                "build",
                "--name",
                "qwen38-27b",
                "--hf",
                "owner/repo",
                "--gguf",
                "model.gguf",
                "--json",
            ],
        )
        assert res_json.exit_code != 0
        payload = _assert_clean_json(res_json.output)
        assert payload["status"] == status


def test_e2e_test_iam_mode_passes_when_401_skipped(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    rec = fake_engine.adopt(
        "iam-svc",
        preset_id="l4-24g",
        max_hourly_usd=1.5,
        secret_ref="iam://cloud-run",
    )
    rec.auth_mode = AuthMode.IAM
    fake_engine._test_override["iam-svc"] = ServiceTestResult(
        name="iam-svc",
        url="https://iam-svc.run.app",
        health_ok=True,
        health_ms=95.0,
        unauth_rejected_401=False,
        models_ok=True,
        chat_ok=True,
        chat_latency_ms=320.0,
        reply_preview="OK",
        tokens_per_sec=42.0,
    )

    res = runner.invoke(app, ["test", "iam-svc"])
    assert res.exit_code == 0
    assert "N/A (IAM 边缘鉴权)" in res.output

    res_json = runner.invoke(app, ["test", "iam-svc", "--json"])
    assert res_json.exit_code == 0
    payload = _assert_clean_json(res_json.output)
    assert payload["auth_mode"] == "iam"
    assert payload["unauth_check_applicable"] is False
    assert payload["passed"] is True


def test_nan_inf_and_non_positive_numeric_validation(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    for bad in ("nan", "inf", "-inf", "0", "-1.5"):
        res = runner.invoke(app, ["presets", "--max-hourly", bad])
        assert res.exit_code != 0, f"presets should reject --max-hourly {bad}"
        assert "Traceback" not in res.output

    res_deploy = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "svc",
            "--image",
            "img:latest",
            "--gpu",
            "l4-24g",
            "--max-hourly",
            "nan",
            "--yes",
        ],
    )
    assert res_deploy.exit_code != 0
    assert "Traceback" not in res_deploy.output

    res_adopt = runner.invoke(
        app,
        [
            "adopt",
            "svc",
            "--gpu",
            "l4-24g",
            "--max-hourly",
            "inf",
            "--secret-ref",
            "keychain://resman/api/crgpu-svc",
        ],
    )
    assert res_adopt.exit_code != 0
    assert "Traceback" not in res_adopt.output


def test_sidecar_auto_upgrade_pricing_and_adopt_auth_mode(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    # L4 base is ~$1.0465/h; with Sidecar (+1 vCPU / +512 MiB = +$0.0684/h) it is ~$1.1149/h.
    # A cap of $1.08 passes base L4 but MUST be rejected for Ollama (auto-upgraded to sidecar).
    res_block = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "ollama-cap-test",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/ollama:latest",
            "--gpu",
            "l4-24g",
            "--runner",
            "ollama",
            "--auth",
            "bearer",
            "--max-hourly",
            "1.08",
            "--yes",
        ],
    )
    assert res_block.exit_code == EXIT_BUDGET_EXCEEDED
    assert len(fake_engine.deploy_calls) == 0
    assert "Sidecar" in res_block.output

    # With cap $1.20, Ollama auto-upgrades to AuthMode.SIDECAR and renders Sidecar in plan
    res_ok = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "ollama-auto",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/ollama:latest",
            "--gpu",
            "l4-24g",
            "--runner",
            "ollama",
            "--auth",
            "bearer",
            "--max-hourly",
            "1.20",
            "--yes",
        ],
    )
    assert res_ok.exit_code == 0
    assert fake_engine.deploy_calls[-1].auth_mode == AuthMode.SIDECAR
    assert "自动升级" in res_ok.output

    # Multi-instance interactive preset table and deploy plan reflect 2x peak cost
    res_multi = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "multi-l4",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/img:latest",
            "--max-instances",
            "2",
            "--max-hourly",
            "2.5",
        ],
        input="l4-24g\ny\n",
    )
    assert res_multi.exit_code == 0
    assert "最大实例: 2" in res_multi.output
    assert "2 实例峰值" in res_multi.output
    assert fake_engine.deploy_calls[-1].max_instances == 2

    # adopt output explicitly displays auth_mode
    res_adopt = runner.invoke(
        app,
        [
            "adopt",
            "adopted-svc",
            "--gpu",
            "l4-24g",
            "--max-hourly",
            "1.5",
            "--secret-ref",
            "keychain://resman/api/crgpu-adopted-svc",
        ],
    )
    assert res_adopt.exit_code == 0
    assert "鉴权模式" in res_adopt.output
    assert "bearer" in res_adopt.output


def test_secret_redaction_and_unexpected_exception_boundary(
    runner: CliRunner,
    fake_engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = (
        "Authorization: Bearer tok_abc123456 "
        "hf_AbCdEfGhIjKlMnOpQrSt "
        "AIzaSyD1234567890abcdef "
        "password=mySecretPass123 "
        'api_key="SuperSecret999" '
        "secret_ref=keychain://resman/api/crgpu-safe"
    )
    cleaned = redact_text(sample)
    assert "tok_abc123456" not in cleaned
    assert "hf_AbCdEfGhIjKlMnOpQrSt" not in cleaned
    assert "AIzaSyD1234567890abcdef" not in cleaned
    assert "mySecretPass123" not in cleaned
    assert "SuperSecret999" not in cleaned
    assert "keychain://resman/api/crgpu-safe" in cleaned

    yaml_sample = 'env:\n- name: LLAMA_API_KEY\n  value: "SecretValueFromDryRun123456"\n'
    cleaned_yaml = redact_text(yaml_sample)
    assert "SecretValueFromDryRun123456" not in cleaned_yaml
    assert "[REDACTED]" in cleaned_yaml

    # Unexpected exception must be caught cleanly with redacted output and no raw traceback
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(f"unexpected failure password={CANARY_SECRET} hf_VerySecretToken12345")

    monkeypatch.setattr(fake_engine, "status", _boom)
    res_err = runner.invoke(app, ["status"])
    assert res_err.exit_code != 0
    assert "Traceback" not in res_err.output
    assert CANARY_SECRET not in res_err.output
    assert "hf_VerySecretToken12345" not in res_err.output

    res_err_json = runner.invoke(app, ["status", "--json"])
    assert res_err_json.exit_code != 0
    payload = _assert_clean_json(res_err_json.output)
    assert payload["ok"] is False
    assert payload["error_type"] == "RuntimeError"
    assert "hf_VerySecretToken12345" not in payload["message"]


def test_rich_markup_injection_does_not_crash(
    runner: CliRunner,
    fake_engine: FakeEngine,
) -> None:
    evil_alias = "model[/red][bold]evil[/]"
    res = runner.invoke(
        app,
        [
            "deploy",
            "--name",
            "markup-safe",
            "--image",
            "us-central1-docker.pkg.dev/proj/repo/img:latest",
            "--gpu",
            "l4-24g",
            "--max-hourly",
            "1.5",
            "--model-alias",
            evil_alias,
            "--yes",
        ],
    )
    assert res.exit_code == 0
    assert evil_alias in res.output

    fake_engine._test_override["markup-safe"] = ServiceTestResult(
        name="markup-safe",
        url="https://markup-safe.run.app",
        health_ok=True,
        health_ms=80.0,
        unauth_rejected_401=True,
        models_ok=True,
        chat_ok=True,
        chat_latency_ms=250.0,
        reply_preview="hello [/red][cyan]world[/]",
        tokens_per_sec=48.0,
    )
    res_status = runner.invoke(app, ["status", "markup-safe"])
    assert res_status.exit_code == 0
    assert evil_alias in res_status.output

    res_test = runner.invoke(app, ["test", "markup-safe"])
    assert res_test.exit_code == 0
    assert "hello [/red][cyan]world[/]" in res_test.output


def test_budget_exceeded_ceiling_suggestion() -> None:
    from io import StringIO

    from rich.console import Console

    err = BudgetExceededError(
        "estimated $1.594/h exceeds cap $1.50/h",
        estimated_hourly_usd=1.594,
        max_hourly_usd=1.50,
        suggested_presets=["l4-24g"],
    )
    buf = StringIO()
    Console(file=buf, width=140, force_terminal=False).print(
        render_budget_exceeded(err, service_name="qwen", image="img:latest")
    )
    rendered = buf.getvalue()
    assert "--max-hourly 1.60" in rendered
    assert "--max-hourly 1.59" not in rendered


