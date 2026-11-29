"""Headless Textual Pilot tests for the full-screen `CrGpuApp` TUI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import Mock

from textual.widgets import Button, DataTable, Input, RadioButton, RichLog, Static, TabbedContent

from crgpu import pricing
from crgpu.contracts import (
    AuthMode,
    BuildRequest,
    BuildResult,
    DeployRequest,
    DeployResult,
    GcpDoctorCheck,
    GcpDoctorReport,
    GlobalConfig,
    GuardTickResult,
    HourlyBudgetPolicy,
    RunnerType,
    RuntimeState,
    ServiceRecord,
    ServiceStatus,
    SleepResult,
    TestResult as ServiceTestResult,
    WakeResult,
)
from crgpu.hf_catalog import CatalogModel, GgufFileInfo, ModelCategory
from crgpu.tui import CrGpuApp, set_catalog_factory


class FakeCatalog:
    """Offline deterministic catalog stub for TUI tests."""

    def list_by_category(self, category: ModelCategory, *, limit: int = 10, live: bool = True):
        models = [
            CatalogModel(
                repo_id="unsloth/gemma-3-4b-it-GGUF",
                title="Gemma 3 4B IT",
                category=category,
                description="轻量视觉多模态",
                recommended_gpu="l4-24g",
                default_gguf="gemma-3-4b-it-Q6_K.gguf",
                downloads=125000,
                likes=890,
                is_live=live,
            ),
            CatalogModel(
                repo_id="Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF",
                title="Qwen3 Coder 30B-A3B",
                category=category,
                description="MoE 代码模型",
                recommended_gpu="rtx6000-48g",
                default_gguf="Qwen3-Coder-30B-A3B-Q4_K_M.gguf",
                downloads=98000,
                likes=640,
                is_live=live,
            ),
            CatalogModel(
                repo_id="org/Gated-Mini-GGUF",
                title="Gated Mini",
                category=category,
                description="需 HF 授权",
                recommended_gpu="rtx6000-48g",
                default_gguf="gated-mini-Q6_K.gguf",
                downloads=22000,
                likes=120,
                is_live=live,
                is_gated=True,
            ),
        ]
        return models[:limit], live

    def search_models(self, query: str, *, sort: str = "trendingScore", limit: int = 12):
        return [
            CatalogModel(
                repo_id=f"demo/{query}-27b-GGUF",
                title=f"{query} 27B",
                category=ModelCategory.GENERAL,
                description="Live search result",
                recommended_gpu="rtx6000-48g",
                default_gguf=f"{query}-27b-Q6_K.gguf",
                downloads=54321,
                likes=321,
                is_live=True,
            )
        ]

    def inspect_repo_ggufs(self, repo_id: str):
        if "gemma" in repo_id.lower():
            return (
                [
                    GgufFileInfo("gemma-3-4b-it-Q6_K.gguf", 3_190_000_000, 3.19, "Q6_K", False, False, 5.2, "l4-24g", 0.52),
                    GgufFileInfo("gemma-3-4b-it-Q8_0.gguf", 4_130_000_000, 4.13, "Q8_0", False, False, 6.2, "l4-24g", 0.61),
                ],
                [
                    GgufFileInfo("mmproj-F16.gguf", 850_000_000, 0.85, "mmproj", True, False, 0.85, "l4-24g", 0.0),
                ],
            )
        return (
            [
                GgufFileInfo("model-Q4_K_M.gguf", 22_000_000_000, 22.0, "Q4_K_M", False, False, 26.5, "rtx6000-48g", 2.40),
            ],
            [],
        )


class FakeTuiEngine:
    """In-memory CrGpuEngine stub for fast deterministic Textual Pilot tests."""

    def __init__(self) -> None:
        self.config = GlobalConfig(project_id="demo-proj", region="us-central1", default_max_hourly_usd=2.0)
        self.records: dict[str, ServiceRecord] = {
            "qwen-27b": ServiceRecord(
                name="qwen-27b",
                image="us-central1-docker.pkg.dev/demo-proj/crgpu-models/qwen-27b:q6k",
                preset_id="rtx6000-48g",
                runner=RunnerType.LLAMA_CPP,
                auth_mode=AuthMode.BEARER,
                secret_ref="keychain://crgpu/api/crgpu-qwen-27b",
                model_alias="qwen-27b",
                region="us-central1",
                project_id="demo-proj",
                url="https://qwen-27b.us-central1.run.app",
                budget=HourlyBudgetPolicy(max_hourly_usd=2.0),
                state=RuntimeState.RUNNING,
                storage_gb=27.5,
                mmproj_path="/models/mmproj.gguf",
            ),
            "gemma-4b": ServiceRecord(
                name="gemma-4b",
                image="us-central1-docker.pkg.dev/demo-proj/crgpu-models/gemma-4b:q6k",
                preset_id="l4-24g",
                runner=RunnerType.LLAMA_CPP,
                auth_mode=AuthMode.BEARER,
                secret_ref="keychain://crgpu/api/crgpu-gemma-4b",
                model_alias="gemma-4b",
                region="us-central1",
                project_id="demo-proj",
                url="",
                budget=HourlyBudgetPolicy(max_hourly_usd=1.5),
                state=RuntimeState.SLEEPING,
                storage_gb=6.1,
            ),
        }
        self.sleep_calls: list[str] = []
        self.build_calls: list[BuildRequest] = []
        self.deploy_calls: list[DeployRequest] = []
        self.hf_tokens: list[str] = []
        self.bootstrap_calls: list[tuple[str | None, str | None]] = []
        self.hf_access_responses: list[str] = ["need_agree", "ok"]

    def check_hf_file_access(self, repo_id: str, file_path: str):
        state = self.hf_access_responses.pop(0) if self.hf_access_responses else "ok"
        return {"state": state, "status_code": 403 if state == "need_agree" else 200, "repo_url": f"https://huggingface.co/{repo_id}", "message": ""}

    def gcp_doctor(self):
        return GcpDoctorReport(
            ok=True,
            gcloud_path="/usr/local/bin/gcloud",
            active_account="dev@example.com",
            project_id=self.config.project_id,
            project_number="123456789012",
            region=self.config.region,
            billing_enabled=True,
            checks=[
                GcpDoctorCheck("gcloud", "Google Cloud CLI", "ok", "/usr/local/bin/gcloud"),
                GcpDoctorCheck("auth", "Google 账号鉴权", "ok", "dev@example.com"),
                GcpDoctorCheck("project", "GCP Project", "ok", f"{self.config.project_id} ({self.config.region})"),
                GcpDoctorCheck("billing", "GCP 结算账号", "ok", "已启用结算"),
                GcpDoctorCheck("apis", "必需云端 API", "ok", "Cloud Run / Cloud Build / AR 均已开启"),
                GcpDoctorCheck("ar_repos", "AR 镜像与代理仓库", "ok", "crgpu-models & ghcr-proxy"),
                GcpDoctorCheck("hf_auth", "HuggingFace 授权 (可选)", "warn", "未配置", "按 h 配置"),
            ],
        )

    def bootstrap_gcp(self, *, project_id=None, region=None, on_progress=None):
        self.bootstrap_calls.append((project_id, region))
        if project_id:
            self.config.project_id = project_id
        if region:
            self.config.region = region
        return {"ok": True, "project_id": self.config.project_id, "region": self.config.region, "created_ar_repos": ["crgpu-models"]}

    def get_hf_token(self):
        return self.hf_tokens[-1] if self.hf_tokens else None

    def configure_hf_auth(self, token: str, *, secret_name: str = "crgpu-hf-token", sync_gcp: bool = True, on_progress=None):
        self.hf_tokens.append(token)
        self.config.hf_token_secret_name = secret_name
        self.config.hf_username = "demo-user"
        return {"ok": True, "username": "demo-user", "keychain_ref": "keychain://crgpu/api/hf-token", "secret_name": secret_name, "gcp_synced": sync_gcp}

    def list_presets(self):
        return pricing.list_presets()

    def get_preset(self, preset_id: str):
        return pricing.get_preset(preset_id)

    def estimate_cost(self, preset_id: str, *, max_instances: int = 1, zonal_redundancy: bool = False, storage_gb: float = 0.0):
        return pricing.estimate_cost(preset_id, max_instances=max_instances, zonal_redundancy=zonal_redundancy, storage_gb=storage_gb)

    def validate_hourly_budget(self, preset_id: str, budget: HourlyBudgetPolicy, *, max_instances: int = 1):
        return pricing.validate_hourly_budget(preset_id, budget, max_instances, config=self.config)

    def load_config(self):
        return self.config

    def save_config(self, config: GlobalConfig):
        self.config = config
        return "/tmp/config.toml"

    def list_services(self):
        return list(self.records.values())

    def get_service(self, name: str):
        return self.records[name]

    def list_available_images(self, *, include_remote: bool = True):
        return [
            {
                "image": r.image,
                "short_name": r.image.rsplit("/", 1)[-1],
                "size_gb": r.storage_gb,
                "source": "managed",
                "service_name": r.name,
                "model_alias": r.model_alias,
            }
            for r in self.records.values()
        ]

    def status(self, name: str | None = None, *, refresh_live: bool = True):
        recs = [self.records[name]] if name else list(self.records.values())
        out = []
        for r in recs:
            cost = self.estimate_cost(r.preset_id, storage_gb=r.storage_gb)
            out.append(
                ServiceStatus(
                    record=r,
                    live_state=r.state,
                    live_ready=r.state == RuntimeState.RUNNING,
                    live_url=r.url,
                    cost=cost,
                    uptime_seconds=600.0 if r.state == RuntimeState.RUNNING else 0.0,
                    accrued_session_usd=0.265 if r.state == RuntimeState.RUNNING else 0.0,
                    budget_ratio=0.13 if r.state == RuntimeState.RUNNING else 0.0,
                )
            )
        return out

    def sleep(self, name: str, *, disable_new_api_channel: bool = False, on_progress=None):
        self.sleep_calls.append(name)
        rec = self.records[name]
        rec.state = RuntimeState.SLEEPING
        rec.url = ""
        return SleepResult(name, True, True, rec.image, False, 0.398)

    def wake(self, name: str, *, timeout_seconds: int = 180, on_progress=None):
        rec = self.records[name]
        rec.state = RuntimeState.RUNNING
        rec.url = f"https://{name}.us-central1.run.app"
        return WakeResult(name, rec.url, True, True, 18.2, 200, 1.59, rec.budget.max_hourly_usd)

    def test_service(self, name: str, *, prompt: str = "OK", max_tokens: int = 64, via_new_api: bool = False):
        rec = self.records[name]
        return ServiceTestResult(name, rec.url, True, 120.0, True, True, True, 350.0, "OK", 165.4)

    def guard_once(self, name: str | None = None, *, now_ts: float | None = None, on_progress=None):
        return [GuardTickResult("qwen-27b", RuntimeState.RUNNING, 0.265, 2.0, 0.13, "ok", "within budget")]

    def build_image(self, req: BuildRequest, *, on_progress=None):
        self.build_calls.append(req)
        return BuildResult("dry-run", f"us-central1-docker.pkg.dev/demo-proj/crgpu-models/{req.name}:{req.tag}", "DRY_RUN", 0.0, 0.0, False, dry_run_yaml="steps: []")

    def deploy(self, req: DeployRequest, *, on_progress=None):
        self.deploy_calls.append(req)
        cost = self.estimate_cost(req.preset_id)
        rec = ServiceRecord(
            name=req.name,
            image=req.image,
            preset_id=req.preset_id,
            runner=req.runner,
            auth_mode=req.auth_mode,
            secret_ref=f"keychain://crgpu/api/crgpu-{req.name}",
            model_alias=req.model_alias or req.name,
            region="us-central1",
            project_id="demo-proj",
            budget=req.budget,
            state=RuntimeState.SLEEPING if req.dry_run else RuntimeState.RUNNING,
        )
        return DeployResult(rec, cost, not req.dry_run, dry_run_yaml="kind: Service\n" if req.dry_run else "")


def test_tui_services_multiselect_sleep_and_deploy_studio_telemetry():
    set_catalog_factory(lambda _cfg: FakeCatalog())
    engine = FakeTuiEngine()

    async def _run():
        app = CrGpuApp(engine)
        async with app.run_test(size=(148, 42)) as pilot:
            await pilot.pause(0.15)

            # Tab 1: Services table & KPI ribbon & inspector populated
            kpi = str(app.query_one("#kpi-bar", Static).render())
            assert "demo-proj" in kpi
            assert "Hooks: 纯净模式" in kpi

            stbl = app.query_one("#services-table", DataTable)
            assert stbl.row_count == 2
            inspector = str(app.query_one("#service-inspector", Static).render())
            assert "tok/s" in inspector
            assert "keychain://crgpu/api/crgpu-qwen-27b" in inspector
            # Usage examples live in a collapsed-by-default Collapsible below action buttons so buttons are never covered
            from textual.widgets import Collapsible
            usage_box = app.query_one("#service-usage-collapsible", Collapsible)
            assert usage_box.collapsed is True
            assert "curl -sS" in str(app.query_one("#service-usage-body", Static).render())

            # Space multi-selects current service, s sleeps checked service
            await pilot.press("space")
            await pilot.pause(0.05)
            assert "qwen-27b" in app._checked_services

            await pilot.press("s")
            await pilot.pause(0.15)
            assert engine.sleep_calls == ["qwen-27b"]
            assert engine.records["qwen-27b"].state == RuntimeState.SLEEPING

            # Switch to Tab 2: Deploy Studio
            await pilot.press("2")
            await pilot.pause(0.2)
            assert app.query_one("#main-tabs", TabbedContent).active == "tab-deploy"

            # Models & quants loaded asynchronously (including 3rd 🔒 gated model!)
            mtbl = app.query_one("#models-table", DataTable)
            qtbl = app.query_one("#quants-table", DataTable)
            assert mtbl.row_count == 3
            assert qtbl.row_count >= 1

            # Highlighting 🔒 gated model before HF login prompts login on deploy button & opens HfLoginScreen
            mtbl.move_cursor(row=2)
            await pilot.pause(0.2)
            assert "HF" in str(app.query_one("#btn-deploy", Button).label)
            await pilot.click("#btn-deploy")
            await pilot.pause(0.15)
            # Save HF token inside modal -> triggers proactive check (first returns need_agree -> shows 去网页同意协议!)
            app.screen.query_one("#hf-token-input", Input).value = "hf_TestToken1234567890"
            await pilot.click("#btn-hf-save")
            await pilot.pause(0.25)
            assert engine.hf_tokens == ["hf_TestToken1234567890"]
            assert engine.config.hf_token_secret_name == "crgpu-hf-token"
            assert "同意协议" in str(app.query_one("#btn-deploy", Button).label)

            # Clicking deploy on need_agree opens GatedAgreeScreen -> clicking verify re-probes -> unlocks 构建并部署!
            await pilot.click("#btn-deploy")
            await pilot.pause(0.15)
            await pilot.click("#btn-agree-verify")
            await pilot.pause(0.25)
            assert "构建并部署" in str(app.query_one("#btn-deploy", Button).label)

            # Move back to row 0 for budget & search assertions
            mtbl.move_cursor(row=0)
            await pilot.pause(0.2)

            # Telemetry card shows real-time performance prediction & allows deploy within budget
            telemetry = str(app.query_one("#telemetry-card", Static).render())
            assert "tok/s" in telemetry
            assert "✓" in telemetry
            assert app.query_one("#btn-deploy", Button).disabled is False

            # Lower hourly cap below $1.59/h -> disables Deploy button & highlights over-budget
            cap_input = app.query_one("#cap-input", Input)
            cap_input.value = "0.50"
            await pilot.pause(0.05)
            assert app.query_one("#btn-deploy", Button).disabled is True
            assert app.query_one("#telemetry-card", Static).has_class("over-budget")

            # Restore hourly cap to $2.00/h -> re-enables Deploy button & Dry-Run works
            cap_input.value = "2.00"
            await pilot.pause(0.15)
            assert app.query_one("#btn-deploy", Button).disabled is False

            # Typing 'q' in search input must NOT quit the app!
            await pilot.press("/")
            await pilot.pause(0.05)
            await pilot.press("q", "w", "e", "n", "enter")
            for _ in range(40):
                await pilot.pause(0.05)
                if app.query_one("#models-table", DataTable).row_count == 1 and app._quants_loaded and app._selected_quant is not None:
                    break
            assert app.is_running
            assert app.query_one("#models-table", DataTable).row_count == 1

            # Trigger Dry-Run -> invokes engine build & deploy in dry_run=True mode AND stays on tab-services (no bounce-back!)
            await pilot.click("#btn-dry-run")
            await pilot.pause(0.25)
            assert app.query_one("#main-tabs", TabbedContent).active == "tab-services"
            assert len(engine.build_calls) == 1 and engine.build_calls[0].dry_run is True
            assert len(engine.deploy_calls) == 1 and engine.deploy_calls[0].dry_run is True

            # Switch back to Tab 2 and test Live Deploy confirmation modal (cancel -> ok)
            await pilot.press("2")
            await pilot.pause(0.15)
            await pilot.click("#btn-deploy")
            await pilot.pause(0.15)
            # Modal is open; no live build submitted yet
            assert len(engine.build_calls) == 1
            await pilot.click("#btn-confirm-cancel")
            await pilot.pause(0.15)
            assert len(engine.build_calls) == 1

            # Confirm live deploy -> submits build & deploy and switches cleanly to tab-services
            await pilot.click("#btn-deploy")
            await pilot.pause(0.15)
            await pilot.click("#btn-confirm-ok")
            await pilot.pause(0.25)
            assert app.query_one("#main-tabs", TabbedContent).active == "tab-services"
            assert len(engine.build_calls) == 2 and engine.build_calls[1].dry_run is False
            assert len(engine.deploy_calls) == 2 and engine.deploy_calls[1].dry_run is False

            # Switch to Tab 3: Budget & Perf Matrix
            await pilot.press("3")
            await pilot.pause(0.1)
            assert app.query_one("#main-tabs", TabbedContent).active == "tab-matrix"
            xtbl = app.query_one("#matrix-table", DataTable)
            assert xtbl.row_count == 3

            # Press c -> opens GCP Auth & Setup guide modal, runs doctor, and bootstrap works
            await pilot.press("c")
            await pilot.pause(0.2)
            assert "dev@example.com" in str(app.screen.query_one("#gcp-doctor-body", Static).render())
            app.screen.query_one("#gcp-project-input", Input).value = "new-gcp-proj"
            await pilot.click("#btn-gcp-bootstrap")
            await pilot.pause(0.2)
            assert engine.bootstrap_calls == [("new-gcp-proj", "us-central1")]
            assert engine.config.project_id == "new-gcp-proj"

    try:
        asyncio.run(_run())
    finally:
        set_catalog_factory(None)


def test_tui_quota_request_modal_submit_and_switch_preset():
    set_catalog_factory(lambda _cfg: FakeCatalog())
    engine = FakeTuiEngine()
    quota_requests: list[tuple[str, float, bool]] = []

    def _fetch_gpu_quotas():
        return {
            "nvidia-l4": {"non_zonal": 0, "zonal": 0},
            "nvidia-rtx-pro-6000": {"non_zonal": 3000, "zonal": 0},
        }

    def _check_gpu_quota(preset_id: str, *, zonal_redundancy: bool = False, quotas=None):
        if preset_id == "l4-24g":
            return False, "GCP 项目在 us-central1 无 l4-24g (nvidia-l4) 非冗余配额（当前可用: rtx6000-48g (非冗余)）"
        return True, ""

    def _request_quota(target: str, *, value=None, zonal=False, region=None, email="", justification="", dry_run=False):
        quota_requests.append((target, float(value or 3), bool(zonal)))
        return {
            "ok": True,
            "submitted": True,
            "label": "NVIDIA L4 GPU (非冗余)",
            "unit_label": "张 GPU",
            "current_display": 0,
            "requested_display": float(value or 3),
            "preference_id": "crgpu-l4-nonzonal-us-central1",
            "console_url": "https://console.cloud.google.com/iam-admin/quotas?project=demo-proj",
            "immediately_granted": False,
        }

    engine.fetch_gpu_quotas = _fetch_gpu_quotas  # type: ignore[attr-defined]
    engine.check_gpu_quota_for_preset = _check_gpu_quota  # type: ignore[attr-defined]
    engine.request_quota_increase = _request_quota  # type: ignore[attr-defined]
    engine.quota_console_url = lambda: "https://console.cloud.google.com/iam-admin/quotas?project=demo-proj"  # type: ignore[attr-defined]

    async def _run():
        app = CrGpuApp(engine, initial_tab="tab-deploy")
        async with app.run_test(size=(148, 42)) as pilot:
            await pilot.pause(0.25)
            # Switch to 0-quota l4-24g -> deploy button turns into clickable 申请该卡配额
            app._selected_gpu = "l4-24g"
            app._refresh_deploy_telemetry()
            await pilot.pause(0.1)
            btn = app.query_one("#btn-deploy", Button)
            assert btn.disabled is False
            assert "申请该卡配额" in str(btn.label)

            # Click -> opens QuotaRequestScreen -> submit 4 GPUs
            await pilot.click("#btn-deploy")
            await pilot.pause(0.15)
            app.screen.query_one("#quota-value-input", Input).value = "4"
            await pilot.click("#btn-quota-submit")
            await pilot.pause(0.2)
            assert quota_requests == [("l4-24g", 4.0, False)]

            # Open again -> click 切到 rtx6000-48g -> unlocks 构建并部署
            await pilot.click("#btn-deploy")
            await pilot.pause(0.15)
            await pilot.click("#btn-quota-switch")
            await pilot.pause(0.15)
            assert app._selected_gpu == "rtx6000-48g"
            assert "构建并部署" in str(app.query_one("#btn-deploy", Button).label)

    try:
        asyncio.run(_run())
    finally:
        set_catalog_factory(None)
