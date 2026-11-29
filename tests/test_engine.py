import json
import stat
import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import yaml

from crgpu.auth import REDACTED, Keychain, service_key_ref
from crgpu.contracts import (
    AuthError, AuthMode, BudgetExceededError, BuildRequest, CrGpuError, DeployRequest, GcloudError,
    GlobalConfig, HourlyBudgetPolicy, QuotaExceededError, RunnerType, RuntimeState, ServiceNotFoundError,
)
from crgpu.engine import create_engine
from crgpu.gcloud import Gcloud
from crgpu.integrations import GATEWAY_TOKEN_REF, NewApiClient, ResmanClient, read_gateway_token

MOCK_KEY = "test-only-bearer-key"
CLOUD_URL = "https://demo-123.us-central1.run.app"
EPOCH = 1_750_000_000


def remote_service(url=CLOUD_URL):
    return {"status": {"url": url, "latestReadyRevisionName": "demo-001", "conditions": [{"type": "Ready", "status": "True"}]}}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    gcloud = Mock(spec=Gcloud)
    gcloud.describe_service.return_value = remote_service()
    gcloud.replace_service.return_value = remote_service()
    gcloud.get_image_size_gb.return_value = 17
    gcloud.delete_service.return_value = True
    keychain = Mock(spec=Keychain)
    keychain.get.return_value = MOCK_KEY
    new_api = Mock(spec=NewApiClient)
    new_api.upsert_channel.return_value = 5
    resman = Mock(spec=ResmanClient)
    resman.sync_new_api.return_value = True
    now = [float(EPOCH)]
    http_options = []
    default_http = Mock(side_effect=AssertionError("Unexpected HTTP request"))

    def client_factory(**kwargs):
        http_options.append(kwargs)
        mocked_options = {name: value for name, value in kwargs.items() if name not in {"proxy", "trust_env"}}
        return httpx.Client(**mocked_options, trust_env=False, transport=httpx.MockTransport(default_http))

    def wait(seconds):
        now[0] += seconds

    monkeypatch.setattr("crgpu.engine.generate_api_key", lambda: MOCK_KEY)
    engine = create_engine(
        tmp_path, gcloud=gcloud, keychain=keychain, new_api=new_api, resman=resman,
        http_client_factory=client_factory, clock=lambda: now[0], monotonic=lambda: now[0], poll_wait=wait,
    )
    return engine, gcloud, keychain, new_api, resman, now, default_http, http_options


def request(**kwargs):
    fields = dict(name="demo", image="demo:q6k", preset_id="l4-24g", budget=HourlyBudgetPolicy(2))
    fields.update(kwargs)
    return DeployRequest(**fields)


def test_config_roundtrip_is_toml_and_updates_clients(setup, tmp_path):
    engine, gcloud, _, new_api, resman, *_ = setup
    config = GlobalConfig(project_id="example", ar_repo="模型", gcloud_bin='path with "quotes"\\folder\n', regional_memory_quota_gi=96)
    saved = Path(engine.save_config(config))
    assert saved == tmp_path / "config.toml"
    assert tomllib.loads(saved.read_text())["gcloud_bin"] == config.gcloud_bin
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert engine.load_config() == config == gcloud.config == new_api.config == resman.config
    with pytest.raises(CrGpuError, match="plaintext credential"):
        engine.save_config(replace(config, proxy_url="http://user:pw@proxy.example"))
    assert engine.load_config() == config


def test_dry_run_is_redacted_and_has_no_external_side_effects(setup, tmp_path):
    engine, gcloud, keychain, new_api, resman, *_ = setup
    result = engine.deploy(request(dry_run=True, runner=RunnerType.OLLAMA))
    assert not result.deployed and result.record.auth_mode == AuthMode.SIDECAR
    assert result.cost.max_total_usd_per_hour == pytest.approx(1.11492)
    assert REDACTED in result.dry_run_yaml and MOCK_KEY not in result.dry_run_yaml
    assert yaml.safe_load(result.dry_run_yaml)["kind"] == "Service"
    assert result.warnings and engine.list_services() == []
    assert not (tmp_path / "services.json").exists()
    for adapter in (gcloud, keychain, new_api, resman):
        assert adapter.mock_calls == []


def test_deploy_gates_before_credentials_or_cloud_calls(setup):
    engine, gcloud, keychain, *_ = setup
    with pytest.raises(BudgetExceededError) as err:
        engine.deploy(request(preset_id="rtx6000-96g"))
    assert err.value.suggested_presets == ["l4-24g", "rtx6000-48g"]
    with pytest.raises(QuotaExceededError):
        engine.deploy(request(preset_id="rtx6000-48g", budget=HourlyBudgetPolicy(4), max_instances=2))
    with pytest.raises(BudgetExceededError):
        engine.deploy(request(budget=HourlyBudgetPolicy(1.05), runner=RunnerType.OLLAMA))
    assert gcloud.mock_calls == keychain.mock_calls == []


def test_deploy_is_vendor_neutral_by_default_and_triggers_lifecycle_hooks(setup, tmp_path):
    engine, gcloud, keychain, new_api, resman, *_ = setup
    keychain.get.return_value = None
    hooks_seen = []

    def fake_hook(cmd, *, event, record):
        hooks_seen.append((cmd, event, record.name, record.url))
        return True

    engine._hooks.run = fake_hook
    engine.save_config(
        replace(
            engine.config,
            post_deploy_hook="./notify.sh",
            post_sleep_hook="./notify-sleep.sh",
        )
    )
    result = engine.deploy(request())
    assert result.deployed and not result.new_api_registered and not result.resman_synced
    new_api.upsert_channel.assert_not_called()
    resman.sync_new_api.assert_not_called()
    assert hooks_seen == [("./notify.sh", "deploy", "demo", CLOUD_URL)]
    engine.sleep("demo")
    assert hooks_seen[-1][:3] == ("./notify-sleep.sh", "sleep", "demo")


def test_deploy_persists_reference_and_registers_when_optional_adapters_enabled(setup, tmp_path):
    engine, gcloud, keychain, new_api, resman, *_ = setup
    engine.save_config(replace(engine.config, gateway_type="new-api", new_api_url="http://127.0.0.1:3000", resman_project_dir=str(tmp_path)))
    keychain.get.return_value = None
    result = engine.deploy(request(register_new_api=True, sync_resman=True))
    ref = service_key_ref("demo")
    keychain.set.assert_called_once_with(ref, MOCK_KEY)
    record, manifest = gcloud.replace_service.call_args.args
    assert MOCK_KEY in manifest
    assert result.deployed and result.new_api_registered and result.resman_synced
    assert result.cost.storage_usd_per_month == 1.65
    assert (record.url, record.last_revision, record.new_api_channel_id) == (CLOUD_URL, "demo-001", 5)
    new_api.upsert_channel.assert_called_once_with(record, MOCK_KEY)
    resman.sync_new_api.assert_called_once_with()
    state = tmp_path / "services.json"
    assert MOCK_KEY not in state.read_text() and "LLAMA_API_KEY" not in state.read_text()
    assert stat.S_IMODE(state.stat().st_mode) == 0o600
    persisted = engine.get_service("demo")
    assert persisted == record and persisted.secret_ref == ref
    statuses = engine.format_status_dict(engine.status(refresh_live=False))
    assert MOCK_KEY not in json.dumps(statuses) and statuses[0]["name"] == "demo"
    assert statuses[0]["live_state"] == "running"


def test_plaintext_keys_rejected_before_deploy(setup, tmp_path):
    engine, gcloud, keychain, *_ = setup
    with pytest.raises(CrGpuError, match="credentials") as err:
        engine.deploy(request(extra_env={"MY_API_KEY": MOCK_KEY}))
    assert MOCK_KEY not in str(err.value) and keychain.mock_calls == []
    with pytest.raises(CrGpuError, match="contains the API key"):
        engine.deploy(request(extra_env={"NAME": f"prefix-{MOCK_KEY}"}))
    assert not (tmp_path / "services.json").exists() and gcloud.mock_calls == []


def test_deploy_integration_failure_keeps_service_managed(setup, tmp_path):
    engine, gcloud, _, new_api, resman, *_ = setup
    engine.save_config(replace(engine.config, gateway_type="new-api", new_api_url="http://127.0.0.1:3000", resman_project_dir=str(tmp_path)))
    gcloud.get_image_size_gb.side_effect = GcloudError("oops")
    new_api.upsert_channel.side_effect = CrGpuError(MOCK_KEY)
    resman.sync_new_api.return_value = False
    result = engine.deploy(request(register_new_api=True, sync_resman=True))
    assert result.deployed and not result.new_api_registered and not result.resman_synced
    assert len(result.warnings) == 3 and all(MOCK_KEY not in warning for warning in result.warnings)
    assert engine.get_service("demo").state == RuntimeState.RUNNING


@pytest.mark.parametrize("cpu,memory", [("10", "40Gi"), ("10000m", "40960Mi")])
def test_adopt_uses_cloud_settings_and_preserves_legacy_key_for_redeploy(setup, tmp_path, cpu, memory):
    engine, gcloud, keychain, *_ = setup
    description = remote_service()
    description["metadata"] = {"annotations": {"run.googleapis.com/invoker-iam-disabled": "true"}}
    description["spec"] = {"template": {
        "metadata": {"annotations": {"run.googleapis.com/gpu-zonal-redundancy-disabled": "true", "autoscaling.knative.dev/maxScale": "1"}},
        "spec": {"containers": [{
            "image": "us-central1-docker.pkg.dev/test/models/demo:q6k",
            "env": [
                {"name": "LLAMA_API_KEY", "value": MOCK_KEY},
                {"name": "LLAMA_ARG_MODEL", "value": "/models/quant.gguf"},
                {"name": "LLAMA_ARG_ALIAS", "value": "demo-alias"},
                {"name": "LLAMA_ARG_CTX_SIZE", "value": "16384"},
                {"name": "LLAMA_ARG_FLASH_ATTN", "value": "on"},
            ],
            "resources": {"limits": {"nvidia.com/gpu": "0.5", "cpu": cpu, "memory": memory}},
            "ports": [{"containerPort": 9000}],
        }], "nodeSelector": {"run.googleapis.com/accelerator": "nvidia-rtx-pro-6000"}},
    }}
    gcloud.describe_service.return_value = description
    ref = "keychain://resman/api/crgpu-legacy-demo"
    record = engine.adopt("demo", preset_id="rtx6000-48g", max_hourly_usd=2, secret_ref=ref, new_api_channel_id=5)
    assert record.secret_ref == ref and record.port == 9000 and record.runner == RunnerType.LLAMA_CPP
    assert record.model_path == "/models/quant.gguf" and record.ctx_size == 16384
    assert record.model_alias == "demo-alias" and record.extra_env == {"LLAMA_ARG_FLASH_ATTN": "on"}
    gcloud.replace_service.assert_not_called()
    assert MOCK_KEY not in (tmp_path / "services.json").read_text()
    result = engine.deploy(request())
    assert result.record.secret_ref == ref == keychain.get.call_args.args[0]
    keychain.set.assert_not_called()


@pytest.mark.parametrize(
    "limits,error",
    [
        ({"cpu": "8", "memory": "32Gi"}, r"CPU limit.*4 vCPU"),
        ({"cpu": "4000m", "memory": "32768Mi"}, r"memory limit.*16 GiB"),
        ({"memory": "16Gi"}, "CPU limit"),
        ({"cpu": "4", "memory": "unknown"}, "memory limit"),
    ],
)
def test_adopt_rejects_different_or_unverifiable_compute_limits(setup, limits, error):
    engine, gcloud, keychain, *_ = setup
    description = remote_service()
    description["spec"] = {"template": {
        "metadata": {"annotations": {"autoscaling.knative.dev/maxScale": "1"}},
        "spec": {
            "containers": [{"image": "docker.io/example/llama.cpp:test", "resources": {"limits": {"nvidia.com/gpu": "1", **limits}}}],
            "nodeSelector": {"run.googleapis.com/accelerator": "nvidia-l4"},
        },
    }}
    gcloud.describe_service.return_value = description
    with pytest.raises(CrGpuError, match=error):
        engine.adopt("demo", preset_id="l4-24g", max_hourly_usd=2, secret_ref=service_key_ref("demo"))
    assert engine.list_services() == []
    keychain.get.assert_not_called()


def test_adopt_rejects_missing_remote(setup):
    engine, gcloud, *_ = setup
    gcloud.describe_service.return_value = None
    with pytest.raises(ServiceNotFoundError):
        engine.adopt("demo", preset_id="l4-24g", max_hourly_usd=2, secret_ref=service_key_ref("demo"))


def test_sleep_retains_image_key_and_wake_recreates_and_polls(setup):
    engine, gcloud, keychain, new_api, _, now, http, options = setup
    engine.save_config(replace(engine.config, proxy_url="http://proxy:7890", gateway_type="new-api", new_api_url="http://127.0.0.1:3000"))
    deployed = engine.deploy(request(register_new_api=True))
    ref, image = deployed.record.secret_ref, deployed.record.image
    sleep = engine.sleep("demo", disable_new_api_channel=True)
    assert sleep.was_active and sleep.service_deleted and sleep.new_api_channel_disabled
    assert sleep.image_retained == image
    assert sleep.estimated_saved_idle_usd == pytest.approx(deployed.cost.max_total_usd_per_hour / 4)
    assert engine.get_service("demo").state == RuntimeState.SLEEPING
    new_api.set_channel_enabled.assert_called_once_with(5, False)
    assert not engine.sleep("demo").service_deleted
    gcloud.delete_service.assert_called_once()

    now[0] += 123
    http.side_effect = [httpx.Response(503), httpx.Response(200)]
    wake = engine.wake("demo", timeout_seconds=10)
    assert wake.ready and wake.redeployed and wake.elapsed_seconds == 2
    assert engine.get_service("demo").last_woken_at != deployed.record.last_woken_at
    assert engine.get_service("demo").secret_ref == ref == keychain.get.call_args.args[0]
    assert options[-1]["proxy"] == "http://proxy:7890"
    record, _ = new_api.upsert_channel.call_args.args
    assert record.name == "demo" and record.new_api_channel_id == 5


def test_wake_uses_existing_service_and_preserves_session_start(setup):
    engine, gcloud, _, new_api, _, now, http, _ = setup
    original = engine.deploy(request(register_new_api=True)).record.last_woken_at
    now[0] += 300
    http.side_effect = [httpx.Response(200)]
    result = engine.wake("demo")
    assert result.ready and not result.redeployed
    assert engine.get_service("demo").last_woken_at == original
    gcloud.replace_service.assert_called_once()
    new_api.set_channel_enabled.assert_called_once_with(5, True)


def test_cancelled_wake_after_remote_deletion_keeps_watchdog_anchor(setup):
    engine, gcloud, _, _, _, now, http, _ = setup
    deployed = engine.deploy(request()).record
    now[0] += 3600
    gcloud.describe_service.return_value = None
    http.side_effect = KeyboardInterrupt()
    result = engine.wake("demo")
    assert result.redeployed and not result.ready and "cancelled" in result.warnings[0]
    assert engine.get_service("demo").last_woken_at != deployed.last_woken_at


def test_sleep_during_health_polling_leaves_service_sleeping(setup):
    engine, _, _, new_api, _, _, http, _ = setup
    engine.deploy(request(register_new_api=True))

    def handle(req):
        engine.sleep("demo", disable_new_api_channel=True)
        return httpx.Response(200)

    http.side_effect = handle
    wake = engine.wake("demo")
    assert not wake.ready and "changed during health polling" in wake.warnings[0]
    assert engine.get_service("demo").state == RuntimeState.SLEEPING
    new_api.set_channel_enabled.assert_called_once_with(5, False)


def test_guard_warns_and_sleeps_at_the_cap(setup):
    engine, gcloud, _, new_api, *_ = setup
    cost = engine.estimate_cost("l4-24g")
    cap = cost.max_total_usd_per_hour * 1.25
    engine.deploy(request(budget=HourlyBudgetPolicy(cap, auto_sleep_minutes=0), register_new_api=True))
    [warning] = engine.guard_once(now_ts=EPOCH + 3600)
    assert warning.action == "warn" and warning.ratio == pytest.approx(0.8)
    gcloud.delete_service.assert_not_called()
    [slept] = engine.guard_once("demo", now_ts=EPOCH + 4500)
    assert slept.action == "slept_budget" and slept.state == RuntimeState.SLEEPING
    assert slept.accrued_usd == pytest.approx(cap)
    gcloud.delete_service.assert_called_once_with("demo", project=engine.config.project_id, region=engine.config.region)
    new_api.set_channel_enabled.assert_called_once_with(5, False)
    assert engine.get_service("demo").state == RuntimeState.SLEEPING
    assert engine.guard_once()[0].action == "skipped"


def test_guard_sleeps_on_timeout_and_retries_failed_deletion(setup):
    engine, gcloud, *_ = setup
    engine.deploy(request(budget=HourlyBudgetPolicy(2, auto_sleep_minutes=5)))
    gcloud.delete_service.side_effect = [GcloudError("no permission"), True]
    [failed] = engine.guard_once(now_ts=EPOCH + 301)
    assert failed.action == "sleep_failed" and failed.state == RuntimeState.RUNNING
    assert "next guard tick will retry" in failed.message
    assert engine.get_service("demo").state == RuntimeState.RUNNING
    assert engine.guard_once(now_ts=EPOCH + 302)[0].action == "slept_idle"
    assert engine.get_service("demo").state == RuntimeState.SLEEPING


def test_gateway_headers_prefer_keychain_over_configured_file(setup, tmp_path):
    engine, _, keychain, *_ = setup
    gateway_env = tmp_path / "gateway.env"
    gateway_env.write_text("NEW_API_KEY=file-only-key\n")
    engine.config.new_api_gateway_env = str(gateway_env)
    assert engine._gateway_headers() == {"Authorization": f"Bearer {MOCK_KEY}"}
    keychain.get.assert_called_once_with(GATEWAY_TOKEN_REF)


def test_gateway_headers_fall_back_to_configured_file(setup, tmp_path):
    engine, _, keychain, *_ = setup
    keychain.get.return_value = None
    gateway_env = tmp_path / "gateway.env"
    gateway_env.write_text("export PERSONAL_NEWAPI_KEY='local-test-key'\n")
    engine.config.new_api_gateway_env = str(gateway_env)
    assert engine._gateway_headers() == {"Authorization": "Bearer local-test-key"}
    keychain.get.assert_called_once_with(GATEWAY_TOKEN_REF)
    gateway_env.unlink()
    with pytest.raises(AuthError, match="no gateway token file was found"):
        engine._gateway_headers()


def test_build_dry_run_and_staged_cleanup(setup):
    engine, gcloud, *_ = setup
    source = f"gs://{engine.config.staging_bucket}/tmp"
    req = BuildRequest("demo", source, "model.gguf", "mm.gguf", dry_run=True)
    preview = engine.build_image(req)
    assert preview.status == "DRY_RUN" and "compression=zstd" in preview.dry_run_yaml
    gcloud.submit_build.assert_not_called()
    gcloud.submit_build.return_value = {
        "id": "b", "status": "SUCCESS", "logUrl": "https://example.com/b",
        "startTime": "2026-11-28T07:00:00Z", "finishTime": "2026-11-28T07:03:00Z",
    }
    gcloud.cleanup_gcs_objects.return_value = True
    result = engine.build_image(replace(req, dry_run=False))
    assert result.build_id == "b" and result.status == "SUCCESS" and result.cleaned_gcs
    assert result.duration_seconds == 180 and result.estimated_build_usd == pytest.approx(0.0468)
    gcloud.cleanup_gcs_objects.assert_called_once_with([f"{source}/model.gguf", f"{source}/mm.gguf"])


@pytest.mark.parametrize("via_new_api", [False, True])
def test_test_service_walks_openai_endpoints_and_redacts_reply(setup, via_new_api):
    engine, _, keychain, _, _, _, http, options = setup
    if via_new_api:
        engine.save_config(replace(engine.config, gateway_type="new-api", new_api_url="http://127.0.0.1:3000"))
    engine.deploy(request(model_alias="qwen-local"))
    gateway_key = "fake-gateway-key"
    keychain.get.side_effect = lambda ref: gateway_key if ref == GATEWAY_TOKEN_REF else MOCK_KEY
    auth = f"Bearer {gateway_key if via_new_api else MOCK_KEY}"

    def handle(req):
        path = req.url.path
        if path == "/health":
            assert "authorization" not in req.headers
            return httpx.Response(200)
        if path == "/v1/models" and "authorization" not in req.headers:
            return httpx.Response(401)
        assert req.headers["Authorization"] == auth
        assert req.url.host == ("127.0.0.1" if via_new_api else "demo-123.us-central1.run.app")
        if path == "/v1/models":
            return httpx.Response(200)
        assert path == "/v1/chat/completions"
        assert json.loads(req.content)["model"] == "qwen-local"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": f"OK {MOCK_KEY} {gateway_key if via_new_api else ''}"}}],
            "timings": {"predicted_per_second": 88},
        })

    http.side_effect = handle
    result = engine.test_service("demo", via_new_api=via_new_api)
    assert result.health_ok and result.unauth_rejected_401 and result.models_ok and result.chat_ok
    assert not result.error and result.tokens_per_sec == 88
    assert MOCK_KEY not in result.reply_preview and gateway_key not in result.reply_preview
    assert result.reply_preview.startswith("OK " + REDACTED)
    paths = [call.args[0].url.path for call in http.call_args_list]
    assert paths == ["/health", "/v1/models", "/v1/models", "/v1/chat/completions"]
    if via_new_api:
        assert options[-1]["trust_env"] is False


def test_iam_uses_identity_token_and_skips_unauthenticated_probe(setup):
    engine, cloud, keychain, new_api, _, _, http, _ = setup
    engine.deploy(request(auth_mode=AuthMode.IAM))
    assert keychain.mock_calls == new_api.mock_calls == []
    cloud.identity_token.return_value = "iam-test-token"

    def handle(req):
        assert req.headers["Authorization"] == "Bearer iam-test-token"
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    http.side_effect = handle
    result = engine.test_service("demo")
    assert result.chat_ok and result.health_ok and result.models_ok and not result.unauth_rejected_401
    assert http.call_count == 3


def test_configure_and_clear_hf_auth_stores_zero_plaintext_on_disk(setup, tmp_path):
    engine, gcloud, keychain, _, _, _, http, _ = setup
    fake_hf_tok = "hf_FakeTestToken1234567890"
    gcloud.sync_secret_manager.return_value = "crgpu-hf-token"

    def handle(req):
        assert req.url.path == "/api/whoami-v2"
        assert req.headers["Authorization"] == f"Bearer {fake_hf_tok}"
        return httpx.Response(200, json={"name": "alice-hf"})

    http.side_effect = handle
    res = engine.configure_hf_auth(fake_hf_tok)
    assert res["username"] == "alice-hf"
    assert res["secret_name"] == "crgpu-hf-token"
    assert res["gcp_synced"] is True
    keychain.set.assert_called_once_with("keychain://crgpu/api/hf-token", fake_hf_tok)
    gcloud.sync_secret_manager.assert_called_once_with("crgpu-hf-token", fake_hf_tok)
    cfg_text = (tmp_path / "config.toml").read_text()
    assert fake_hf_tok not in cfg_text
    assert 'hf_token_secret_name = "crgpu-hf-token"' in cfg_text
    assert 'hf_username = "alice-hf"' in cfg_text

    engine.clear_hf_auth()
    keychain.delete.assert_called_once_with("keychain://crgpu/api/hf-token")
    assert engine.load_config().hf_token_secret_name == ""


def test_gcp_doctor_and_bootstrap_guides_unauthenticated_and_ready_states(setup):
    engine, gcloud, *_ = setup
    # 1. Fresh/unauthenticated state -> ok=False with actionable auth & project guidance
    gcloud.resolve_binary.return_value = "/usr/local/bin/gcloud"
    gcloud.active_account.return_value = ""
    report_unauth = engine.gcp_doctor()
    assert report_unauth.ok is False
    by_key = {c.key: c for c in report_unauth.checks}
    assert by_key["auth"].status == "fail" and "gcp-login" in by_key["auth"].hint

    # 2. Bootstrap enables APIs, creates AR repos, and persists auto-detected project metadata
    gcloud.describe_project.return_value = {"projectId": "prod-gpu-1", "projectNumber": "9988776655"}
    gcloud.ensure_ar_repo.side_effect = [True, True]
    boot = engine.bootstrap_gcp(project_id="prod-gpu-1", region="us-central1")
    assert boot["ok"] is True
    assert boot["project_number"] == "9988776655"
    assert boot["created_ar_repos"] == ["crgpu-models", "ghcr-proxy"]
    assert engine.load_config().service_account == "9988776655-compute@developer.gserviceaccount.com"

    # 3. Healthy doctor check -> ok=True
    gcloud.active_account.return_value = "dev@example.com"
    gcloud.is_billing_enabled.return_value = True
    gcloud.list_enabled_services.return_value = {"run.googleapis.com", "cloudbuild.googleapis.com", "artifactregistry.googleapis.com", "secretmanager.googleapis.com"}
    gcloud.list_ar_repo_names.return_value = {"crgpu-models", "ghcr-proxy"}
    report_ok = engine.gcp_doctor()
    assert report_ok.ok is True
    assert report_ok.active_account == "dev@example.com"
    assert report_ok.missing_apis == [] and report_ok.missing_ar_repos == []


def test_crgpu_setup_command_and_local_hf_token_detection(setup, monkeypatch):
    from typer.testing import CliRunner

    from crgpu.cli import app, set_engine_factory

    engine, gcloud, *_ = setup
    gcloud.resolve_binary.return_value = "/usr/local/bin/gcloud"
    gcloud.active_account.return_value = "dev@example.com"
    gcloud.configured_default_project.return_value = "auto-proj"
    gcloud.list_projects.return_value = [{"project_id": "auto-proj", "name": "Auto", "project_number": "1122334455"}]
    gcloud.describe_project.return_value = {"projectId": "auto-proj", "projectNumber": "1122334455"}
    gcloud.is_billing_enabled.return_value = True
    gcloud.list_enabled_services.return_value = {"run.googleapis.com", "cloudbuild.googleapis.com", "artifactregistry.googleapis.com"}
    gcloud.list_ar_repo_names.return_value = {"crgpu-models", "ghcr-proxy"}
    gcloud.ensure_ar_repo.return_value = False

    monkeypatch.setenv("HF_TOKEN", "hf_LocalCachedToken123456")
    tok, src = engine.detect_local_hf_token()
    assert tok == "hf_LocalCachedToken123456" and "HF_TOKEN" in src

    set_engine_factory(lambda: engine)
    try:
        res = CliRunner().invoke(app, ["setup", "--yes", "--skip-hf", "--json"])
        assert res.exit_code == 0, res.stdout
        payload = json.loads(res.stdout)
        assert payload["ok"] is True
        assert payload["bootstrap"]["project_id"] == "auto-proj"
        assert "hf_LocalCachedToken123456" not in res.stdout
    finally:
        set_engine_factory(None)


def test_build_preflight_catches_hf_403_gated_repo_before_cloud_build(setup):
    engine, gcloud, keychain, _, _, _, http, _ = setup
    engine.save_config(replace(engine.config, hf_username="alice", hf_token_secret_name="crgpu-hf-token"))
    keychain.get.return_value = "hf_TestValidToken123456"
    http.side_effect = [httpx.Response(403, headers={"x-error-code": "GatedRepo"})]
    req = BuildRequest(name="gated-demo", hf_repo="org/Gated-Demo-GGUF", gguf_file="demo.gguf")
    with pytest.raises(AuthError) as err:
        engine.build_image(req)
    assert "https://huggingface.co/org/Gated-Demo-GGUF" in str(err.value)
    assert "403" in str(err.value)
    gcloud.submit_build.assert_not_called()


def test_fetch_gpu_quotas_and_block_zero_quota_preset(setup):
    engine, gcloud, _, _, _, _, http, _ = setup
    engine.save_config(replace(engine.config, project_id="real-proj", region="us-central1"))
    gcloud.access_token.return_value = "fake-gcp-token"
    http.side_effect = [
        httpx.Response(
            200,
            json={
                "metrics": [
                    {
                        "metric": "run.googleapis.com/nvidia_l4_gpu_allocation_no_zonal_redundancy",
                        "consumerQuotaLimits": [{"quotaBuckets": [{"dimensions": {}, "effectiveLimit": None}]}],
                    },
                    {
                        "metric": "run.googleapis.com/nvidia_rtx_pro_6000_gpu_allocation_no_zonal_redundancy",
                        "consumerQuotaLimits": [
                            {"quotaBuckets": [{"dimensions": {"region": "us-central1"}, "effectiveLimit": "3000"}]}
                        ],
                    },
                ]
            },
        )
    ]
    quotas = engine.fetch_gpu_quotas()
    assert quotas == {
        "nvidia-l4": {"non_zonal": 0, "zonal": 0},
        "nvidia-rtx-pro-6000": {"non_zonal": 3000, "zonal": 0},
    }
    ok_l4, msg_l4 = engine.check_gpu_quota_for_preset("l4-24g", zonal_redundancy=False, quotas=quotas)
    assert not ok_l4 and "rtx6000-48g (非冗余)" in msg_l4
    ok_48, _ = engine.check_gpu_quota_for_preset("rtx6000-48g", zonal_redundancy=False, quotas=quotas)
    assert ok_48 is True
    ok_48_zonal, _ = engine.check_gpu_quota_for_preset("rtx6000-48g", zonal_redundancy=True, quotas=quotas)
    assert ok_48_zonal is False


def test_build_preflight_blocks_draft_filename_and_bad_gguf_header_before_cloud_build(setup):
    import struct

    engine, gcloud, _, _, _, _, http, _ = setup
    # 1. Static filename rejection (0 HTTP calls, 0 Cloud Build calls)
    req_aux = BuildRequest(name="bad-draft", hf_repo="org/Demo-GGUF", gguf_file="Demo-MTP-draft.gguf")
    with pytest.raises(CrGpuError, match="非独立模型权重"):
        engine.build_image(req_aux)
    gcloud.submit_build.assert_not_called()

    # 2. Fork-only quantization rejection
    req_fork = BuildRequest(name="bad-fork", hf_repo="org/Demo-GGUF", gguf_file="Demo-NariQ-2.0bpw.gguf")
    with pytest.raises(CrGpuError, match="NariQ"):
        engine.build_image(req_fork)
    gcloud.submit_build.assert_not_called()

    # 3. Binary GGUF header inspection catches disguised draft head (HEAD 200 -> Range 206 with 34 tensors / 49 blocks)
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 34, 3)
    for k, v in [("general.type", "model"), ("general.architecture", "qwen4exp"), ("qwen4exp.block_count", 49)]:
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<IQ", 8, len(vb)) + vb
        else:
            buf += struct.pack("<II", 4, v)
    http.side_effect = [
        httpx.Response(200),
        httpx.Response(206, content=bytes(buf)),
    ]
    req_sneaky = BuildRequest(name="sneaky-draft", hf_repo="org/Demo-GGUF", gguf_file="Demo-Q8_0.gguf")
    with pytest.raises(CrGpuError, match="signal 11"):
        engine.build_image(req_sneaky)
    gcloud.submit_build.assert_not_called()


def test_deploy_failure_surfaces_cloud_run_crash_logs_and_redacts_secret(setup):
    engine, gcloud, _, _, _, _, _, _ = setup
    gcloud.replace_service.side_effect = GcloudError(
        "gcloud run services failed. ERROR: The user-provided container failed the configured startup probe checks."
    )
    gcloud.recent_service_logs.return_value = [
        f"api_key={MOCK_KEY}",
        "0.01.588.423 I srv    load_model: loading model '/models/model.gguf'",
        "[WARNING] Container terminated on signal 11.",
    ]
    with pytest.raises(GcloudError) as exc:
        engine.deploy(request())
    msg = str(exc.value)
    assert "Container terminated on signal 11." in msg
    assert "SIGSEGV" in msg
    assert MOCK_KEY not in msg
    assert REDACTED in msg


def test_deploy_memory_quota_failure_adds_cooldown_hint_and_cleans_orphan_service(setup):
    engine, gcloud, _, _, _, _, _, _ = setup
    gcloud.replace_service.side_effect = GcloudError(
        "gcloud run services failed. ERROR: (gcloud.run.services.replace) Quota exceeded for total allowable memory per project per region."
    )
    with pytest.raises(GcloudError) as exc:
        engine.deploy(request())
    msg = str(exc.value)
    assert "3–5 分钟冷却时间" in msg
    gcloud.delete_service.assert_called_once_with("demo", region=engine.config.region, project=engine.config.project_id)


def test_deploy_respects_register_new_api_false_even_when_gateway_configured(setup):
    engine, _, _, new_api, _, _, _, _ = setup
    engine.save_config(replace(engine.config, gateway_type="new-api", new_api_url="http://127.0.0.1:3000"))
    res = engine.deploy(request(register_new_api=False))
    assert res.new_api_registered is False
    new_api.upsert_channel.assert_not_called()


def test_list_and_request_cloud_quotas_via_cloudquotas_v1_api(setup):
    from typer.testing import CliRunner
    from crgpu.cli import app as cli_app, set_engine_factory

    engine, gcloud, _, _, _, _, http, _ = setup
    engine.save_config(replace(engine.config, project_id="real-proj", region="us-central1"))
    gcloud.access_token.return_value = "fake-gcp-token"
    gcloud.active_account.return_value = "dev@example.com"

    # 1. list_cloud_quotas parses GPU, milli-GPU, bytes -> GiB and pending preference
    def quota_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if req.method == "GET" and path.endswith("/quotaPreferences"):
            return httpx.Response(
                200,
                json={
                    "quotaPreferences": [
                        {
                            "name": "projects/real-proj/locations/global/quotaPreferences/crgpu-l4-nonzonal-us-central1",
                            "service": "run.googleapis.com",
                            "quotaId": "NvidiaL4GpuAllocNoZonalRedundancyPerProjectRegion",
                            "dimensions": {"region": "us-central1"},
                            "quotaConfig": {"preferredValue": "3"},
                            "reconciling": True,
                        }
                    ]
                },
            )
        if req.method == "GET" and "NvidiaL4GpuAllocNoZonalRedundancy" in path:
            return httpx.Response(200, json={"quotaIncreaseEligibility": {"isEligible": True}, "dimensionsInfos": [{"details": {}, "applicableLocations": ["us-central1"]}]})
        if req.method == "GET" and "NvidiaL4GpuAllocPerProjectRegion" in path:
            return httpx.Response(200, json={"quotaIncreaseEligibility": {"isEligible": True}, "dimensionsInfos": [{"details": {}, "applicableLocations": ["us-central1"]}]})
        if req.method == "GET" and "NvidiaRtxPro6000GpuAllocNoZonalRedundancy" in path:
            return httpx.Response(200, json={"quotaIncreaseEligibility": {"isEligible": True}, "dimensionsInfos": [{"dimensions": {"region": "us-central1"}, "details": {"value": "3000"}}]})
        if req.method == "GET" and "NvidiaRtxPro6000GpuAllocPerProjectRegion" in path:
            return httpx.Response(200, json={"quotaIncreaseEligibility": {"isEligible": True}, "dimensionsInfos": [{"details": {}, "applicableLocations": ["us-central1"]}]})
        if req.method == "GET" and "MemAllocPerProjectRegion" in path:
            return httpx.Response(200, json={"quotaIncreaseEligibility": {"isEligible": True}, "dimensionsInfos": [{"dimensions": {"region": "us-central1"}, "details": {"value": str(40 * 1024**3)}}]})
        if req.method == "PATCH" and "/quotaPreferences/" in path:
            body = json.loads(req.content)
            return httpx.Response(
                200,
                json={
                    "name": f"projects/real-proj/locations/global/quotaPreferences/{path.rsplit('/', 1)[-1]}",
                    "quotaConfig": {"preferredValue": body["quotaConfig"]["preferredValue"]},
                    "reconciling": True,
                },
            )
        return httpx.Response(404)

    http.side_effect = quota_handler
    listed = engine.list_cloud_quotas()
    by_key = {q["key"]: q for q in listed["quotas"]}
    assert by_key["l4-nonzonal"]["current_display"] == 0
    assert by_key["l4-nonzonal"]["preference"]["reconciling"] is True
    assert by_key["rtx6000-nonzonal"]["current_display"] == 3.0
    assert by_key["memory"]["current_display"] == 40.0

    # 2. Reject requesting value <= current
    with pytest.raises(CrGpuError, match="不大于当前已有配额"):
        engine.request_quota_increase("memory", value=40)

    # 3. Dry-run memory 80 GiB converts accurately to bytes without PATCH
    dry = engine.request_quota_increase("memory", value=80, dry_run=True)
    assert dry["dry_run"] is True and dry["submitted"] is False
    assert dry["requested_raw"] == 80 * 1024**3
    assert dry["contact_email"] == "dev@example.com"

    # 4. Live PATCH for l4-24g submits exact payload via CLI `--yes --json`
    set_engine_factory(lambda: engine)
    try:
        runner = CliRunner()
        res = runner.invoke(cli_app, ["quota", "request", "l4-24g", "--value", "3", "--yes", "--json"])
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        assert payload["submitted"] is True
        assert payload["requested_raw"] == 3
        assert payload["reconciling"] is True
        assert payload["preference_id"] == "crgpu-l4-nonzonal-us-central1"
    finally:
        set_engine_factory(None)


def test_usage_snippets_render_bearer_iam_and_gateway_without_secrets():
    from io import StringIO
    from rich.console import Console
    from crgpu.ui import build_usage_snippets, render_deploy_result, render_test_result, render_wake_result
    from crgpu.contracts import CostEstimate, DeployResult, ServiceRecord, TestResult, WakeResult

    rec = ServiceRecord(
        name="demo-llm",
        image="us-central1-docker.pkg.dev/p/r/demo-llm:q4",
        preset_id="rtx6000-48g",
        runner=RunnerType.LLAMA_CPP,
        auth_mode=AuthMode.BEARER,
        secret_ref="keychain://crgpu/api/crgpu-demo-llm",
        model_alias="demo-llm",
        region="us-central1",
        project_id="p",
        url="https://demo-llm.us-central1.run.app",
        budget=HourlyBudgetPolicy(2.0),
        new_api_channel_id=9,
    )
    sn = build_usage_snippets(rec, gateway_url="http://127.0.0.1:3000")
    assert sn["base_url"] == "https://demo-llm.us-central1.run.app/v1"
    assert sn["gateway_base_url"] == "http://127.0.0.1:3000/v1"
    assert 'security find-generic-password -s "crgpu.api" -a "crgpu-demo-llm" -w' in sn["curl_multiline"]
    assert "crgpu test demo-llm" in sn["test_cmd"]
    assert "crgpu sleep demo-llm" in sn["sleep_cmd"]

    # IAM mode uses gcloud identity token instead of Keychain
    iam_rec = replace(rec, auth_mode=AuthMode.IAM, secret_ref="", new_api_channel_id=None)
    sn_iam = build_usage_snippets(iam_rec)
    assert "gcloud auth print-identity-token" in sn_iam["curl_multiline"]

    # Rich renderers include usage examples panel on deploy / wake / test success
    buf = StringIO()
    con = Console(file=buf, width=120, force_terminal=False)
    cost = CostEstimate("rtx6000-48g", 1, False, 0.66, 0.65, 0.29, 1.59, 1.59, 0.00044)
    con.print(render_deploy_result(DeployResult(rec, cost, True), gateway_url="http://127.0.0.1:3000"))
    con.print(render_wake_result(WakeResult("demo-llm", rec.url, True, False, 5.0, 200, 1.59, 2.0), record=rec))
    con.print(render_test_result(TestResult("demo-llm", rec.url, True, 100.0, True, True, True, 200.0, "OK", 88.0), auth_mode=AuthMode.BEARER, record=rec))
    rendered = buf.getvalue()
    assert rendered.count("快速调用与测试样例") == 3
    assert "curl -sS https://demo-llm.us-central1.run.app/v1/chat/completions" in rendered
