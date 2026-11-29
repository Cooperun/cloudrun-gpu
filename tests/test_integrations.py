import json
import subprocess
from unittest.mock import Mock

import httpx
import pytest

from crgpu.contracts import AuthError, AuthMode, CrGpuError, GlobalConfig, RunnerType, ServiceRecord
from crgpu.integrations import HookRunner, NewApiClient, ResmanClient, read_gateway_token


@pytest.fixture
def config(tmp_path):
    credentials = tmp_path / "credentials.txt"
    credentials.write_text("后台地址：http://127.0.0.1:3000\n管理员：admin\n密码：mock-password\n")
    return GlobalConfig(
        gateway_type="new-api",
        new_api_url="http://127.0.0.1:3000",
        new_api_creds_file=str(credentials),
        resman_project_dir=str(tmp_path),
    )


@pytest.fixture
def record():
    return ServiceRecord(
        "demo", "example", "l4-24g", RunnerType.LLAMA_CPP, AuthMode.BEARER, "keychain://resman/api/crgpu-demo",
        "demo-model", "us-central1", "demo-project", url="https://demo.run.app",
    )


def test_channel_create_update_and_enable_disable(config, record):
    channels = []
    writes = []

    def handle(request):
        path, method = request.url.path, request.method
        if path == "/api/user/login":
            assert json.loads(request.content) == {"username": "admin", "password": "mock-password"}
            return httpx.Response(200, json={"success": True, "data": {"access_token": "admin-token", "user": {"id": 5}}})
        assert request.headers["Authorization"] == "Bearer admin-token"
        assert request.headers["New-Api-User"] == "5"
        if method == "GET":
            return httpx.Response(200, json={"success": True, "data": {"items": channels, "total": len(channels)}})
        payload = json.loads(request.content)
        writes.append((method, path, payload))
        if path == "/api/channel/17/status":
            channels[0]["status"] = payload["status"]
        elif method == "POST":
            assert payload["mode"] == "single"
            channels.append({**payload["channel"], "id": 17})
        elif method == "PUT":
            assert "status" not in payload
            channels[0].update(payload)
        return httpx.Response(200, json={"success": True})

    client = NewApiClient(config, lambda **kwargs: httpx.Client(**kwargs, transport=httpx.MockTransport(handle)))
    assert client.upsert_channel(record, "test-api-key") == 17
    assert channels[0]["base_url"] == record.url and channels[0]["models"] == record.model_alias
    client.set_channel_enabled(17, False)
    assert channels[0]["status"] == 2
    record.new_api_channel_id = 17
    record.url = "https://changed.run.app"
    assert client.upsert_channel(record, "updated-api-key") == 17
    assert channels[0]["key"] == "updated-api-key" and channels[0]["status"] == 1
    assert [item[:2] for item in writes] == [
        ("POST", "/api/channel/"), ("POST", "/api/channel/17/status"),
        ("PUT", "/api/channel/"), ("POST", "/api/channel/17/status"),
    ]


def test_channel_reuses_legacy_name_for_matching_base_url_and_model(config, record):
    def handle(request):
        if request.url.path == "/api/user/login":
            return httpx.Response(200, json={"data": {"access_token": "admin-token", "user": {"id": 5}}})
        if request.method == "GET":
            item = {"id": 5, "name": "UI-managed name", "group": "gpu", "status": 1,
                    "base_url": record.url + "/v1", "models": "other,demo-model"}
            return httpx.Response(200, json={"data": [item]})
        assert request.method == "PUT"
        body = json.loads(request.content)
        assert body["id"] == 5 and body["name"] == "UI-managed name" and body["group"] == "gpu"
        return httpx.Response(200, json={"success": True})

    client = NewApiClient(config, lambda **kwargs: httpx.Client(**kwargs, transport=httpx.MockTransport(handle)))
    assert client.upsert_channel(record, "test-key") == 5


def test_failed_new_api_response_does_not_echo_credentials(config):
    def handle(request):
        return httpx.Response(200, json={"success": False, "message": "mock-password and private-token"})

    client = NewApiClient(config, lambda **kwargs: httpx.Client(**kwargs, transport=httpx.MockTransport(handle)))
    with pytest.raises(CrGpuError) as err:
        client.set_channel_enabled(17, False)
    assert "mock-password" not in str(err.value) and "private-token" not in str(err.value)
    with pytest.raises(CrGpuError, match="channel ID"):
        client.set_channel_enabled(-1, False)


def test_gateway_token_file_is_parsed_without_running_shell(tmp_path):
    path = tmp_path / "gateway.env"
    path.write_text("# notes\nexport PERSONAL_NEWAPI_KEY='sk-mock-key'\n")
    assert read_gateway_token(str(path)) == "sk-mock-key"
    with pytest.raises(AuthError):
        read_gateway_token(str(tmp_path / "missing"))


def test_resman_collect_is_nonfatal(config):
    run = Mock(side_effect=[subprocess.CompletedProcess([], 0, "", ""), subprocess.CompletedProcess([], 1, "", "secret"), FileNotFoundError()])
    sync = ResmanClient(config, run)
    assert sync.sync_new_api() is True
    assert sync.sync_new_api() is False
    assert sync.sync_new_api() is False
    assert run.call_args.args[0] == ["uv", "run", "--project", config.resman_project_dir, "resman", "collect", "newapi"]


def test_hook_runner_passes_safe_env_without_shell_or_secrets(record):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    runner = HookRunner(fake_run)
    ok = runner.run("/usr/local/bin/notify --tag gpu", event="deploy", record=record)
    assert ok is True
    assert captured["cmd"] == ["/usr/local/bin/notify", "--tag", "gpu"]
    assert "shell" not in captured["kwargs"]
    env = captured["kwargs"]["env"]
    assert env["CRGPU_EVENT"] == "deploy"
    assert env["CRGPU_SERVICE_NAME"] == record.name
    assert env["CRGPU_SERVICE_URL"] == record.url
    assert env["CRGPU_MODEL_ALIAS"] == record.model_alias
    assert env["CRGPU_SECRET_REF"] == record.secret_ref
    assert "LLAMA_API_KEY" not in env


def test_hook_runner_handles_empty_nonzero_and_missing(record):
    runner_empty = HookRunner()
    assert runner_empty.run("", event="deploy", record=record) is False

    bad_run = Mock(side_effect=[subprocess.CompletedProcess([], 2, "", "boom"), FileNotFoundError("missing")])
    runner = HookRunner(bad_run)
    assert runner.run("missing-script.sh", event="sleep", record=record) is False
    assert runner.run("missing-script.sh", event="sleep", record=record) is False
