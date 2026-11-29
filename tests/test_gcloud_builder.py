import json
import subprocess
from email.message import Message
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from crgpu.contracts import AuthMode, BuildRequest, CrGpuError, GcloudError, GlobalConfig, RunnerType, ServiceRecord
from crgpu.gcloud import Gcloud, render_cloudbuild_yaml, render_cloudrun_service_yaml, resolve_image_uri, staging_objects
from crgpu.pricing import get_preset


@pytest.fixture
def config():
    return GlobalConfig(project_id="demo-project", ar_repo="models", ghcr_proxy_repo="ghcr", staging_bucket="staging")


@pytest.fixture
def record():
    return ServiceRecord(
        "demo", "us-central1-docker.pkg.dev/demo-project/models/demo", "rtx6000-48g", RunnerType.LLAMA_CPP,
        AuthMode.BEARER, "keychain://resman/api/crgpu-demo", "demo-model", "us-central1", "demo-project",
        reasoning_effort="none", max_instances=2,
    )


def test_image_resolution(config):
    root = "us-central1-docker.pkg.dev/demo-project"
    assert resolve_image_uri("qwen38-27b-abliterated:q6k", config) == f"{root}/models/qwen38-27b-abliterated:q6k"
    assert resolve_image_uri("models/demo:latest", config) == f"{root}/models/demo:latest"
    assert resolve_image_uri("ghcr.io/org/image:tag", config) == f"{root}/ghcr/org/image:tag"
    assert resolve_image_uri("europe-west1-docker.pkg.dev/example/repo/image:tag", config) == "europe-west1-docker.pkg.dev/example/repo/image:tag"
    assert resolve_image_uri("docker.io/vllm/vllm-openai", config) == "docker.io/vllm/vllm-openai"
    with pytest.raises(CrGpuError):
        resolve_image_uri("https://bad.example/image", config)


def test_cloudbuild_download_and_zstd_export(config):
    req = BuildRequest("demo", "org/gguf", "folder/my model.gguf", "mmproj.gguf", tag="q6k")
    manifest = yaml.safe_load(render_cloudbuild_yaml(req, config))
    assert manifest["options"] == {"machineType": "E2_HIGHCPU_8", "diskSizeGb": 200, "logging": "CLOUD_LOGGING_ONLY"}
    prepare, build = manifest["steps"]
    assert prepare["name"] == "gcr.io/google.com/cloudsdktool/cloud-sdk:slim"
    prepare_script, build_script = prepare["args"][1], build["args"][1]
    assert "printf '%s\\n' '.tok' >> /workspace/.dockerignore" in prepare_script
    assert "gcloud auth print-access-token > /workspace/.tok" in prepare_script
    login = "docker login -u oauth2accesstoken --password-stdin https://us-central1-docker.pkg.dev < /workspace/.tok && rm -f /workspace/.tok"
    assert build_script.index(login) < build_script.index("docker buildx create")
    assert build_script.count("--driver-opt network=host") == 2
    assert "--driver-opt image=mirror.gcr.io/moby/buildkit:buildx-stable-1" in build_script
    assert "docker buildx inspect --bootstrap crgpu" in build_script
    assert "https://huggingface.co/org/gguf/resolve/main/folder/my%20model.gguf" in prepare["args"][1]
    assert "COPY model.gguf /models/model.gguf" in prepare["args"][1]
    assert "COPY mmproj.gguf /models/mmproj.gguf" in prepare["args"][1]
    assert "FROM us-central1-docker.pkg.dev/demo-project/ghcr/ggml-org/llama.cpp:server-cuda" in prepare["args"][1]
    assert "docker buildx build" in build["args"][1]
    assert "name=us-central1-docker.pkg.dev/demo-project/models/demo:q6k,push=true,compression=zstd,compression-level=1,force-compression=true,oci-mediatypes=true" in build["args"][1]
    assert staging_objects(req, config) == []


@pytest.mark.parametrize("login_status", [0, 1])
def test_cloudbuild_script_cleans_token_and_retries_failed_mirror_bootstrap(config, tmp_path, login_status):
    manifest = yaml.safe_load(render_cloudbuild_yaml(BuildRequest("demo", "org/gguf", "model.gguf"), config))
    script = manifest["steps"][1]["args"][1].replace("$$", "$").replace("/workspace", str(tmp_path))
    token_path = tmp_path / ".tok"
    token_path.write_text("fake-build-token\n")
    events = tmp_path / "events"
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/sh\n'
        'printf "%s\\n" "$*" >> "$CRGPU_DOCKER_EVENTS"\n'
        'case "$1 $2" in\n'
        '  "login -u") cat >/dev/null; exit "$CRGPU_LOGIN_STATUS" ;;\n'
        '  "buildx inspect") exit 1 ;;\n'
        'esac\n'
    )
    docker.chmod(0o700)
    result = subprocess.run(
        ["/bin/bash", "-c", script], cwd=tmp_path, capture_output=True, text=True,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "CRGPU_DOCKER_EVENTS": str(events), "CRGPU_LOGIN_STATUS": str(login_status)},
    )
    assert not token_path.exists()
    assert result.returncode == login_status, result.stderr
    commands = events.read_text().splitlines()
    if login_status:
        assert commands == ["login -u oauth2accesstoken --password-stdin https://us-central1-docker.pkg.dev"]
    else:
        create = "buildx create --driver docker-container --driver-opt network=host --name crgpu --use"
        assert commands[2:6] == [
            create + " --driver-opt image=mirror.gcr.io/moby/buildkit:buildx-stable-1",
            "buildx inspect --bootstrap crgpu",
            "buildx rm crgpu",
            create,
        ]
        assert commands[6].startswith("buildx build ")


def test_gcs_sources_use_exact_bucket_objects(config):
    req = BuildRequest("demo", "gs://staging/subdir", "m'$x.gguf", "gs://external/mm.gguf")
    manifest = render_cloudbuild_yaml(req, config)
    prepare = yaml.safe_load(manifest)["steps"][0]["args"][1]
    assert "gcloud storage cp" in prepare and "$$x.gguf" in prepare
    assert staging_objects(req, config) == ["gs://staging/subdir/m'$x.gguf"]
    with pytest.raises(CrGpuError, match="without wildcards"):
        render_cloudbuild_yaml(BuildRequest("demo", "gs://staging/model", "*.gguf"), config)


def test_bearer_cloud_run_manifest_uses_string_values(record):
    manifest = render_cloudrun_service_yaml(record, get_preset(record.preset_id), "fake-api-key")
    assert "value: 'on'" in manifest
    assert "minScale: '0'" in manifest and "maxScale: '2'" in manifest
    data = yaml.safe_load(manifest)
    assert data["metadata"]["annotations"] == {
        "run.googleapis.com/invoker-iam-disabled": "true", "run.googleapis.com/maxScale": "2", "run.googleapis.com/launch-stage": "BETA",
    }
    template = data["spec"]["template"]
    assert template["metadata"]["annotations"]["run.googleapis.com/execution-environment"] == "gen2"
    assert template["metadata"]["annotations"]["run.googleapis.com/cpu-throttling"] == "false"
    assert template["metadata"]["annotations"]["run.googleapis.com/startup-cpu-boost"] == "true"
    assert template["metadata"]["annotations"]["run.googleapis.com/gpu-zonal-redundancy-disabled"] == "true"
    container, = template["spec"]["containers"]
    assert container["resources"]["limits"] == {"cpu": "10", "memory": "40Gi", "nvidia.com/gpu": "0.5"}
    assert container["startupProbe"] == {"httpGet": {"path": "/health", "port": 8080}, "initialDelaySeconds": 10, "periodSeconds": 10, "failureThreshold": 30}
    env = {item["name"]: item["value"] for item in container["env"]}
    assert env["LLAMA_ARG_FLASH_ATTN"] == "on"
    assert env["LLAMA_ARG_JINJA"] == "1"
    assert env["LLAMA_ARG_LOAD_MODE"] == "none"
    assert env["LLAMA_API_KEY"] == "fake-api-key"
    assert json.loads(env["LLAMA_ARG_CHAT_TEMPLATE_KWARGS"]) == {"enable_thinking": False}


def test_sidecar_proxies_to_gpu_loopback_and_declares_dependency(record):
    record.auth_mode, record.runner = AuthMode.SIDECAR, RunnerType.OLLAMA
    data = yaml.safe_load(render_cloudrun_service_yaml(record, get_preset(record.preset_id), "fake-api-key"))
    template = data["spec"]["template"]
    deps = template["metadata"]["annotations"]["run.googleapis.com/container-dependencies"]
    assert json.loads(deps) == {"auth-proxy": ["inference"]}
    proxy, model = template["spec"]["containers"]
    assert proxy["image"] == "mirror.gcr.io/library/python:3.12-alpine"
    assert proxy["ports"] == [{"name": "http1", "containerPort": 8080}]
    assert proxy["startupProbe"]["httpGet"] == {"path": "/health", "port": 8080}
    assert {item["name"]: item["value"] for item in proxy["env"]}["CRGPU_PROXY_API_KEY"] == "fake-api-key"
    assert model["env"] == [{"name": "OLLAMA_HOST", "value": "127.0.0.1:8081"}]
    assert "ports" not in model and model["resources"]["limits"]["nvidia.com/gpu"] == "0.5"
    assert model["startupProbe"]["httpGet"] == {"path": "/api/tags", "port": 8081}
    compile(proxy["args"][0], "<proxy>", "exec")


def test_sidecar_authentication_and_stream_forwarding_without_network(monkeypatch, record):
    record.auth_mode, record.runner = AuthMode.SIDECAR, RunnerType.OLLAMA
    data = yaml.safe_load(render_cloudrun_service_yaml(record, get_preset(record.preset_id), "fake-api-key"))
    proxy = data["spec"]["template"]["spec"]["containers"][0]
    for item in proxy["env"]:
        monkeypatch.setenv(item["name"], item["value"])
    namespace = {"__name__": "crgpu_proxy_test"}
    exec(proxy["args"][0], namespace)
    upstream = Mock()
    http_connection = Mock(return_value=upstream)
    namespace["HTTPConnection"] = http_connection
    upstream.getresponse.return_value = response = Mock(status=200)
    response.getheaders.return_value = [("Transfer-Encoding", "chunked"), ("Content-Type", "text/event-stream")]
    response.read1.side_effect = [b"data: one\n\n", b"data: two\n\n", b""]

    def handle(path, auth=None):
        handler = object.__new__(namespace["Proxy"])
        handler.path, handler.command, handler.headers = path, "GET", Message()
        handler.wfile = BytesIO()
        handler.request_version = "HTTP/1.1"
        handler.requestline = f"GET {path} HTTP/1.1"
        if auth:
            handler.headers["Authorization"] = auth
        handler.handle_request()
        return handler.wfile.getvalue()

    assert b"401 Unauthorized" in handle("/v1/models", "Bearer wrong-key")
    http_connection.assert_not_called()
    assert handle("/health?ignored=value").endswith(b"\r\n\r\n")
    upstream.request.assert_called_once_with("GET", "/api/tags")
    streaming = handle("/v1/chat/completions?x=1", "Bearer fake-api-key")
    assert streaming.endswith(b"data: one\n\ndata: two\n\n")
    assert b"Transfer-Encoding" not in streaming
    upstream.request.assert_called_with("GET", "/v1/chat/completions?x=1", None, {})


def test_iam_ignores_bearer_credentials_and_preserves_reasoning(record):
    record.auth_mode = AuthMode.IAM
    record.reasoning_effort = "medium"
    record.budget.disable_zonal_redundancy = False
    manifest = render_cloudrun_service_yaml(record, get_preset(record.preset_id), "ignored-key")
    data = yaml.safe_load(manifest)
    assert data["metadata"]["annotations"]["run.googleapis.com/invoker-iam-disabled"] == "false"
    assert "ignored-key" not in manifest and "LLAMA_API_KEY" not in manifest
    template = data["spec"]["template"]
    assert template["metadata"]["annotations"]["run.googleapis.com/gpu-zonal-redundancy-disabled"] == "false"
    env = {item["name"]: item["value"] for item in template["spec"]["containers"][0]["env"]}
    assert json.loads(env["LLAMA_ARG_CHAT_TEMPLATE_KWARGS"]) == {"reasoning_effort": "medium"}


def test_gcloud_replace_uses_stdin_and_redacts_errors(monkeypatch, config, record):
    config.gcloud_bin, config.gcloud_python, config.proxy_url = "/sdk/gcloud", "/sdk/python", "http://proxy:7890"
    monkeypatch.setenv("CRGPU_GCLOUD_BIN", "/ignore-this-gcloud")
    run = Mock(return_value=subprocess.CompletedProcess([], 1, "fake-api-key", "request failed: fake-api-key"))
    with pytest.raises(GcloudError) as err:
        Gcloud(config, run).replace_service(record, "fake-api-key")
    assert "fake-api-key" not in str(err.value) and err.value.stderr == ""
    command, = run.call_args.args
    assert command[:5] == ["/sdk/gcloud", "run", "services", "replace", "-"]
    assert "fake-api-key" not in command
    kwargs = run.call_args.kwargs
    assert not kwargs.get("shell") and kwargs["input"] == "fake-api-key"
    assert kwargs["env"]["CLOUDSDK_PYTHON"] == "/sdk/python"
    assert kwargs["env"]["HTTP_PROXY"] == kwargs["env"]["HTTPS_PROXY"] == "http://proxy:7890"
    assert kwargs["env"]["CLOUDSDK_CORE_DISABLE_FILE_LOGGING"] == "true"


def test_gcloud_binary_fallback_not_found_and_permissions(monkeypatch, config, record):
    monkeypatch.setenv("CRGPU_GCLOUD_BIN", "/test/gcloud")
    monkeypatch.setenv("CLOUDSDK_PYTHON", "/test/python")
    run = Mock(side_effect=[
        subprocess.CompletedProcess([], 1, "", "Cannot find service [demo]"),
        subprocess.CompletedProcess([], 1, "", "PERMISSION_DENIED: missing admin permission"),
        subprocess.CompletedProcess([], 0, "", ""),
    ])
    cloud = Gcloud(config, run)
    assert cloud.describe_service(record.name, region=record.region, project=record.project_id) is None
    assert run.call_args.args[0][0] == "/test/gcloud"
    assert run.call_args.kwargs["env"]["CLOUDSDK_PYTHON"] == "/test/python"
    with pytest.raises(GcloudError):
        cloud.delete_service(record.name, region=record.region, project=record.project_id)
    monkeypatch.delenv("CRGPU_GCLOUD_BIN")
    monkeypatch.setattr("crgpu.gcloud.shutil.which", lambda _: "/path/gcloud")
    assert cloud.delete_service(record.name, region=record.region, project=record.project_id)
    assert run.call_args.args[0][0] == "/path/gcloud"


def test_gcloud_build_image_size_and_cleanup(config, record):
    config.gcloud_bin = "fake-gcloud"
    def run(cmd, **kwargs):
        if cmd[1] == "builds":
            assert Path(cmd[cmd.index("--config") + 1]).read_text() == "steps: []\n"
            assert "--no-source" in cmd
            return subprocess.CompletedProcess(cmd, 0, '{"id":"build-id","status":"SUCCESS"}', "")
        if cmd[1] == "artifacts":
            assert cmd[2:7] == ["docker", "images", "list", record.image, "--include-tags"]
            images = [{"package": record.image, "version": "sha256:demo", "metadata": {"imageSizeBytes": "17000000000"}, "tags": ["latest"]}]
            return subprocess.CompletedProcess(cmd, 0, json.dumps(images), "")
        assert cmd[1:4] == ["storage", "rm", "gs://staging/m.gguf"]
        return subprocess.CompletedProcess(cmd, 0, "", "")

    cloud = Gcloud(config, run)
    assert cloud.submit_build("steps: []\n")["id"] == "build-id"
    assert cloud.get_image_size_gb(record.image) == 17.0
    assert cloud.get_image_size_gb("docker.io/image") == 0.0
    assert cloud.cleanup_gcs_objects(["gs://staging/m.gguf"])
    with pytest.raises(CrGpuError):
        cloud.cleanup_gcs_objects(["gs://other/m.gguf"])


@pytest.mark.parametrize("ref", [":q6k", "@sha256:index"])
@pytest.mark.parametrize("index_size", [{"imageSizeBytes": "None"}, {}])
def test_gcloud_uses_largest_same_package_manifest_when_index_has_no_size(config, record, ref, index_size):
    config.gcloud_bin = "fake-gcloud"
    manifest = "application/vnd.oci.image.manifest.v1+json"
    images = [
        {"package": record.image, "version": "sha256:linux", "metadata": {"mediaType": manifest, "imageSizeBytes": "28368479235"}},
        {"package": record.image, "version": "sha256:index", "tags": ["q6k"],
         "metadata": {"mediaType": "application/vnd.oci.image.index.v1+json", **index_size}},
        {"package": record.image, "version": "sha256:arm", "metadata": {"mediaType": manifest, "imageSizeBytes": "25000000000"}},
        {"package": record.image, "version": "sha256:attestation", "metadata": {"mediaType": manifest, "imageSizeBytes": "1300"}},
        {"package": record.image + "/other", "version": "sha256:other", "metadata": {"mediaType": manifest, "imageSizeBytes": "99000000000"}},
    ]
    run = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(images), ""))
    cloud = Gcloud(config, run)
    assert cloud.get_image_size_gb(record.image + ref) == pytest.approx(28.368479235)
    with pytest.raises(GcloudError, match="did not return an image size"):
        cloud.get_image_size_gb(record.image + ":nonexistent")


def test_gcloud_prefers_valid_size_on_matching_row_and_ignores_attestation_fallback(config, record):
    config.gcloud_bin = "fake-gcloud"
    index = {"package": record.image, "version": "sha256:index", "tags": ["q6k"], "metadata": {"imageSizeBytes": "12345000000"}}
    manifest = {"package": record.image, "version": "sha256:attestation",
                "metadata": {"mediaType": "application/vnd.oci.image.manifest.v1+json", "imageSizeBytes": "9000"}}
    run = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps([index, manifest]), ""))
    cloud = Gcloud(config, run)
    assert cloud.get_image_size_gb(record.image + ":q6k") == pytest.approx(12.345)
    index["metadata"]["imageSizeBytes"] = "0"
    run.return_value = subprocess.CompletedProcess([], 0, json.dumps([index, manifest]), "")
    with pytest.raises(GcloudError, match="did not return an image size"):
        cloud.get_image_size_gb(record.image + ":q6k")


def test_cloudbuild_yaml_wires_secret_manager_hf_token_without_plaintext(config):
    config.hf_token_secret_name = "crgpu-hf-token"
    req = BuildRequest(name="gated-model", hf_repo="org/Gated-GGUF", gguf_file="gated-Q6_K.gguf")
    rendered = render_cloudbuild_yaml(req, config)
    parsed = yaml.safe_load(rendered)
    assert parsed["availableSecrets"]["secretManager"] == [
        {
            "versionName": f"projects/{config.project_id}/secrets/crgpu-hf-token/versions/latest",
            "env": "HF_TOKEN",
        }
    ]
    prepare = parsed["steps"][0]
    assert prepare["secretEnv"] == ["HF_TOKEN"]
    script = prepare["args"][1]
    assert "Authorization: Bearer $${HF_TOKEN}" in script
    assert "hf_" not in rendered


def test_sync_secret_manager_pipes_token_via_stdin(config):
    config.gcloud_bin = "fake-gcloud"
    config.project_number = "123456789012"
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs.get("input")))
        if cmd[1:3] == ["secrets", "describe"]:
            return subprocess.CompletedProcess(cmd, 1, "", "NOT_FOUND")
        return subprocess.CompletedProcess(cmd, 0, "{}", "")

    cloud = Gcloud(config, fake_run)
    secret_name = cloud.sync_secret_manager("crgpu-hf-token", "hf_test_secret_value_12345")
    assert secret_name == "crgpu-hf-token"
    # Verify raw secret never appears in argv, only in stdin of `versions add`
    assert all("hf_test_secret_value_12345" not in " ".join(c[0]) for c in calls)
    add_calls = [c for c in calls if c[0][1:4] == ["secrets", "versions", "add"]]
    assert len(add_calls) == 1 and add_calls[0][1] == "hf_test_secret_value_12345"
