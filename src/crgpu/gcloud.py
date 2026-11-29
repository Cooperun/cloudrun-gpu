"""Cloud SDK adapter and Cloud Build / Cloud Run manifest rendering."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, urlsplit

import yaml

from .auth import runner_api_key_env
from .contracts import AuthError, AuthMode, BuildRequest, CrGpuError, GcloudError, GlobalConfig, GpuPreset, RunnerType, ServiceRecord
from .models import service_to_dict
from .pricing import SIDECAR_CPU, SIDECAR_MEMORY_MI

DEFAULT_BASE_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"
BACKEND_PORT = 8081
PROXY_KEY_ENV = "CRGPU_PROXY_API_KEY"
_IMAGE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]*")
_MISSING = re.compile(r"\b(?:NOT_FOUND|404|cannot find service|service\b[^\n]*\bnot found)\b", re.IGNORECASE)
_IMAGE_MANIFEST_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}


def resolve_image_uri(image: str, config: GlobalConfig) -> str:
    image = image.strip()
    if not _IMAGE_REF.fullmatch(image) or "://" in image or "//" in image or image.endswith("/"):
        raise CrGpuError("Expected a Docker image reference.")
    registry = f"{config.region}-docker.pkg.dev/{config.project_id}"
    prefix, sep, remainder = image.partition("/")
    if prefix == "ghcr.io" and sep:
        image = f"{registry}/{config.ghcr_proxy_repo}/{remainder}"
    elif not (sep and ("." in prefix or ":" in prefix or prefix == "localhost")):
        ar_path = image if sep and prefix == config.ar_repo else f"{config.ar_repo}/{image}"
        image = f"{registry}/{ar_path}"
    if not _IMAGE_REF.fullmatch(image):
        raise CrGpuError("Invalid Artifact Registry configuration.")
    return image


def build_image_uri(req: BuildRequest, config: GlobalConfig) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", req.name) or not re.fullmatch(r"[\w][\w.-]{0,127}", req.tag, re.ASCII):
        raise CrGpuError("Build name and tag must be valid Docker artifact components.")
    return resolve_image_uri(f"{req.name}:{req.tag}", config)


def _gcs_object(uri: str) -> bool:
    return bool(re.fullmatch(r"gs://[A-Za-z0-9._-]+/[^\r\n?*#\[\]]+", uri))


def _build_sources(req: BuildRequest) -> list[tuple[str, str]]:
    sources = []
    for filename, destination in ((req.gguf_file, "model.gguf"), (req.mmproj_file, "mmproj.gguf")):
        if not filename:
            continue
        if filename.startswith("gs://"):
            source = filename
        elif req.hf_repo.startswith("gs://"):
            source = f"{req.hf_repo.rstrip('/')}/{filename.lstrip('/')}"
        else:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", req.hf_repo):
                raise CrGpuError("Use a Hugging Face owner/repository or a gs:// path for model downloads.")
            if any(part in {"", ".", ".."} for part in filename.split("/")):
                raise CrGpuError("Invalid model path within the Hugging Face repository.")
            source = f"https://huggingface.co/{req.hf_repo}/resolve/main/{quote(filename)}"
        if source.startswith("gs://") and not _gcs_object(source):
            raise CrGpuError("Expected an exact GCS model object path without wildcards.")
        sources.append((source, destination))
    if not req.gguf_file:
        raise CrGpuError("A GGUF file is required for Cloud Build.")
    return sources


def staging_objects(req: BuildRequest, config: GlobalConfig) -> list[str]:
    prefix = f"gs://{config.staging_bucket}/"
    return list(dict.fromkeys(uri for uri, _ in _build_sources(req) if uri.startswith(prefix)))


class _Literal(str):
    pass


class _YamlDumper(yaml.SafeDumper):
    pass


_YamlDumper.add_representer(
    _Literal, lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|"),
)


def _dump(document: dict) -> str:
    return yaml.dump(document, Dumper=_YamlDumper, sort_keys=False, allow_unicode=True, width=140)


def render_cloudbuild_yaml(req: BuildRequest, config: GlobalConfig) -> str:
    image = build_image_uri(req, config)
    base = resolve_image_uri(req.base_image or DEFAULT_BASE_IMAGE, config)
    sources = _build_sources(req)
    if not req.machine_type or type(req.disk_size_gb) is not int or req.disk_size_gb < 1:
        raise CrGpuError("Cloud Build requires a machine type and a positive disk size.")
    hf_secret = (config.hf_token_secret_name or "").strip()
    if hf_secret and not re.fullmatch(r"[A-Za-z0-9_-]{1,255}", hf_secret):
        raise CrGpuError("Invalid GCP Secret Manager secret name for HuggingFace token.")
    use_hf_secret = bool(hf_secret) and any(not uri.startswith("gs://") for uri, _ in sources)

    dockerfile = [f"FROM {base}", "COPY model.gguf /models/model.gguf", "ENV LLAMA_ARG_MODEL=/models/model.gguf"]
    downloads = ["set -euo pipefail"]
    if use_hf_secret:
        downloads.append('CURL_AUTH=(); [ -n "${HF_TOKEN:-}" ] && CURL_AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")')
    for uri, dest in sources:
        argument = shlex.quote(uri)
        if uri.startswith("gs://"):
            downloads.append(f"gcloud storage cp {argument} {dest}")
        elif use_hf_secret:
            downloads.append(f'curl --fail --location --retry 3 "${{CURL_AUTH[@]}}" --output {dest} {argument}')
        else:
            downloads.append(f"curl --fail --location --retry 3 --output {dest} {argument}")
        if dest == "mmproj.gguf":
            dockerfile.extend(["COPY mmproj.gguf /models/mmproj.gguf", "ENV LLAMA_ARG_MMPROJ=/models/mmproj.gguf"])
    downloads.extend([
        "cat > Dockerfile <<'DOCKERFILE'", *dockerfile, "DOCKERFILE",
        "printf '%s\\n' '.tok' >> /workspace/.dockerignore",
        "umask 077",
        "gcloud auth print-access-token > /workspace/.tok",
        "",
    ])
    prepare = "\n".join(downloads).replace("$", "$$")
    registry = image.split("/", 1)[0]
    output = f"type=image,name={image},push=true,compression=zstd,compression-level=1,force-compression=true,oci-mediatypes=true"
    create_builder = "docker buildx create --driver docker-container --driver-opt network=host --name crgpu --use"
    build = (
        "set -euo pipefail\n"
        "trap 'rm -f /workspace/.tok' EXIT\n"
        f"docker login -u oauth2accesstoken --password-stdin https://{registry} < /workspace/.tok && rm -f /workspace/.tok || exit 1\n"
        "if ! docker buildx version >/dev/null 2>&1; then\n"
        '  plugins="${DOCKER_CONFIG:-$HOME/.docker}/cli-plugins"\n'
        '  mkdir -p "$plugins"\n'
        '  source="$(docker create docker/buildx-bin:0.21.3 /buildx)"\n'
        '  docker cp "$source:/buildx" "$plugins/docker-buildx"\n'
        '  chmod +x "$plugins/docker-buildx"\n'
        '  docker rm "$source" >/dev/null\n'
        "fi\n"
        f"if ! {create_builder} --driver-opt image=mirror.gcr.io/moby/buildkit:buildx-stable-1 "
        "|| ! docker buildx inspect --bootstrap crgpu; then\n"
        "  docker buildx rm crgpu >/dev/null 2>&1 || true\n"
        f"  {create_builder}\n"
        "fi\n"
        f"docker buildx build --platform linux/amd64 --provenance=false --output {output} .\n"
    ).replace("$", "$$")
    prepare_step: dict[str, Any] = {
        "id": "prepare-model",
        "name": "gcr.io/google.com/cloudsdktool/cloud-sdk:slim",
        "entrypoint": "bash",
        "args": ["-c", _Literal(prepare)],
    }
    if use_hf_secret:
        prepare_step["secretEnv"] = ["HF_TOKEN"]
    manifest: dict[str, Any] = {
        "steps": [
            prepare_step,
            {"id": "push-zstd-oci", "name": "gcr.io/cloud-builders/docker", "entrypoint": "bash", "args": ["-c", _Literal(build)]},
        ],
        "options": {"machineType": req.machine_type, "diskSizeGb": req.disk_size_gb, "logging": "CLOUD_LOGGING_ONLY"},
        "timeout": "3600s",
    }
    if use_hf_secret:
        manifest["availableSecrets"] = {
            "secretManager": [
                {
                    "versionName": f"projects/{config.project_id}/secrets/{hf_secret}/versions/latest",
                    "env": "HF_TOKEN",
                }
            ]
        }
    return _dump(manifest)


# Cloud Run only exposes the ingress container. The proxy uses the shared loopback
# network, forwards streaming chunks as they arrive, and never logs request data.
_PROXY_CODE = _Literal('''\
import hmac
import os
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

KEY = os.environ["CRGPU_PROXY_API_KEY"].encode()
LIMIT = 32 * 1024 * 1024
HOP_BY_HOP = {"connection", "keep-alive", "proxy-connection", "proxy-authorization", "proxy-authenticate",
              "te", "trailer", "transfer-encoding", "upgrade"}

def forwarded(headers, blocked):
    blocked = HOP_BY_HOP | blocked
    for key, value in headers:
        if key.lower() == "connection":
            blocked |= {name.strip().lower() for name in value.split(",")}
    return [(key, value) for key, value in headers if key.lower() not in blocked]

class Proxy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle_request(self):
        path = urlsplit(self.path)
        if path.netloc or not self.path.startswith("/"):
            self.send_error(400)
            return
        health = path.path == "/health" and self.command in {"GET", "HEAD"}
        auth = self.headers.get("Authorization", "").split(None, 1)
        if not health and (len(auth) != 2 or auth[0].lower() != "bearer"
                           or not hmac.compare_digest(auth[1].encode(), KEY)):
            self.send_response(401)
            self.send_header("WWW-Authenticate", "Bearer")
            self.end_headers()
            return
        if self.headers.get("Transfer-Encoding"):
            self.send_error(411)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if not 0 <= size <= LIMIT:
            self.send_error(413)
            return
        upstream = HTTPConnection("127.0.0.1", 8081, timeout=float(os.environ["CRGPU_PROXY_TIMEOUT"]))
        try:
            headers = dict(forwarded(list(self.headers.items()), {"host", "authorization"}))
            body = self.rfile.read(size) if size else None
            if health:
                upstream.request("GET", os.environ["CRGPU_BACKEND_HEALTH"])
            else:
                upstream.request(self.command, self.path, body, headers)
            response = upstream.getresponse()
        except (OSError, HTTPException, ValueError):
            self.send_error(503)
            upstream.close()
            return
        try:
            self.send_response_only(response.status)
            if health:
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            for key, value in forwarded(response.getheaders(), set()):
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
        except (OSError, HTTPException):
            pass
        finally:
            upstream.close()

    do_GET = do_HEAD = do_POST = do_OPTIONS = do_PUT = do_PATCH = do_DELETE = handle_request

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ["PORT"])), Proxy).serve_forever()
''')


def _startup(port: int, path: str = "/health") -> dict:
    return {
        "httpGet": {"path": path, "port": port},
        "initialDelaySeconds": 10, "periodSeconds": 10, "failureThreshold": 30,
    }


def _inference_env(record: ServiceRecord, port: int, host: str) -> dict[str, str]:
    env = {}
    if record.runner == RunnerType.LLAMA_CPP:
        env = {
            "LLAMA_ARG_MODEL": record.model_path or "/models/model.gguf",
            "LLAMA_ARG_ALIAS": record.model_alias, "LLAMA_ARG_CTX_SIZE": str(record.ctx_size),
            "LLAMA_ARG_N_PARALLEL": str(record.n_parallel), "LLAMA_ARG_N_GPU_LAYERS": "999",
            "LLAMA_ARG_FLASH_ATTN": "on", "LLAMA_ARG_LOAD_MODE": "none", "LLAMA_ARG_JINJA": "1",
        }
        if record.mmproj_path:
            env["LLAMA_ARG_MMPROJ"] = record.mmproj_path
    env.update(record.extra_env)
    env.pop("PORT", None)  # Cloud Run injects PORT into the ingress container.
    if record.runner == RunnerType.LLAMA_CPP:
        env.update(LLAMA_ARG_HOST=host, LLAMA_ARG_PORT=str(port))
        if record.reasoning_effort:
            kwargs = {"enable_thinking": False} if record.reasoning_effort == "none" else {"reasoning_effort": record.reasoning_effort}
            env["LLAMA_ARG_CHAT_TEMPLATE_KWARGS"] = json.dumps(kwargs)
    elif record.runner == RunnerType.OLLAMA:
        env["OLLAMA_HOST"] = f"{host}:{port}"
    elif record.runner == RunnerType.CUSTOM:
        env["HOST"] = host
        if record.auth_mode == AuthMode.SIDECAR:
            env["PORT"] = str(port)
    return env


def _env_list(env: dict[str, str]) -> list[dict]:
    return [{"name": name, "value": str(value)} for name, value in env.items()]


def render_cloudrun_service_yaml(
    record: ServiceRecord, preset: GpuPreset, api_key: str | None, *, service_account: str = "",
) -> str:
    service_to_dict(record, secret=api_key)
    sidecar = record.auth_mode == AuthMode.SIDECAR
    authenticated = record.auth_mode != AuthMode.IAM
    if authenticated and not api_key:
        raise AuthError("A Keychain API key is required for this Cloud Run auth mode.")
    key_name = runner_api_key_env(record.runner)
    if record.auth_mode == AuthMode.BEARER and key_name is None:
        raise AuthError("This runner requires Sidecar or IAM authentication.")
    if sidecar and record.port == BACKEND_PORT:
        raise CrGpuError(f"Sidecar ingress port must differ from inference port {BACKEND_PORT}.")

    port = BACKEND_PORT if sidecar else record.port
    host = "127.0.0.1" if sidecar else "0.0.0.0"
    env = _inference_env(record, port, host)
    if record.auth_mode == AuthMode.BEARER:
        env[key_name] = api_key
    backend_health = "/api/tags" if sidecar and record.runner == RunnerType.OLLAMA else "/health"
    inference = {
        "name": "inference", "image": record.image, "env": _env_list(env),
        "resources": {"limits": {"cpu": str(preset.cpu), "memory": f"{preset.memory_gi}Gi", "nvidia.com/gpu": preset.gpu_count}},
        "startupProbe": _startup(port, backend_health),
    }
    if record.runner in {RunnerType.VLLM, RunnerType.SGLANG}:
        args = ["--host", host, "--port", str(port), "--served-model-name", record.model_alias]
        if record.runner == RunnerType.SGLANG:
            inference["command"] = ["python3", "-m", "sglang.launch_server"]
        if record.model_path:
            args.extend(["--model" if record.runner == RunnerType.VLLM else "--model-path", record.model_path])
        inference["args"] = args

    service_annotations = {
        "run.googleapis.com/invoker-iam-disabled": str(authenticated).lower(),
        "run.googleapis.com/maxScale": str(record.max_instances),
    }
    if preset.launch_stage == "BETA":
        service_annotations["run.googleapis.com/launch-stage"] = "BETA"
    annotations = {
        "autoscaling.knative.dev/minScale": "0", "autoscaling.knative.dev/maxScale": str(record.max_instances),
        "run.googleapis.com/startup-cpu-boost": "true", "run.googleapis.com/execution-environment": "gen2",
        "run.googleapis.com/cpu-throttling": "false",
        "run.googleapis.com/gpu-zonal-redundancy-disabled": str(record.budget.disable_zonal_redundancy).lower(),
    }
    containers = [inference]
    ingress = inference
    if sidecar:
        annotations["run.googleapis.com/container-dependencies"] = json.dumps({"auth-proxy": ["inference"]})
        ingress = {
            "name": "auth-proxy", "image": "mirror.gcr.io/library/python:3.12-alpine",
            "command": ["python3", "-c"], "args": [_PROXY_CODE],
            "env": _env_list({
                PROXY_KEY_ENV: api_key, "CRGPU_BACKEND_HEALTH": backend_health,
                "CRGPU_PROXY_TIMEOUT": str(record.timeout_seconds),
            }),
            "resources": {"limits": {"cpu": str(SIDECAR_CPU), "memory": f"{SIDECAR_MEMORY_MI}Mi"}},
            "startupProbe": _startup(record.port),
        }
        containers.insert(0, ingress)
    ingress["ports"] = [{"name": "http1", "containerPort": record.port}]
    template_spec = {
        "containerConcurrency": record.concurrency, "timeoutSeconds": record.timeout_seconds,
        "nodeSelector": {"run.googleapis.com/accelerator": preset.accelerator}, "containers": containers,
    }
    if service_account:
        template_spec["serviceAccountName"] = service_account
    return _dump({
        "apiVersion": "serving.knative.dev/v1", "kind": "Service",
        "metadata": {"name": record.name, "annotations": service_annotations},
        "spec": {
            "template": {"metadata": {"annotations": annotations}, "spec": template_spec},
            "traffic": [{"percent": 100, "latestRevision": True}],
        },
    })


_COMMON_GCLOUD_PATHS = (
    "/opt/homebrew/share/google-cloud-sdk/bin/gcloud",
    "/usr/local/share/google-cloud-sdk/bin/gcloud",
    "~/google-cloud-sdk/bin/gcloud",
    "/opt/homebrew/bin/gcloud",
)


class Gcloud:
    def __init__(self, config: GlobalConfig, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None):
        self.config = config
        self._run = runner or subprocess.run

    def resolve_binary(self) -> str:
        """Return configured, PATH-discovered, or common-location gcloud binary path."""
        raw = self.config.gcloud_bin or os.environ.get("CRGPU_GCLOUD_BIN") or shutil.which("gcloud") or ""
        if raw:
            return os.path.expanduser(raw)
        for candidate in _COMMON_GCLOUD_PATHS:
            expanded = os.path.expanduser(candidate)
            if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
                return expanded
        return ""

    def build_env(self, *, sensitive: bool = False) -> dict[str, str]:
        env = os.environ.copy()
        if self.config.gcloud_python:
            env["CLOUDSDK_PYTHON"] = os.path.expanduser(self.config.gcloud_python)
        if self.config.proxy_url:
            env.update({key: self.config.proxy_url for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")})
        if sensitive:
            env.update(CLOUDSDK_CORE_DISABLE_FILE_LOGGING="true", CLOUDSDK_CORE_LOG_HTTP="false")
        return env

    def _call(
        self, args: list[str], *, project: str | None = None, data: str | None = None,
        timeout: int = 120, missing_ok: bool = False, sensitive: bool = False,
        include_project: bool = True,
    ) -> str | None:
        config = self.config
        binary = self.resolve_binary()
        if not binary:
            raise GcloudError("gcloud was not found. Set gcloud_bin or CRGPU_GCLOUD_BIN.")
        env = self.build_env(sensitive=sensitive)
        cmd = [binary, *args]
        if include_project:
            cmd.extend(["--project", project or config.project_id])
        cmd.extend(["--quiet", "--verbosity=error"])
        operation = "gcloud " + " ".join(args[:2])
        try:
            result = self._run(cmd, input=data, env=env, timeout=timeout, capture_output=True, text=True, check=False)
        except subprocess.TimeoutExpired:
            raise GcloudError(f"{operation} timed out.") from None
        except (OSError, ValueError, subprocess.SubprocessError):
            raise GcloudError(f"Unable to execute {operation}.") from None
        if result.returncode:
            stderr = result.stderr.strip()
            if missing_ok and _MISSING.search(stderr):
                return None
            if sensitive:
                # Preserve only safe GCP ERROR summary lines (never echoing stdin manifest values).
                safe_lines = [
                    line.strip()
                    for line in stderr.splitlines()
                    if line.strip().startswith("ERROR:")
                    and not (data and len(data.strip()) >= 8 and data.strip() in line)
                    and not any(tok in line for tok in ("LLAMA_API_KEY", "VLLM_API_KEY", "SGLANG_API_KEY", PROXY_KEY_ENV, "Bearer "))
                ]
                details = " ".join(safe_lines)
            else:
                details = stderr
            message = f"{operation} failed" + (f". {details}" if details else ".")
            raise GcloudError(message, returncode=result.returncode, stderr=details)
        return result.stdout

    @staticmethod
    def _json(output: str) -> dict:
        try:
            data = json.loads(output)
            if isinstance(data, dict):
                return data
        except (TypeError, ValueError):
            pass
        raise GcloudError("gcloud returned an unexpected JSON response.")

    def submit_build(self, manifest: str) -> dict:
        # Build inputs describe public HF or GCS object locations and contain no keys.
        with tempfile.TemporaryDirectory(prefix="crgpu-build-") as directory:
            path = Path(directory) / "cloudbuild.yaml"
            path.write_text(manifest, encoding="utf-8")
            result = self._call([
                "builds", "submit", "--no-source", "--suppress-logs", "--config", str(path),
                "--region", self.config.region, "--format=json",
            ], timeout=3660)
        return self._json(result)

    def replace_service(self, record: ServiceRecord, manifest: str) -> dict:
        # Pass the authenticated revision manifest in memory over an anonymous pipe.
        result = self._call([
            "run", "services", "replace", "-", "--region", record.region, "--format=json",
        ], project=record.project_id, data=manifest, timeout=1200, sensitive=True)
        return self._json(result)

    def describe_service(self, name: str, *, region: str, project: str) -> dict | None:
        result = self._call([
            "run", "services", "describe", name, "--region", region, "--format=json",
        ], project=project, missing_ok=True, sensitive=True)
        return self._json(result) if result is not None else None

    def delete_service(self, name: str, *, region: str, project: str) -> bool:
        result = self._call(["run", "services", "delete", name, "--region", region], project=project, missing_ok=True)
        return result is not None

    def recent_service_logs(
        self,
        service_name: str,
        *,
        region: str,
        project: str,
        limit: int = 25,
    ) -> list[str]:
        """Fetch recent Cloud Run revision container logs for post-failure diagnosis."""
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", service_name):
            return []
        filt = (
            f'resource.type="cloud_run_revision" '
            f'AND resource.labels.service_name="{service_name}" '
            f'AND resource.labels.location="{region}"'
        )
        out = self._call(
            [
                "logging", "read", filt,
                f"--limit={max(1, min(limit, 50))}",
                "--order=desc",
                "--freshness=15m",
                "--format=value(severity,textPayload)",
            ],
            project=project,
            timeout=20,
        )
        lines: list[str] = []
        for raw in reversed((out or "").splitlines()):
            if "\t" in raw:
                sev, msg = raw.split("\t", 1)
                sev, msg = sev.strip(), msg.strip()
                if msg:
                    lines.append(f"[{sev}] {msg}" if sev else msg)
            elif raw.strip():
                lines.append(raw.strip())
        return lines

    def get_image_size_gb(self, image: str) -> float:
        if not image.split("/", 1)[0].endswith("-docker.pkg.dev"):
            return 0.0
        package, _, digest = image.partition("@")
        registry_path, _, leaf = package.rpartition("/")
        name, _, tag = leaf.partition(":")
        package = f"{registry_path}/{name}"
        result = self._call([
            "artifacts", "docker", "images", "list", package, "--include-tags", "--format=json",
        ])
        try:
            images = json.loads(result)
        except (TypeError, ValueError):
            raise GcloudError("Artifact Registry returned an invalid image list.") from None
        if not isinstance(images, list):
            raise GcloudError("Artifact Registry returned an invalid image list.")
        found = False
        largest_manifest = 0
        for item in images:
            if not isinstance(item, dict) or item.get("package") != package:
                continue
            metadata = item.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            raw_size = str(metadata.get("imageSizeBytes"))
            try:
                size = int(raw_size) if raw_size.isdecimal() else 0
            except ValueError:
                size = 0
            tags = item.get("tags") or []
            if isinstance(tags, str):
                tags = [value.strip() for value in tags.split(",")]
            elif not isinstance(tags, list):
                tags = []
            matches = item.get("version") == digest if digest else (tag or "latest") in tags
            if matches:
                if size > 0:
                    return size / 1_000_000_000
                found = True
            if metadata.get("mediaType") in _IMAGE_MANIFEST_TYPES and size >= 10_000:
                largest_manifest = max(largest_manifest, size)
        if found and largest_manifest:
            return largest_manifest / 1_000_000_000
        raise GcloudError("Artifact Registry did not return an image size.")

    def list_ar_images(self, repo: str | None = None) -> list[dict[str, object]]:
        """List tagged images in an Artifact Registry Docker repository with best-effort sizes."""
        target_repo = repo or self.config.ar_repo
        if not target_repo or not self.config.project_id:
            return []
        location_root = f"{self.config.region}-docker.pkg.dev/{self.config.project_id}/{target_repo}"
        result = self._call([
            "artifacts", "docker", "images", "list", location_root, "--include-tags", "--format=json",
        ])
        try:
            raw_items = json.loads(result)
        except (TypeError, ValueError):
            raise GcloudError("Artifact Registry returned an invalid image list.") from None
        if not isinstance(raw_items, list):
            return []

        largest_by_pkg: dict[str, int] = {}
        tagged_entries: list[tuple[str, str, int]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            pkg = item.get("package")
            if not isinstance(pkg, str) or not pkg:
                continue
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            raw_size = str(meta.get("imageSizeBytes"))
            size = int(raw_size) if raw_size.isdecimal() else 0
            if meta.get("mediaType") in _IMAGE_MANIFEST_TYPES and size >= 10_000:
                largest_by_pkg[pkg] = max(largest_by_pkg.get(pkg, 0), size)
            elif size >= 10_000:
                largest_by_pkg[pkg] = max(largest_by_pkg.get(pkg, 0), size)
            tags = item.get("tags") or []
            if isinstance(tags, str):
                tags = [v.strip() for v in tags.split(",") if v.strip()]
            elif not isinstance(tags, list):
                tags = []
            for tag in tags:
                if isinstance(tag, str) and tag:
                    tagged_entries.append((pkg, tag, size))

        seen: set[str] = set()
        results: list[dict[str, object]] = []
        for pkg, tag, size in tagged_entries:
            uri = f"{pkg}:{tag}"
            if uri in seen:
                continue
            seen.add(uri)
            effective_size = size if size > 0 else largest_by_pkg.get(pkg, 0)
            size_gb = effective_size / 1_000_000_000 if effective_size > 0 else 0.0
            short_name = pkg.rsplit("/", 1)[-1]
            results.append({
                "image": uri,
                "short_name": f"{short_name}:{tag}",
                "size_gb": size_gb,
                "source": "artifact_registry",
            })
        return sorted(results, key=lambda x: str(x["short_name"]))

    def cleanup_gcs_objects(self, uris: list[str]) -> bool:
        if not uris:
            return False
        prefix = f"gs://{self.config.staging_bucket}/"
        if any(not _gcs_object(uri) or not uri.startswith(prefix) for uri in uris):
            raise CrGpuError("GCS cleanup must target exact objects in the configured staging bucket.")
        self._call(["storage", "rm", *uris])
        return True

    def identity_token(self, *, project: str) -> str:
        token = self._call(["auth", "print-identity-token"], project=project, sensitive=True).strip()
        if not token:
            raise AuthError("gcloud did not return an identity token for Cloud Run IAM.")
        return token

    def access_token(self) -> str:
        """Return short-lived Google Cloud OAuth access token (never logged or persisted)."""
        token = self._call(["auth", "print-access-token"], include_project=False, sensitive=True, timeout=20).strip()
        if not token:
            raise AuthError("gcloud did not return an OAuth access token.")
        return token

    def sync_secret_manager(self, secret_name: str, secret_value: str) -> str:
        """Create/update a GCP Secret Manager secret via stdin and grant Cloud Build read access."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,255}", secret_name):
            raise CrGpuError("Invalid Secret Manager secret name.")
        if not secret_value:
            raise AuthError("Secret value must be nonempty.")
        try:
            existing = self._call(["secrets", "describe", secret_name, "--format=json"], missing_ok=True)
        except GcloudError as exc:
            # Auto-enable Secret Manager API on first use if disabled on the project.
            if "secretmanager.googleapis.com" in (exc.stderr or "") or "not enabled" in (exc.stderr or "").lower():
                self._call(["services", "enable", "secretmanager.googleapis.com"], timeout=180)
                existing = self._call(["secrets", "describe", secret_name, "--format=json"], missing_ok=True)
            else:
                raise
        if existing is None:
            self._call(["secrets", "create", secret_name, "--replication-policy=automatic"])
        # Pipe secret via stdin (`--data-file=-`) so it never touches disk, argv, or shell history.
        self._call(
            ["secrets", "versions", "add", secret_name, "--data-file=-"],
            data=secret_value,
            sensitive=True,
        )
        # Grant least-privilege secretAccessor ONLY on this secret to Cloud Build service accounts.
        sa_candidates: list[str] = []
        if self.config.service_account:
            sa_candidates.append(self.config.service_account)
        if self.config.project_number and self.config.project_number.isdigit():
            sa_candidates.append(f"{self.config.project_number}-compute@developer.gserviceaccount.com")
            sa_candidates.append(f"{self.config.project_number}@cloudbuild.gserviceaccount.com")
        for sa in dict.fromkeys(sa_candidates):
            try:
                self._call([
                    "secrets", "add-iam-policy-binding", secret_name,
                    f"--member=serviceAccount:{sa}",
                    "--role=roles/secretmanager.secretAccessor",
                ])
            except GcloudError:
                continue
        return secret_name

    def active_account(self) -> str:
        """Return currently authenticated active gcloud account email, or empty string."""
        out = self._call(
            ["auth", "list", "--filter=status:ACTIVE", "--format=value(account)"],
            include_project=False,
            timeout=30,
        )
        lines = [line.strip() for line in (out or "").splitlines() if line.strip()]
        return lines[0] if lines else ""

    def configured_default_project(self) -> str:
        """Return gcloud's currently configured default project, or empty string."""
        try:
            out = self._call(
                ["config", "get-value", "core/project"],
                include_project=False,
                timeout=15,
            )
        except GcloudError:
            return ""
        val = (out or "").strip()
        return "" if (not val or val == "(unset)") else val

    def list_projects(self, *, limit: int = 20) -> list[dict[str, str]]:
        """List accessible GCP projects (`projectId`, `name`, `projectNumber`)."""
        out = self._call(
            ["projects", "list", f"--limit={max(1, limit)}", "--format=json"],
            include_project=False,
            timeout=30,
        )
        try:
            raw = json.loads(out or "[]")
        except (TypeError, ValueError):
            return []
        projects: list[dict[str, str]] = []
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("projectId"):
                    projects.append(
                        {
                            "project_id": str(item["projectId"]),
                            "name": str(item.get("name") or item["projectId"]),
                            "project_number": str(item.get("projectNumber") or ""),
                        }
                    )
        return projects

    def describe_project(self, project_id: str) -> dict[str, Any] | None:
        out = self._call(
            ["projects", "describe", project_id, "--format=json"],
            include_project=False,
            missing_ok=True,
            timeout=30,
        )
        if not out:
            return None
        try:
            data = json.loads(out)
            return data if isinstance(data, dict) else None
        except (TypeError, ValueError):
            return None

    def is_billing_enabled(self, project_id: str) -> bool | None:
        """Return True/False if determinable, or None if billing API permission is unavailable."""
        try:
            out = self._call(
                ["billing", "projects", "describe", project_id, "--format=value(billingEnabled)"],
                include_project=False,
                timeout=30,
            )
        except GcloudError:
            return None
        val = (out or "").strip().lower()
        if val == "true":
            return True
        if val == "false":
            return False
        return None

    def list_enabled_services(self, project_id: str) -> set[str]:
        out = self._call(
            ["services", "list", "--enabled", "--format=value(config.name)"],
            project=project_id,
            timeout=45,
        )
        return {line.strip() for line in (out or "").splitlines() if line.strip()}

    def list_ar_repo_names(self, *, project_id: str, region: str) -> set[str]:
        out = self._call(
            ["artifacts", "repositories", "list", "--location", region, "--format=value(name)"],
            project=project_id,
            timeout=30,
        )
        names: set[str] = set()
        for line in (out or "").splitlines():
            clean = line.strip()
            if clean:
                names.add(clean.rsplit("/", 1)[-1])
        return names

    def enable_services(self, project_id: str, services: list[str]) -> None:
        if not services:
            return
        self._call(["services", "enable", *services], project=project_id, timeout=180)

    def ensure_ar_repo(
        self,
        repo_name: str,
        *,
        project_id: str,
        region: str,
        remote_upstream: str = "",
    ) -> bool:
        """Create Docker or remote-proxy Artifact Registry repository if absent. Returns True if created."""
        existing = self._call(
            ["artifacts", "repositories", "describe", repo_name, "--location", region, "--format=json"],
            project=project_id,
            missing_ok=True,
            timeout=30,
        )
        if existing is not None:
            return False
        if remote_upstream:
            self._call(
                [
                    "artifacts", "repositories", "create", repo_name,
                    "--repository-format=docker",
                    "--mode=remote-repository",
                    f"--remote-repo-config-desc=Remote proxy for {remote_upstream}",
                    f"--remote-docker-repo={remote_upstream}",
                    "--location", region,
                ],
                project=project_id,
                timeout=90,
            )
        else:
            self._call(
                [
                    "artifacts", "repositories", "create", repo_name,
                    "--repository-format=docker",
                    "--location", region,
                    "--description=crgpu Zstd GPU model images",
                ],
                project=project_id,
                timeout=90,
            )
        return True

    def run_interactive_login(self, *, no_browser: bool = False) -> int:
        """Launch official `gcloud auth login` interactively attached to the user's terminal."""
        binary = self.resolve_binary()
        if not binary:
            raise GcloudError("gcloud 未安装。请先执行 `brew install --cask google-cloud-sdk` 或安装 Google Cloud CLI。")
        cmd = [binary, "auth", "login"]
        if no_browser:
            cmd.append("--no-launch-browser")
        env = self.build_env()
        result = self._run(cmd, env=env, check=False)
        return int(result.returncode)


def service_location(description: dict) -> tuple[str, str, bool]:
    status = description.get("status") or {}
    url = status.get("url") or description.get("uri") or ""
    parts = urlsplit(url)
    if url and (parts.scheme != "https" or not parts.hostname or parts.username is not None or parts.query or parts.fragment):
        raise GcloudError("Cloud Run returned an invalid service URL.")
    revision = status.get("latestReadyRevisionName") or description.get("latestReadyRevision") or ""
    ready = any(
        condition.get("type") == "Ready" and condition.get("status") == "True"
        for condition in status.get("conditions", [])
    ) or (description.get("terminalCondition") or {}).get("state") == "CONDITION_SUCCEEDED"
    return url, revision, ready
