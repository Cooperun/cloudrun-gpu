"""Application engine for the Cloud Run GPU CLI."""

from __future__ import annotations

import hmac
import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from . import pricing
from .auth import HF_TOKEN_REF, REDACTED, Keychain, generate_api_key, keychain_account, redact_secret, runner_api_key_env, service_key_ref
from .contracts import (
    AuthError, AuthMode, BuildRequest, BuildResult, CostEstimate, CrGpuError, DeployRequest, DeployResult,
    GcloudError, GcpDoctorCheck, GcpDoctorReport, GlobalConfig, GpuPreset, GuardTickResult, HourlyBudgetPolicy,
    ProgressCallback, RunnerType, RuntimeState, ServiceNotFoundError, ServiceRecord, ServiceStatus, SleepResult,
    TestResult, WakeResult,
)
from .gcloud import (
    PROXY_KEY_ENV, Gcloud, build_image_uri, render_cloudbuild_yaml, render_cloudrun_service_yaml,
    resolve_image_uri, service_location, staging_objects,
)
from .hf_catalog import is_auxiliary_gguf, is_fork_only_gguf, parse_gguf_header, validate_gguf_header
from .integrations import GATEWAY_TOKEN_REF, HookRunner, NewApiClient, ResmanClient, read_gateway_token
from .models import LocalStore, safe_env_entry, service_to_dict, validate_service_name
from .perf import PerformancePrediction, predict_performance as _predict_performance


CLOUD_QUOTAS_BASE = "https://cloudquotas.googleapis.com/v1"

QUOTA_SPECS: dict[str, dict[str, Any]] = {
    "l4-nonzonal": {
        "key": "l4-nonzonal",
        "target": "l4-24g",
        "zonal": False,
        "quota_id": "NvidiaL4GpuAllocNoZonalRedundancyPerProjectRegion",
        "metric": "run.googleapis.com/nvidia_l4_gpu_allocation_no_zonal_redundancy",
        "label": "NVIDIA L4 GPU (非冗余 · $1.05/h)",
        "unit_label": "张 GPU",
        "scale": 1,
        "default_request": 3.0,
        "pref_slug": "l4-nonzonal",
    },
    "l4-zonal": {
        "key": "l4-zonal",
        "target": "l4-24g",
        "zonal": True,
        "quota_id": "NvidiaL4GpuAllocPerProjectRegion",
        "metric": "run.googleapis.com/nvidia_l4_gpu_allocation",
        "label": "NVIDIA L4 GPU (区域冗余)",
        "unit_label": "张 GPU",
        "scale": 1,
        "default_request": 3.0,
        "pref_slug": "l4-zonal",
    },
    "rtx6000-nonzonal": {
        "key": "rtx6000-nonzonal",
        "target": "rtx6000-48g",
        "zonal": False,
        "quota_id": "NvidiaRtxPro6000GpuAllocNoZonalRedundancyPerProjectRegion",
        "metric": "run.googleapis.com/nvidia_rtx_pro_6000_gpu_allocation_no_zonal_redundancy",
        "label": "NVIDIA RTX Pro 6000 GPU (非冗余 · 0.5/1.0卡)",
        "unit_label": "张整卡 GPU",
        "scale": 1000,
        "default_request": 2.0,
        "pref_slug": "rtx6000-nonzonal",
    },
    "rtx6000-zonal": {
        "key": "rtx6000-zonal",
        "target": "rtx6000-48g",
        "zonal": True,
        "quota_id": "NvidiaRtxPro6000GpuAllocPerProjectRegion",
        "metric": "run.googleapis.com/nvidia_rtx_pro_6000_gpu_allocation",
        "label": "NVIDIA RTX Pro 6000 GPU (区域冗余)",
        "unit_label": "张整卡 GPU",
        "scale": 1000,
        "default_request": 2.0,
        "pref_slug": "rtx6000-zonal",
    },
    "memory": {
        "key": "memory",
        "target": "memory",
        "zonal": False,
        "quota_id": "MemAllocPerProjectRegion",
        "metric": "run.googleapis.com/mem_allocation",
        "label": "Cloud Run 区域总内存 (影响并发与切卡冷却)",
        "unit_label": "GiB",
        "scale": 1024**3,
        "default_request": 80.0,
        "pref_slug": "memory",
    },
}


def resolve_quota_spec(target: str, *, zonal: bool = False) -> dict[str, Any]:
    """Resolve a user-friendly quota target (`l4-24g`, `rtx6000-48g`, `memory`, etc.) to its GCP Cloud Quotas spec."""
    norm = (target or "").strip().lower()
    if norm in QUOTA_SPECS:
        return dict(QUOTA_SPECS[norm])
    if norm in {"l4", "l4-24g", "nvidia-l4"}:
        return dict(QUOTA_SPECS["l4-zonal" if zonal else "l4-nonzonal"])
    if norm in {"rtx6000", "rtx6000-48g", "rtx6000-96g", "nvidia-rtx-pro-6000"}:
        return dict(QUOTA_SPECS["rtx6000-zonal" if zonal else "rtx6000-nonzonal"])
    if norm in {"memory", "mem", "ram", "mem-allocation"}:
        return dict(QUOTA_SPECS["memory"])
    raise CrGpuError(
        f"不支持的配额目标 `{target}`。可选：l4-24g / rtx6000-48g / rtx6000-96g / memory"
    )


def _extract_quota_info_value(info: dict[str, Any], region: str) -> tuple[int, bool, str]:
    """Extract `(current_raw_value, is_eligible, ineligibility_reason)` for `region` from a Cloud Quotas QuotaInfo."""
    elig_obj = info.get("quotaIncreaseEligibility") or {}
    eligible = bool(elig_obj.get("isEligible", False))
    reason = str(elig_obj.get("ineligibilityReason") or "")

    exact_val: int | None = None
    fallback_val: int | None = None
    for di in info.get("dimensionsInfos") or []:
        if not isinstance(di, dict):
            continue
        dims = di.get("dimensions") or {}
        locs = di.get("applicableLocations") or []
        details = di.get("details") or {}
        raw = details.get("value")
        try:
            parsed = int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            parsed = 0
        if dims.get("region") == region:
            exact_val = parsed
            break
        if not dims and (not locs or region in locs):
            fallback_val = parsed
    val = exact_val if exact_val is not None else (fallback_val if fallback_val is not None else 0)
    return val, eligible, reason


def _extract_gcp_api_error(resp: httpx.Response) -> str:
    """Extract a concise error message from a Google Cloud REST API error response."""
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
    except ValueError:
        pass
    return (resp.text or "").strip()[:240] or f"HTTP {resp.status_code}"


def _progress(callback: ProgressCallback | None, message: str) -> None:
    if callback is not None:
        callback(message)


class CrGpuEngine:
    def __init__(
        self, config_dir: Path | None = None, *, gcloud: Gcloud | None = None, keychain: Keychain | None = None,
        new_api: NewApiClient | None = None, resman: ResmanClient | None = None,
        hook_runner: HookRunner | None = None,
        http_client_factory: Callable[..., httpx.Client] = httpx.Client,
        clock: Callable[[], float] = time.time, monotonic: Callable[[], float] = time.monotonic,
        poll_wait: Callable[[float], None] = time.sleep,
    ):
        self._store = LocalStore(config_dir)
        self.config = self._store.load_config()
        self._gcloud = gcloud if gcloud is not None else Gcloud(self.config)
        self._keychain = keychain if keychain is not None else Keychain()
        self._new_api = new_api if new_api is not None else NewApiClient(self.config, http_client_factory)
        self._resman = resman if resman is not None else ResmanClient(self.config)
        self._hooks = hook_runner if hook_runner is not None else HookRunner()
        self._http_client_factory = http_client_factory
        self._clock = clock
        self._monotonic = monotonic
        self._poll_wait = poll_wait

    def predict_performance(
        self,
        preset_id: str,
        *,
        weight_gb: float,
        mmproj_gb: float = 0.0,
        ctx_size: int = 32768,
        n_parallel: int = 2,
        model_hint: str = "",
    ) -> PerformancePrediction:
        return _predict_performance(
            preset_id,
            weight_gb=weight_gb,
            mmproj_gb=mmproj_gb,
            ctx_size=ctx_size,
            n_parallel=n_parallel,
            model_hint=model_hint,
        )

    def get_hf_token(self) -> str | None:
        """Read the user's HuggingFace token from macOS Keychain (never logged or persisted on disk)."""
        try:
            return self._keychain.get(HF_TOKEN_REF)
        except AuthError:
            return None

    def hf_auth_status(self) -> dict[str, Any]:
        """Return safe HuggingFace auth metadata (never includes the raw token)."""
        cfg = self.load_config()
        has_keychain = bool(self.get_hf_token())
        secret_name = (cfg.hf_token_secret_name or "").strip()
        return {
            "configured": bool(secret_name),
            "has_local_keychain": has_keychain,
            "username": cfg.hf_username,
            "secret_name": secret_name,
            "keychain_ref": HF_TOKEN_REF,
        }

    def configure_hf_auth(
        self,
        token: str,
        *,
        secret_name: str = "crgpu-hf-token",
        sync_gcp: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Verify an HF token via whoami-v2, store in Keychain, and sync to GCP Secret Manager."""
        cleaned = token.strip()
        if not cleaned or len(cleaned) < 8:
            raise AuthError("HuggingFace Token 不能为空（请从 https://huggingface.co/settings/tokens 获取 Read Token）。")

        _progress(on_progress, "正在向 HuggingFace 验证 Token 身份...")
        try:
            with self._direct_client() as client:
                resp = client.get(
                    "https://huggingface.co/api/whoami-v2",
                    headers={"Authorization": f"Bearer {cleaned}"},
                    timeout=20,
                )
        except (httpx.HTTPError, ValueError):
            raise AuthError("无法连接 HuggingFace 验证 Token（请检查网络或代理设置）。") from None

        if resp.status_code != 200:
            raise AuthError(f"HuggingFace Token 验证失败（HTTP {resp.status_code}），请确认 Token 有效且未过期。")
        try:
            info = resp.json()
            username = str(info.get("name") or info.get("fullname") or "huggingface-user")
        except ValueError:
            username = "huggingface-user"

        _progress(on_progress, f"身份验证通过 ({username})，正在安全写入 macOS Keychain...")
        self._keychain.set(HF_TOKEN_REF, cleaned)

        cfg = self.load_config()
        cfg.hf_username = username
        synced_secret = ""
        if sync_gcp:
            _progress(on_progress, f"正在通过标准输入同步至 GCP Secret Manager ({secret_name}) 并授权 Cloud Build...")
            synced_secret = self._gcloud.sync_secret_manager(secret_name, cleaned)
            cfg.hf_token_secret_name = synced_secret
        self.save_config(cfg)
        return {
            "ok": True,
            "username": username,
            "keychain_ref": HF_TOKEN_REF,
            "secret_name": synced_secret,
            "gcp_synced": bool(synced_secret),
        }

    def clear_hf_auth(self) -> None:
        """Remove local HF token from Keychain and clear HF metadata from config.toml."""
        self._keychain.delete(HF_TOKEN_REF)
        cfg = self.load_config()
        cfg.hf_token_secret_name = ""
        cfg.hf_username = ""
        self.save_config(cfg)

    def detect_local_hf_token(self) -> tuple[str, str]:
        """Detect an existing local HF token from HF_TOKEN env or huggingface-cli cache."""
        import os

        env_tok = (os.environ.get("HF_TOKEN") or "").strip()
        if len(env_tok) >= 8:
            return env_tok, "环境变量 HF_TOKEN"
        cache_file = Path("~/.cache/huggingface/token").expanduser()
        try:
            if cache_file.is_file():
                tok = cache_file.read_text(encoding="utf-8").strip()
                if len(tok) >= 8:
                    return tok, "~/.cache/huggingface/token"
        except OSError:
            pass
        return "", ""

    def configured_default_gcp_project(self) -> str:
        """Return gcloud's default project if already configured on this machine."""
        return self._gcloud.configured_default_project()

    def gcp_interactive_login(self, *, no_browser: bool = False) -> int:
        """Launch official `gcloud auth login` interactively in the terminal."""
        return self._gcloud.run_interactive_login(no_browser=no_browser)

    def list_gcp_projects(self, *, limit: int = 20) -> list[dict[str, str]]:
        """List accessible GCP projects for the currently logged-in Google account."""
        return self._gcloud.list_projects(limit=limit)

    def fetch_gpu_quotas(self) -> dict[str, dict[str, int]] | None:
        """Query live Cloud Run GPU quotas for the configured project/region via Service Usage API.

        Returns e.g. `{"nvidia-l4": {"non_zonal": 0, "zonal": 0}, "nvidia-rtx-pro-6000": {"non_zonal": 3000, "zonal": 0}}`,
        or None if unavailable/offline.
        """
        cfg = self.load_config()
        if not cfg.project_id or cfg.project_id == "my-gcp-project":
            return None
        try:
            token = self._gcloud.access_token()
            url = f"https://serviceusage.googleapis.com/v1beta1/projects/{cfg.project_id}/services/run.googleapis.com/consumerQuotaMetrics"
            with self._direct_client() as client:
                resp = client.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=12)
            if resp.status_code != 200:
                return None
            payload = resp.json()
        except Exception:
            return None

        metric_map = {
            "run.googleapis.com/nvidia_l4_gpu_allocation": ("nvidia-l4", "zonal"),
            "run.googleapis.com/nvidia_l4_gpu_allocation_no_zonal_redundancy": ("nvidia-l4", "non_zonal"),
            "run.googleapis.com/nvidia_rtx_pro_6000_gpu_allocation": ("nvidia-rtx-pro-6000", "zonal"),
            "run.googleapis.com/nvidia_rtx_pro_6000_gpu_allocation_no_zonal_redundancy": ("nvidia-rtx-pro-6000", "non_zonal"),
        }
        quotas: dict[str, dict[str, int]] = {
            "nvidia-l4": {"non_zonal": 0, "zonal": 0},
            "nvidia-rtx-pro-6000": {"non_zonal": 0, "zonal": 0},
        }
        found_any = False
        for metric in payload.get("metrics", []):
            key = metric_map.get(str(metric.get("metric") or ""))
            if not key:
                continue
            found_any = True
            accel, mode = key
            best = 0
            for lim in metric.get("consumerQuotaLimits", []):
                for bucket in lim.get("quotaBuckets", []):
                    dims = bucket.get("dimensions") or {}
                    if dims and dims.get("region") != cfg.region:
                        continue
                    raw = bucket.get("effectiveLimit")
                    if raw is None:
                        raw = bucket.get("defaultLimit")
                    try:
                        val = int(raw) if raw is not None else 0
                    except (TypeError, ValueError):
                        val = 0
                    if dims.get("region") == cfg.region:
                        best = max(best, val)
                    elif best == 0:
                        best = max(best, val)
            quotas[accel][mode] = best
        return quotas if found_any else None

    def check_gpu_quota_for_preset(
        self,
        preset_id: str,
        *,
        zonal_redundancy: bool = False,
        quotas: dict[str, dict[str, int]] | None = None,
    ) -> tuple[bool, str]:
        """Return `(ok, reason)` checking live Cloud Run GPU quota for the chosen preset."""
        q = quotas if quotas is not None else self.fetch_gpu_quotas()
        if not q:
            return True, ""
        preset = self.get_preset(preset_id)
        mode = "zonal" if zonal_redundancy else "non_zonal"
        mode_zh = "区域冗余" if zonal_redundancy else "非冗余"
        limit = q.get(preset.accelerator, {}).get(mode, 0)
        if limit > 0:
            return True, ""

        available_opts: list[str] = []
        for p in self.list_presets():
            if q.get(p.accelerator, {}).get("non_zonal", 0) > 0:
                available_opts.append(f"{p.id} (非冗余)")
            if q.get(p.accelerator, {}).get("zonal", 0) > 0:
                available_opts.append(f"{p.id} (冗余)")
        avail_str = f"当前可用: {', '.join(available_opts)}" if available_opts else "当前区域暂无可用 GPU 配额，请运行 `crgpu quota request` 申请"
        return False, f"GCP 项目在 {self.config.region} 无 {preset.id} ({preset.accelerator}) {mode_zh}配额（{avail_str}）"

    def quota_console_url(self, *, project_id: str | None = None) -> str:
        """Return the direct GCP Console Cloud Quotas URL filtered to Cloud Run."""
        pid = (project_id or self.load_config().project_id or "").strip()
        if not pid or pid == "my-gcp-project":
            return "https://g.co/cloudrun/gpu-quota"
        return f"https://console.cloud.google.com/iam-admin/quotas?project={pid}&service=run.googleapis.com"

    def _cloud_quotas_request(
        self,
        method: str,
        path: str,
        *,
        project_id: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        token = self._gcloud.access_token()
        url = f"{CLOUD_QUOTAS_BASE}/projects/{project_id}/locations/global/{path.lstrip('/')}"
        headers = {"Authorization": f"Bearer {token}"}
        try:
            with self._direct_client() as client:
                resp = client.request(method, url, headers=headers, params=params, json=json_body, timeout=20)
        except (httpx.HTTPError, ValueError) as exc:
            raise GcloudError(f"无法连接 Google Cloud Quotas API（请检查网络/代理）: {exc}") from None

        if resp.status_code == 403 and "cloudquotas.googleapis.com" in resp.text and "SERVICE_DISABLED" in resp.text:
            self._gcloud.enable_services(project_id, ["cloudquotas.googleapis.com"])
            token = self._gcloud.access_token()
            headers = {"Authorization": f"Bearer {token}"}
            with self._direct_client() as client:
                resp = client.request(method, url, headers=headers, params=params, json=json_body, timeout=20)
        return resp

    def list_cloud_quotas(self, *, region: str | None = None) -> dict[str, Any]:
        """List live Cloud Run GPU & regional memory quotas plus any pending/granted quota increase requests."""
        cfg = self.load_config()
        pid = (cfg.project_id or "").strip()
        if not pid or pid == "my-gcp-project":
            raise CrGpuError("尚未绑定 GCP 项目，请先运行 `crgpu setup` 或 `crgpu gcp-login`。")
        target_region = (region or cfg.region or "us-central1").strip()
        console_url = self.quota_console_url(project_id=pid)

        # Fetch existing quota preferences (pending/granted requests)
        prefs_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        pref_resp = self._cloud_quotas_request("GET", "quotaPreferences", project_id=pid, params={"pageSize": 100})
        if pref_resp.status_code == 200:
            for item in (pref_resp.json() or {}).get("quotaPreferences") or []:
                if not isinstance(item, dict) or item.get("service") != "run.googleapis.com":
                    continue
                dims = item.get("dimensions") or {}
                q_id = str(item.get("quotaId") or "")
                q_reg = str(dims.get("region") or "")
                if q_id and q_reg:
                    prefs_by_key[(q_id, q_reg)] = item

        rows: list[dict[str, Any]] = []
        for spec in QUOTA_SPECS.values():
            q_id = spec["quota_id"]
            info_resp = self._cloud_quotas_request(
                "GET",
                f"services/run.googleapis.com/quotaInfos/{q_id}",
                project_id=pid,
            )
            if info_resp.status_code != 200:
                detail = _extract_gcp_api_error(info_resp)
                raise GcloudError(f"查询配额 {q_id} 失败（HTTP {info_resp.status_code}）: {detail}")
            info = info_resp.json()
            raw_val, eligible, inelig_reason = _extract_quota_info_value(info, target_region)
            scale = spec["scale"]
            disp = round(raw_val / scale, 2) if scale > 1 else raw_val

            pref_raw = prefs_by_key.get((q_id, target_region))
            pref_summary: dict[str, Any] | None = None
            if pref_raw:
                qcfg = pref_raw.get("quotaConfig") or {}
                pref_val_raw = int(qcfg.get("preferredValue") or 0)
                granted_raw = qcfg.get("grantedValue")
                pref_summary = {
                    "name": str(pref_raw.get("name") or ""),
                    "preferred_raw": pref_val_raw,
                    "preferred_display": round(pref_val_raw / scale, 2) if scale > 1 else pref_val_raw,
                    "granted_raw": int(granted_raw) if granted_raw is not None else None,
                    "granted_display": (
                        (round(int(granted_raw) / scale, 2) if scale > 1 else int(granted_raw))
                        if granted_raw is not None
                        else None
                    ),
                    "reconciling": bool(pref_raw.get("reconciling")),
                    "state_detail": str(qcfg.get("stateDetail") or ""),
                    "update_time": str(pref_raw.get("updateTime") or ""),
                }

            rows.append(
                {
                    "key": spec["key"],
                    "target": spec["target"],
                    "zonal": spec["zonal"],
                    "quota_id": q_id,
                    "metric": spec["metric"],
                    "label": spec["label"],
                    "unit_label": spec["unit_label"],
                    "scale": scale,
                    "current_raw": raw_val,
                    "current_display": disp,
                    "eligible": eligible,
                    "ineligible_reason": inelig_reason,
                    "default_request": spec["default_request"],
                    "preference": pref_summary,
                }
            )
        return {
            "project_id": pid,
            "region": target_region,
            "console_url": console_url,
            "quotas": rows,
        }

    def request_quota_increase(
        self,
        target: str,
        *,
        value: float | None = None,
        zonal: bool = False,
        region: str | None = None,
        email: str = "",
        justification: str = "",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Submit (or preview via dry_run) a Cloud Run GPU / Memory quota increase request via Cloud Quotas v1 API."""
        cfg = self.load_config()
        pid = (cfg.project_id or "").strip()
        if not pid or pid == "my-gcp-project":
            raise CrGpuError("尚未绑定 GCP 项目，请先运行 `crgpu setup` 或 `crgpu gcp-login`。")
        spec = resolve_quota_spec(target, zonal=zonal)
        target_region = (region or cfg.region or "us-central1").strip()
        console_url = self.quota_console_url(project_id=pid)

        req_display = float(spec["default_request"]) if value is None else float(value)
        if not math.isfinite(req_display) or req_display <= 0:
            raise CrGpuError(f"申请配额数值必须大于 0（当前输入: {value}）。")
        scale = int(spec["scale"])
        req_raw = int(round(req_display * scale))
        if req_raw <= 0:
            raise CrGpuError("换算后的配额目标值必须大于 0。")

        # Verify current quota & eligibility first
        info_resp = self._cloud_quotas_request(
            "GET",
            f"services/run.googleapis.com/quotaInfos/{spec['quota_id']}",
            project_id=pid,
        )
        if info_resp.status_code != 200:
            detail = _extract_gcp_api_error(info_resp)
            raise GcloudError(f"查询当前配额失败（HTTP {info_resp.status_code}）: {detail}")
        current_raw, eligible, inelig_reason = _extract_quota_info_value(info_resp.json(), target_region)
        current_display = round(current_raw / scale, 2) if scale > 1 else current_raw

        if req_raw <= current_raw:
            raise CrGpuError(
                f"目标配额 ({req_display:g} {spec['unit_label']}) 不大于当前已有配额 "
                f"({current_display:g} {spec['unit_label']})，无需重复申请。"
            )
        if not eligible:
            raise CrGpuError(
                f"GCP 当前标记 {spec['label']} 暂不支持 API 提额（原因: {inelig_reason or 'INELIGIBLE'}），"
                f"请前往网页控制台查看：{console_url}"
            )

        contact_email = (email or "").strip()
        if not contact_email:
            try:
                contact_email = self._gcloud.active_account()
            except GcloudError:
                contact_email = ""
        if not contact_email or "@" not in contact_email:
            raise CrGpuError("无法自动获取联系邮箱，请通过 `--email you@example.com` 指定用于接收 GCP 审批通知的邮箱。")

        just = (justification or "").strip()
        if not just:
            if spec["target"] == "memory":
                just = (
                    f"Increasing Cloud Run regional memory allocation in {target_region} to support "
                    "on-demand GPU LLM inference services and smooth model switching."
                )
            else:
                mode_en = "with zonal redundancy" if spec["zonal"] else "without zonal redundancy"
                just = (
                    f"Deploying on-demand serverless LLM inference workloads on Cloud Run "
                    f"{spec['target']} GPU ({mode_en}) with scale-to-zero in {target_region}."
                )

        safe_region = re.sub(r"[^a-z0-9-]", "-", target_region.lower()).strip("-")
        pref_id = f"crgpu-{spec['pref_slug']}-{safe_region}"[:63].rstrip("-")
        payload = {
            "service": "run.googleapis.com",
            "quotaId": spec["quota_id"],
            "dimensions": {"region": target_region},
            "quotaConfig": {"preferredValue": str(req_raw)},
            "contactEmail": contact_email,
            "justification": just,
        }

        base_result: dict[str, Any] = {
            "ok": True,
            "dry_run": dry_run,
            "submitted": False,
            "project_id": pid,
            "region": target_region,
            "target": spec["target"],
            "zonal": spec["zonal"],
            "label": spec["label"],
            "quota_id": spec["quota_id"],
            "preference_id": pref_id,
            "unit_label": spec["unit_label"],
            "current_raw": current_raw,
            "current_display": current_display,
            "requested_raw": req_raw,
            "requested_display": req_display,
            "contact_email": contact_email,
            "justification": just,
            "console_url": console_url,
            "payload": payload,
        }
        if dry_run:
            return base_result

        patch_resp = self._cloud_quotas_request(
            "PATCH",
            f"quotaPreferences/{pref_id}",
            project_id=pid,
            params={"allowMissing": "true"},
            json_body=payload,
        )
        if patch_resp.status_code not in (200, 201):
            detail = _extract_gcp_api_error(patch_resp)
            hint = ""
            if patch_resp.status_code == 403:
                hint = "（请确认当前 Google 账号拥有 Quota Administrator / Service Usage Admin 权限，或改在网页控制台提交）"
            raise GcloudError(
                f"提交 GCP 配额申请失败（HTTP {patch_resp.status_code}）: {detail}{hint}\n网页入口: {console_url}"
            )
        body = patch_resp.json() if patch_resp.content else {}
        qcfg = body.get("quotaConfig") or {}
        granted_raw = qcfg.get("grantedValue")
        granted_display = (
            (round(int(granted_raw) / scale, 2) if scale > 1 else int(granted_raw))
            if granted_raw is not None
            else None
        )
        reconciling = bool(body.get("reconciling"))
        state_detail = str(qcfg.get("stateDetail") or "")
        return {
            **base_result,
            "submitted": True,
            "preference_name": str(body.get("name") or ""),
            "reconciling": reconciling,
            "granted_raw": int(granted_raw) if granted_raw is not None else None,
            "granted_display": granted_display,
            "state_detail": state_detail,
            "immediately_granted": (granted_raw is not None and int(granted_raw) >= req_raw and not reconciling),
        }

    def gcp_doctor(self) -> GcpDoctorReport:
        """Run a read-only readiness & authentication audit for GCP + optional HuggingFace."""
        cfg = self.load_config()
        checks: list[GcpDoctorCheck] = []
        gcloud_path = self._gcloud.resolve_binary()
        active_account = ""
        project_id = (cfg.project_id or "").strip()
        project_number = (cfg.project_number or "").strip()
        billing_enabled: bool | None = None
        missing_apis: list[str] = []
        missing_ar_repos: list[str] = []

        # 1. gcloud CLI presence
        if gcloud_path:
            checks.append(GcpDoctorCheck("gcloud", "Google Cloud CLI", "ok", gcloud_path))
        else:
            checks.append(
                GcpDoctorCheck(
                    "gcloud",
                    "Google Cloud CLI",
                    "fail",
                    "未检测到 gcloud 命令",
                    "macOS: brew install --cask google-cloud-sdk  或运行 crgpu init --gcloud-bin <路径>",
                )
            )
            return GcpDoctorReport(
                ok=False, gcloud_path="", active_account="", project_id=project_id,
                project_number=project_number, region=cfg.region, billing_enabled=None,
                missing_apis=[], missing_ar_repos=[], checks=checks,
            )

        # 2. Active Google account auth
        try:
            active_account = self._gcloud.active_account()
        except GcloudError as exc:
            checks.append(GcpDoctorCheck("auth", "Google 账号鉴权", "fail", f"无法检查登录态 ({exc})", "运行 crgpu gcp-login"))
            active_account = ""
        else:
            if active_account:
                checks.append(GcpDoctorCheck("auth", "Google 账号鉴权", "ok", active_account))
            else:
                checks.append(
                    GcpDoctorCheck(
                        "auth",
                        "Google 账号鉴权",
                        "fail",
                        "尚未登录 Google Cloud 账号",
                        "运行 crgpu gcp-login（或在 TUI 按 c 点击「Google 浏览器登录」）",
                    )
                )

        # 3. Project selection & validity
        is_placeholder = (not project_id) or project_id == "my-gcp-project"
        project_ok = False
        if not active_account:
            checks.append(GcpDoctorCheck("project", "GCP Project", "warn", f"{project_id or '(未设置)'}（待登录后校验）", "请先完成 Google 登录"))
        elif is_placeholder:
            checks.append(
                GcpDoctorCheck(
                    "project",
                    "GCP Project",
                    "fail",
                    f"仍为默认占位值 ({project_id or '空'})",
                    "运行 crgpu gcp-login 选择真实项目，或 crgpu init --project <PROJECT_ID>",
                )
            )
        else:
            try:
                proj = self._gcloud.describe_project(project_id)
            except GcloudError:
                proj = None
            if proj and proj.get("projectId"):
                project_ok = True
                project_number = str(proj.get("projectNumber") or project_number)
                checks.append(
                    GcpDoctorCheck(
                        "project",
                        "GCP Project",
                        "ok",
                        f"{project_id} (#{project_number} · {cfg.region})",
                    )
                )
            else:
                checks.append(
                    GcpDoctorCheck(
                        "project",
                        "GCP Project",
                        "fail",
                        f"无权访问或不存在项目 {project_id}",
                        "运行 crgpu gcp-login 重新选择你有权限的 GCP 项目",
                    )
                )

        # 4. Billing check
        if project_ok:
            billing_enabled = self._gcloud.is_billing_enabled(project_id)
            if billing_enabled is True:
                checks.append(GcpDoctorCheck("billing", "GCP 结算账号", "ok", "已启用结算（可使用 Cloud Run GPU）"))
            elif billing_enabled is False:
                checks.append(
                    GcpDoctorCheck(
                        "billing",
                        "GCP 结算账号",
                        "fail",
                        "该项目尚未绑定有效结算账号",
                        f"前往 https://console.cloud.google.com/billing/linkedaccount?project={project_id} 关联结算账号",
                    )
                )
            else:
                checks.append(
                    GcpDoctorCheck(
                        "billing",
                        "GCP 结算账号",
                        "warn",
                        "无法查询结算状态（可能缺少 billing.projects.get 权限）",
                        "若部署时报 Billing 错误，请到 GCP 控制台确认项目已关联结算账号",
                    )
                )

        # 5. Required APIs check
        required_apis = ["run.googleapis.com", "cloudbuild.googleapis.com", "artifactregistry.googleapis.com"]
        if project_ok:
            try:
                enabled = self._gcloud.list_enabled_services(project_id)
                missing_apis = [api for api in required_apis if api not in enabled]
                if not missing_apis:
                    sm_note = "（含 Secret Manager）" if "secretmanager.googleapis.com" in enabled else "（Secret Manager 将在绑定 HF Token 时按需开启）"
                    checks.append(GcpDoctorCheck("apis", "必需云端 API", "ok", f"Cloud Run / Cloud Build / AR 均已开启{sm_note}"))
                else:
                    checks.append(
                        GcpDoctorCheck(
                            "apis",
                            "必需云端 API",
                            "fail",
                            f"缺少: {', '.join(missing_apis)}",
                            "运行 crgpu gcp-login --bootstrap（或在 TUI 按 c 一键初始化）",
                        )
                    )
            except GcloudError:
                checks.append(GcpDoctorCheck("apis", "必需云端 API", "warn", "无法列出已启用 API", "确认当前账号具备 Service Usage 查看权限"))

        # 6. Artifact Registry repositories check
        if project_ok and "artifactregistry.googleapis.com" not in missing_apis:
            try:
                existing_repos = self._gcloud.list_ar_repo_names(project_id=project_id, region=cfg.region)
                expected = [r for r in (cfg.ar_repo, cfg.ghcr_proxy_repo) if r]
                missing_ar_repos = [r for r in expected if r not in existing_repos]
                if not missing_ar_repos:
                    checks.append(GcpDoctorCheck("ar_repos", "AR 镜像与代理仓库", "ok", f"{cfg.ar_repo} & {cfg.ghcr_proxy_repo} ({cfg.region})"))
                else:
                    checks.append(
                        GcpDoctorCheck(
                            "ar_repos",
                            "AR 镜像与代理仓库",
                            "warn",
                            f"待创建: {', '.join(missing_ar_repos)}",
                            "运行 crgpu gcp-login --bootstrap（或在 TUI 按 c 一键初始化）",
                        )
                    )
            except GcloudError:
                checks.append(GcpDoctorCheck("ar_repos", "AR 镜像与代理仓库", "warn", "无法检查 AR 仓库列表", "运行 crgpu gcp-login --bootstrap 初始化"))

        # 7. Real-time Cloud Run GPU quota discovery (read-only)
        if project_ok:
            gpu_quotas = self.fetch_gpu_quotas()
            if gpu_quotas:
                parts: list[str] = []
                any_avail = False
                for accel, label in (("nvidia-rtx-pro-6000", "RTX Pro 6000"), ("nvidia-l4", "L4")):
                    nz = gpu_quotas.get(accel, {}).get("non_zonal", 0)
                    zn = gpu_quotas.get(accel, {}).get("zonal", 0)
                    if nz > 0 or zn > 0:
                        any_avail = True
                        tags = []
                        if nz > 0:
                            tags.append(f"非冗余 ✅ ({nz})")
                        if zn > 0:
                            tags.append(f"冗余 ✅ ({zn})")
                        parts.append(f"{label}: {' / '.join(tags)}")
                    else:
                        parts.append(f"{label}: 无配额")
                checks.append(
                    GcpDoctorCheck(
                        "gpu_quota",
                        f"GPU 实时配额 ({cfg.region})",
                        "ok" if any_avail else "fail",
                        " · ".join(parts),
                        "" if any_avail else "前往 g.co/cloudrun/gpu-quota 申请 Cloud Run GPU 配额",
                    )
                )

        # 8. Optional HuggingFace auth
        if cfg.hf_token_secret_name:
            who = f"@{cfg.hf_username} · " if cfg.hf_username else ""
            checks.append(GcpDoctorCheck("hf_auth", "HuggingFace 授权 (可选)", "ok", f"{who}Secret Manager ({cfg.hf_token_secret_name})"))
        else:
            checks.append(
                GcpDoctorCheck(
                    "hf_auth",
                    "HuggingFace 授权 (可选)",
                    "warn",
                    "未配置（公开模型可直接部署，带 🔒 的 Gated 模型需授权）",
                    "运行 crgpu hf-login 或在 TUI 按 h 配置 Read Token",
                )
            )

        required_keys = {"gcloud", "auth", "project", "billing", "apis"}
        all_ok = all(c.status != "fail" for c in checks if c.key in required_keys) and not missing_ar_repos
        return GcpDoctorReport(
            ok=all_ok,
            gcloud_path=gcloud_path,
            active_account=active_account,
            project_id=project_id,
            project_number=project_number,
            region=cfg.region,
            billing_enabled=billing_enabled,
            missing_apis=missing_apis,
            missing_ar_repos=missing_ar_repos,
            checks=checks,
        )

    def bootstrap_gcp(
        self,
        *,
        project_id: str | None = None,
        region: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Configure project metadata, enable required GCP APIs, and create missing AR repos."""
        cfg = self.load_config()
        target_project = (project_id or cfg.project_id or "").strip()
        target_region = (region or cfg.region or "us-central1").strip()
        if not target_project or target_project == "my-gcp-project":
            raise CrGpuError("请先指定有效的 GCP Project ID（例如 crgpu gcp-login --project <ID>）。")

        _progress(on_progress, f"正在核对 GCP 项目 {target_project}...")
        proj = self._gcloud.describe_project(target_project)
        if not proj:
            raise CrGpuError(f"无法访问 GCP 项目 {target_project}，请确认已登录且有项目权限。")

        proj_num = str(proj.get("projectNumber") or cfg.project_number or "")
        cfg.project_id = target_project
        cfg.region = target_region
        if proj_num:
            cfg.project_number = proj_num
            if not cfg.service_account or "123456789012" in cfg.service_account:
                cfg.service_account = f"{proj_num}-compute@developer.gserviceaccount.com"
            if not cfg.staging_bucket or "123456789012" in cfg.staging_bucket:
                cfg.staging_bucket = f"crgpu-staging-{proj_num}"
        self.save_config(cfg)

        apis = [
            "run.googleapis.com",
            "cloudbuild.googleapis.com",
            "artifactregistry.googleapis.com",
            "secretmanager.googleapis.com",
        ]
        _progress(on_progress, "正在开启所需 GCP API（Cloud Run / Cloud Build / Artifact Registry / Secret Manager）...")
        self._gcloud.enable_services(target_project, apis)

        created_repos: list[str] = []
        if cfg.ar_repo:
            _progress(on_progress, f"正在检查/创建 Artifact Registry 镜像仓库 ({cfg.ar_repo})...")
            if self._gcloud.ensure_ar_repo(cfg.ar_repo, project_id=target_project, region=target_region):
                created_repos.append(cfg.ar_repo)
        if cfg.ghcr_proxy_repo:
            _progress(on_progress, f"正在检查/创建 GHCR 远端代理仓库 ({cfg.ghcr_proxy_repo})...")
            try:
                if self._gcloud.ensure_ar_repo(
                    cfg.ghcr_proxy_repo,
                    project_id=target_project,
                    region=target_region,
                    remote_upstream="https://ghcr.io",
                ):
                    created_repos.append(cfg.ghcr_proxy_repo)
            except GcloudError:
                _progress(on_progress, f"跳过 GHCR 远端代理仓库自动创建（如已存在或受限可忽略）。")

        return {
            "ok": True,
            "project_id": cfg.project_id,
            "project_number": cfg.project_number,
            "region": cfg.region,
            "apis_enabled": apis,
            "created_ar_repos": created_repos,
        }

    def _timestamp(self) -> str:
        return datetime.fromtimestamp(self._clock(), timezone.utc).isoformat()

    def list_presets(self) -> list[GpuPreset]:
        return pricing.list_presets()

    def get_preset(self, preset_id: str) -> GpuPreset:
        return pricing.get_preset(preset_id)

    def estimate_cost(
        self, preset_id: str, *, max_instances: int = 1, zonal_redundancy: bool = False, storage_gb: float = 0.0,
    ) -> CostEstimate:
        return pricing.estimate_cost(
            preset_id, max_instances=max_instances, zonal_redundancy=zonal_redundancy, storage_gb=storage_gb,
        )

    def validate_hourly_budget(
        self, preset_id: str, budget: HourlyBudgetPolicy, *, max_instances: int = 1,
    ) -> CostEstimate:
        return pricing.validate_hourly_budget(preset_id, budget, max_instances, config=self.config)

    def save_config(self, config: GlobalConfig) -> str:
        path = self._store.save_config(config)
        self.load_config()
        return str(path)

    def load_config(self) -> GlobalConfig:
        self.config = self._store.load_config()
        self._gcloud.config = self._new_api.config = self._resman.config = self.config
        return self.config

    def list_services(self) -> list[ServiceRecord]:
        return self._store.list_services()

    def list_available_images(self, *, include_remote: bool = True) -> list[dict[str, Any]]:
        """Discover ready-to-deploy images from local managed records and Artifact Registry."""
        by_uri: dict[str, dict[str, Any]] = {}
        for rec in self.list_services():
            short = rec.image.rsplit("/", 1)[-1] if "/" in rec.image else rec.image
            by_uri[rec.image] = {
                "image": rec.image,
                "short_name": short,
                "size_gb": rec.storage_gb,
                "source": "managed",
                "service_name": rec.name,
                "model_alias": rec.model_alias,
            }
        if include_remote:
            try:
                for item in self._gcloud.list_ar_images():
                    uri = str(item["image"])
                    if uri in by_uri:
                        if not by_uri[uri].get("size_gb") and item.get("size_gb"):
                            by_uri[uri]["size_gb"] = item["size_gb"]
                    else:
                        by_uri[uri] = dict(item)
            except CrGpuError:
                pass
        return sorted(by_uri.values(), key=lambda x: (0 if x.get("source") == "managed" else 1, str(x.get("short_name", ""))))

    def _find_service(self, name: str) -> ServiceRecord | None:
        return next((record for record in self.list_services() if record.name == name), None)

    def get_service(self, name: str) -> ServiceRecord:
        validate_service_name(name)
        record = self._find_service(name)
        if record is None:
            raise ServiceNotFoundError(f"Service {name} is not managed by crgpu.")
        return record

    def _cost(self, record: ServiceRecord, *, validate: bool = False) -> CostEstimate:
        sidecar = record.auth_mode == AuthMode.SIDECAR
        if validate:
            return pricing.validate_hourly_budget(
                record.preset_id, record.budget, record.max_instances, config=self.config,
                sidecar=sidecar, storage_gb=record.storage_gb,
            )
        return pricing.estimate_cost(
            record.preset_id, max_instances=record.max_instances, storage_gb=record.storage_gb, sidecar=sidecar,
            zonal_redundancy=not record.budget.disable_zonal_redundancy,
        )

    def check_hf_file_access(self, repo_id: str, file_path: str) -> dict[str, Any]:
        """Probe HuggingFace file download permission via fast HEAD request.

        Returns a dict with `state` in {"ok", "need_login", "need_agree", "not_found", "unknown"}.
        """
        repo = (repo_id or "").strip()
        repo_url = f"https://huggingface.co/{repo}" if repo else ""
        if not repo or repo.startswith(("gs://", "http://", "https://")) or "/" not in repo or not file_path:
            return {"state": "ok", "status_code": 200, "repo_url": repo_url, "message": ""}
        url = f"{repo_url}/resolve/main/{file_path}"
        tok = self.get_hf_token()
        headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        try:
            with self._direct_client() as client:
                resp = client.head(url, headers=headers, timeout=12)
        except (httpx.HTTPError, ValueError):
            return {"state": "unknown", "status_code": 0, "repo_url": repo_url, "message": "本地预检超时，将由 Cloud Build 直接拉取"}

        code = resp.status_code
        if code in (200, 301, 302, 307, 308):
            return {"state": "ok", "status_code": code, "repo_url": repo_url, "message": "已验证具备下载权限"}
        if code == 401:
            return {
                "state": "need_login",
                "status_code": 401,
                "repo_url": repo_url,
                "message": f"模型仓库 {repo} 需要 HuggingFace 登录权限（HTTP 401）。请先在 TUI 按 h 或运行 `crgpu hf-login` 配置 Read Token。",
            }
        if code == 403:
            who = self.config.hf_username or "当前 HF 账号"
            err_code = resp.headers.get("x-error-code") or "GatedRepo"
            return {
                "state": "need_agree",
                "status_code": 403,
                "repo_url": repo_url,
                "message": (
                    f"账号 {who} 尚无权限下载 {repo}（HTTP 403 {err_code}）：\n"
                    f"1. 请在浏览器打开 {repo_url} 点击 Agree / Submit 同意模型许可协议；\n"
                    "2. 若使用的是 Fine-grained Token，请勾选「Read access to contents of all public gated repos you can access」（或改用 Classic Read Token）。"
                ),
            }
        if code == 404:
            return {
                "state": "not_found",
                "status_code": 404,
                "repo_url": repo_url,
                "message": f"未在 HuggingFace 找到文件 {repo}/{file_path}（HTTP 404），请检查量化文件名。",
            }
        return {"state": "unknown", "status_code": code, "repo_url": repo_url, "message": f"HTTP {code}"}

    def validate_hf_gguf_header(self, repo_id: str, file_path: str, *, max_bytes: int = 131_072) -> dict[str, Any]:
        """Download only the leading GGUF header via HTTP Range (<=128KB) and validate runnability."""
        repo = (repo_id or "").strip()
        if not repo or repo.startswith(("gs://", "http://", "https://")) or "/" not in repo or not file_path:
            return {"state": "ok", "reason": "", "meta": {}}
        if not file_path.lower().endswith(".gguf"):
            return {"state": "ok", "reason": "", "meta": {}}
        url = f"https://huggingface.co/{repo}/resolve/main/{file_path}"
        tok = self.get_hf_token()
        headers = {"Range": f"bytes=0-{max(4095, max_bytes - 1)}"}
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        try:
            with self._direct_client() as client:
                resp = client.get(url, headers=headers, follow_redirects=True, timeout=15)
        except (httpx.HTTPError, ValueError):
            return {"state": "unknown", "reason": "GGUF 头预检超时，将跳过二进制头校验", "meta": {}}
        if resp.status_code not in (200, 206):
            return {"state": "unknown", "reason": f"Range 预检返回 HTTP {resp.status_code}", "meta": {}}
        meta = parse_gguf_header(resp.content)
        ok, reason = validate_gguf_header(meta, filename=file_path)
        if not ok:
            return {"state": "invalid", "reason": reason, "meta": meta}
        return {"state": "ok", "reason": "", "meta": meta}

    def _preflight_hf_download(self, req: BuildRequest, on_progress: ProgressCallback | None) -> None:
        """Fast preflight before Cloud Build: reject auxiliary/fork-only files, 401/403/404, and invalid GGUF headers."""
        if is_auxiliary_gguf(req.gguf_file):
            raise CrGpuError(
                f"已拦截非独立模型权重 `{req.gguf_file}`（imatrix / draft / mtp / dspark / patch / adapter / engram "
                "不能作为主模型加载，强行部署会直接崩溃）。请改选标准单文件量化权重。"
            )
        fork_reason = is_fork_only_gguf(req.gguf_file)
        if fork_reason:
            raise CrGpuError(f"已拦截不兼容量化 `{req.gguf_file}`：{fork_reason}")

        repo = (req.hf_repo or "").strip()
        if not repo or repo.startswith(("gs://", "http://", "https://")) or "/" not in repo:
            return
        _progress(on_progress, f"正在预检 HuggingFace 下载权限与 GGUF 文件头 ({repo})...")
        check = self.check_hf_file_access(repo, req.gguf_file)
        if check["state"] in ("need_login", "need_agree"):
            raise AuthError(check["message"])
        if check["state"] == "not_found":
            raise CrGpuError(check["message"])
        if check["state"] == "ok":
            hdr = self.validate_hf_gguf_header(repo, req.gguf_file)
            if hdr["state"] == "invalid":
                raise CrGpuError(f"GGUF 文件头校验未通过（已拦截构建）：{hdr['reason']}")

    def build_image(self, req: BuildRequest, *, on_progress: ProgressCallback | None = None) -> BuildResult:
        manifest = render_cloudbuild_yaml(req, self.config)
        image = build_image_uri(req, self.config)
        if req.dry_run:
            return BuildResult("", image, "DRY_RUN", 0, 0, False, dry_run_yaml=manifest)
        self._preflight_hf_download(req, on_progress)
        _progress(on_progress, "Submitting Zstd OCI image build to Cloud Build.")
        started = self._monotonic()
        build = self._gcloud.submit_build(manifest)
        duration = _build_duration(build, self._monotonic() - started)
        status = build.get("status") or "UNKNOWN"
        cleaned = False
        if status == "SUCCESS" and req.cleanup_gcs:
            objects = staging_objects(req, self.config)
            if objects:
                try:
                    cleaned = self._gcloud.cleanup_gcs_objects(objects)
                except CrGpuError:
                    _progress(on_progress, "Cloud Build succeeded, but staging GCS cleanup failed.")
        return BuildResult(
            build.get("id") or "", image, status, duration, duration / 60 * pricing.BUILD_PER_MINUTE,
            cleaned, build.get("logUrl") or "",
        )

    def _render(self, record: ServiceRecord, key: str | None) -> str:
        account = self.config.service_account if record.project_id == self.config.project_id else ""
        return render_cloudrun_service_yaml(record, self.get_preset(record.preset_id), key, service_account=account)

    def _key(self, record: ServiceRecord) -> str | None:
        if record.auth_mode == AuthMode.IAM:
            return None
        if not record.secret_ref:
            raise AuthError("This service has no Keychain API key reference.")
        key = self._keychain.get(record.secret_ref)
        if not key:
            raise AuthError("The service API key is missing from macOS Keychain.")
        return key

    def _describe(self, record: ServiceRecord) -> dict | None:
        return self._gcloud.describe_service(record.name, region=record.region, project=record.project_id)

    def _update_location(self, record: ServiceRecord, description: dict) -> bool:
        url, revision, ready = service_location(description)
        record.url = url or record.url
        record.last_revision = revision or record.last_revision
        record.state = RuntimeState.RUNNING if ready else RuntimeState.UNKNOWN
        return ready

    def _update_storage(self, record: ServiceRecord, warnings: list[str]) -> None:
        try:
            record.storage_gb = self._gcloud.get_image_size_gb(record.image)
        except GcloudError:
            warnings.append("Unable to read image size from Artifact Registry. The storage estimate may be incomplete.")

    def _diagnose_deploy_failure(
        self,
        record: ServiceRecord,
        err: GcloudError,
        *,
        secret: str | None = None,
        is_new_service: bool = False,
    ) -> GcloudError:
        """Enrich Cloud Run deploy/startup errors with quota guidance, orphan cleanup, and container logs."""
        combined = f"{err} {err.stderr or ''}".lower()
        if "quota exceeded for total allowable memory" in combined:
            if is_new_service:
                try:
                    self._gcloud.delete_service(record.name, region=record.region, project=record.project_id)
                except Exception:
                    pass
            active_others = [
                s.name for s in self.list_services()
                if s.name != record.name and s.state != RuntimeState.SLEEPING
            ]
            quota_gi = self.config.regional_memory_quota_gi
            if active_others:
                hint = (
                    f"\n\n诊断提示：当前区域内存配额（{quota_gi} GiB）已被在线服务（{', '.join(active_others)}）占用，"
                    "请先运行 `crgpu sleep` 休眠旧服务后再部署新模型。"
                )
            else:
                hint = (
                    f"\n\n诊断提示：当前区域内存配额（{quota_gi} GiB）尚未释放。"
                    "如果你刚刚休眠/删除过满配额 GPU 服务，Cloud Run 后台回收区域内存配额通常需要 3–5 分钟冷却时间；"
                    "请稍等几分钟后直接重试部署（镜像已保留，无需重新构建）。"
                )
            return GcloudError(f"{err}{hint}", returncode=err.returncode, stderr=err.stderr)

        if not any(tok in combined for tok in ("startup probe", "failed to start", "healthcheckcontainererror", "terminated", "container")):
            return err
        fetch_logs = getattr(self._gcloud, "recent_service_logs", None)
        if not callable(fetch_logs):
            return err
        try:
            raw_lines = fetch_logs(record.name, region=record.region, project=record.project_id, limit=25)
        except Exception:
            return err
        if not raw_lines:
            return err

        cleaned: list[str] = []
        for line in raw_lines:
            text = redact_secret(str(line).strip(), secret or "")
            if not text or "Starting new instance. Reason:" in text:
                continue
            cleaned.append(text)
        tail = cleaned[-8:]
        if not tail:
            return err

        joined = "\n".join(tail).lower()
        hint = ""
        if any(tok in joined for tok in ("signal 11", "sigsegv", "segmentation fault")):
            hint = "诊断提示：容器收到 signal 11 (SIGSEGV) 崩溃，常见原因为 GGUF 权重残缺/投机草稿头(draft/mtp)/格式不兼容或 llama.cpp 暂不支持该架构。"
        elif any(tok in joined for tok in ("signal 9", "sigkill", "out of memory", "cuda error: out of memory", "oom")):
            hint = "诊断提示：容器触发 OOM (signal 9 / 显存或内存不足)，请降低量化档位、缩小上下文长度或升级更大显存 GPU。"
        elif any(tok in joined for tok in ("unknown model architecture", "unknown tensor type", "failed to load model", "invalid gguf")):
            hint = "诊断提示：官方 llama.cpp 镜像不支持该模型架构或定制量化格式（如 NariQ / PTQ1_0 需对应 fork）。"

        log_block = "\n  ".join(tail)
        extra = f"\n\n最近容器日志 ({record.name}):\n  {log_block}"
        if hint:
            extra += f"\n{hint}"
        return GcloudError(f"{err}{extra}", returncode=err.returncode, stderr=err.stderr)

    def deploy(self, req: DeployRequest, *, on_progress: ProgressCallback | None = None) -> DeployResult:
        validate_service_name(req.name)
        runner, auth_mode = RunnerType(req.runner), AuthMode(req.auth_mode)
        warnings = []
        if auth_mode == AuthMode.BEARER and runner_api_key_env(runner) is None:
            auth_mode = AuthMode.SIDECAR
            warnings.append(f"{runner.value} uses the Bearer authentication sidecar.")
        pricing.validate_hourly_budget(
            req.preset_id, req.budget, req.max_instances, config=self.config, sidecar=auth_mode == AuthMode.SIDECAR,
        )
        if not 1 <= req.port <= 65535 or min(req.ctx_size, req.n_parallel, req.concurrency, req.timeout_seconds) < 1:
            raise CrGpuError("Use a valid port and positive context, parallelism, concurrency and timeout values.")
        image = resolve_image_uri(req.image, self.config)
        record = ServiceRecord(
            name=req.name, image=image, preset_id=req.preset_id, runner=runner, auth_mode=auth_mode,
            secret_ref="" if auth_mode == AuthMode.IAM else service_key_ref(req.name),
            model_alias=req.model_alias or req.name, region=self.config.region, project_id=self.config.project_id,
            budget=req.budget, max_instances=req.max_instances, ctx_size=req.ctx_size, n_parallel=req.n_parallel,
            reasoning_effort=req.reasoning_effort, model_path=req.model_path, mmproj_path=req.mmproj_path,
            port=req.port, concurrency=req.concurrency, timeout_seconds=req.timeout_seconds,
            extra_env=dict(req.extra_env),
        )
        service_to_dict(record)
        preview = self._render(record, REDACTED if record.secret_ref else None)
        if req.dry_run:
            return DeployResult(record, self._cost(record), False, dry_run_yaml=preview, warnings=warnings)

        with self._store.service_lock(record.name):
            previous = self._find_service(record.name)
            if previous is not None and (previous.project_id, previous.region) != (record.project_id, record.region):
                raise CrGpuError("This name already tracks a service in a different Cloud Run project or region.")
            now = self._timestamp()
            record.created_at = previous.created_at if previous and previous.created_at else now
            record.updated_at = now
            record.last_woken_at = previous.last_woken_at if previous and previous.state != RuntimeState.SLEEPING else now
            record.last_woken_at = record.last_woken_at or now
            if previous is not None:
                record.new_api_channel_id = previous.new_api_channel_id
                record.last_slept_at = previous.last_slept_at
                if previous.image == record.image:
                    record.storage_gb = previous.storage_gb

            key = None
            if record.secret_ref:
                if previous and previous.secret_ref:
                    record.secret_ref = previous.secret_ref
                existing_key = self._keychain.get(record.secret_ref) if req.reuse_existing_key else None
                key = existing_key or generate_api_key()
                service_to_dict(record, secret=key)
                if existing_key is None:
                    self._keychain.set(record.secret_ref, key)
            _progress(on_progress, f"Deploying {record.name} to Cloud Run.")
            try:
                replaced = self._gcloud.replace_service(record, self._render(record, key))
            except GcloudError as exc:
                raise self._diagnose_deploy_failure(record, exc, secret=key, is_new_service=previous is None) from None
            self._update_location(record, replaced)
            record.updated_at = self._timestamp()
            self._store.upsert(record, secret=key)
            self._update_storage(record, warnings)
            self._store.upsert(record, secret=key)

            use_gateway = bool(req.register_new_api)
            registered = False
            if use_gateway and key:
                _progress(on_progress, "Registering the service with configured gateway adapter.")
                try:
                    record.new_api_channel_id = self._new_api.upsert_channel(record, key)
                except CrGpuError:
                    warnings.append("Unable to register the service with configured gateway adapter.")
                else:
                    self._store.upsert(record, secret=key)
                    registered = True
            elif req.register_new_api:
                warnings.append("Gateway registration requires a Bearer or Sidecar API key.")

            use_resman = req.sync_resman and bool(self.config.resman_project_dir.strip())
            synced = use_resman and self._resman.sync_new_api()
            if use_resman and not synced:
                warnings.append("Configured inventory sync command failed.")

            if req.run_hooks and self.config.post_deploy_hook.strip():
                _progress(on_progress, "Running post_deploy_hook.")
                if not self._hooks.run(self.config.post_deploy_hook, event="deploy", record=record):
                    warnings.append("post_deploy_hook exited with a non-zero status.")
            return DeployResult(record, self._cost(record), True, registered, synced, warnings=warnings)

    def adopt(
        self, name: str, *, preset_id: str, max_hourly_usd: float, secret_ref: str,
        model_alias: str = "", new_api_channel_id: int | None = None,
    ) -> ServiceRecord:
        validate_service_name(name)
        preset = self.get_preset(preset_id)
        if secret_ref:
            keychain_account(secret_ref)
        if new_api_channel_id is not None and (type(new_api_channel_id) is not int or new_api_channel_id < 1):
            raise CrGpuError("Expected a positive New API channel ID.")
        with self._store.service_lock(name):
            config = self.config
            old = self._find_service(name)
            if old and (old.project_id, old.region) != (config.project_id, config.region):
                raise CrGpuError("This name already tracks a service in a different Cloud Run project or region.")
            description = self._gcloud.describe_service(name, region=config.region, project=config.project_id)
            if description is None:
                raise ServiceNotFoundError(f"Cloud Run service {name} was not found in {config.region}.")
            record, deployed_key = _adopt_record(
                description, name=name, preset=preset, config=config, secret_ref=secret_ref,
                model_alias=model_alias, max_hourly_usd=max_hourly_usd,
            )
            self._cost(record, validate=True)
            key = self._key(record)
            if deployed_key and key and not hmac.compare_digest(deployed_key.encode(), key.encode()):
                raise AuthError("The saved Keychain API key does not match the running service.")
            now = self._timestamp()
            record.created_at = (old.created_at if old else "") or now
            record.updated_at = now
            record.last_woken_at = (old.last_woken_at if old and old.state != RuntimeState.SLEEPING else None) or now
            record.last_slept_at = old.last_slept_at if old else None
            record.new_api_channel_id = new_api_channel_id if new_api_channel_id is not None else (old.new_api_channel_id if old else None)
            self._update_location(record, description)
            self._update_storage(record, [])
            self._store.upsert(record, secret=key)
            return record

    def _direct_client(self) -> httpx.Client:
        if self.config.proxy_url:
            return self._http_client_factory(proxy=self.config.proxy_url, trust_env=False, follow_redirects=False)
        return self._http_client_factory(follow_redirects=False)

    def _headers(self, record: ServiceRecord) -> dict[str, str]:
        key = self._gcloud.identity_token(project=record.project_id) if record.auth_mode == AuthMode.IAM else self._key(record)
        return {"Authorization": f"Bearer {key}"}

    def wake(
        self, name: str, *, timeout_seconds: int = 180, on_progress: ProgressCallback | None = None,
    ) -> WakeResult:
        if timeout_seconds <= 0:
            raise CrGpuError("Wake timeout must be positive.")
        started = self._monotonic()
        warnings = []
        with self._store.service_lock(name):
            record = self.get_service(name)
            cost = self._cost(record, validate=True)
            remote = None if record.state == RuntimeState.SLEEPING else self._describe(record)
            redeployed = remote is None
            if redeployed:
                _progress(on_progress, f"Recreating {name} from its retained image.")
                key = self._key(record)
                session_started = self._timestamp()
                try:
                    remote = self._gcloud.replace_service(record, self._render(record, key))
                except GcloudError as exc:
                    raise self._diagnose_deploy_failure(record, exc, secret=key) from None
                record.last_woken_at = session_started
                record.last_revision = ""
            self._update_location(record, remote)
            # Persist the session before polling so a timeout or Ctrl-C is still guarded.
            record.last_woken_at = record.last_woken_at or self._timestamp()
            record.updated_at = self._timestamp()
            self._store.upsert(record)
        code = 0
        if record.url:
            _progress(on_progress, f"Waiting for {name} /health.")
            headers = self._headers(record) if record.auth_mode == AuthMode.IAM else {}
            try:
                code = self._wait_for_health(record.url, headers, timeout_seconds)
            except KeyboardInterrupt:
                warnings.append("Health polling was cancelled. The Cloud Run service remains managed.")
        else:
            warnings.append("Cloud Run returned no service URL for health polling.")
        if code == 200:
            with self._store.service_lock(name):
                current = self.get_service(name)
                if current.state == RuntimeState.SLEEPING or (
                    current.last_woken_at, current.last_revision
                ) != (record.last_woken_at, record.last_revision):
                    code = 0
                    warnings.append("The managed service changed during health polling.")
                else:
                    current.state = RuntimeState.RUNNING
                    current.updated_at = self._timestamp()
                    self._store.upsert(current)
                    self._enable_channel(current, redeployed, warnings)
                    if self.config.post_wake_hook.strip():
                        if not self._hooks.run(self.config.post_wake_hook, event="wake", record=current):
                            warnings.append("post_wake_hook exited with a non-zero status.")
        elif not warnings:
            warnings.append(f"Cloud Run health check did not become ready (last HTTP status: {code or 'unavailable'}).")
        return WakeResult(
            name, record.url, code == 200, redeployed, self._monotonic() - started, code,
            cost.max_total_usd_per_hour, record.budget.max_hourly_usd, warnings,
        )

    def _enable_channel(self, record: ServiceRecord, redeployed: bool, warnings: list[str]) -> None:
        if not record.new_api_channel_id or record.auth_mode == AuthMode.IAM:
            return
        try:
            if redeployed:
                channel_id = self._new_api.upsert_channel(record, self._key(record))
                if channel_id != record.new_api_channel_id:
                    record.new_api_channel_id = channel_id
                    self._store.upsert(record)
            else:
                self._new_api.set_channel_enabled(record.new_api_channel_id, True)
        except CrGpuError:
            warnings.append("Unable to enable the local-new-api channel.")

    def _wait_for_health(self, url: str, headers: dict[str, str], timeout_seconds: int) -> int:
        deadline = self._monotonic() + timeout_seconds
        code = 0
        with self._direct_client() as client:
            while (remaining := deadline - self._monotonic()) > 0:
                try:
                    code = client.get(f"{url.rstrip('/')}/health", headers=headers, timeout=min(10, remaining)).status_code
                except httpx.RequestError:
                    pass
                if code in {200, 401, 403}:
                    break
                remaining = deadline - self._monotonic()
                if remaining > 0:
                    self._poll_wait(min(2, remaining))
        return code

    def sleep(
        self, name: str, *, disable_new_api_channel: bool = False, on_progress: ProgressCallback | None = None,
    ) -> SleepResult:
        with self._store.service_lock(name):
            return self._sleep(self.get_service(name), disable_new_api_channel, on_progress)

    def _sleep(self, record: ServiceRecord, disable_channel: bool, progress: ProgressCallback | None) -> SleepResult:
        deleted = False
        # The delete is idempotent, including when someone already deleted the service in the console.
        if record.state != RuntimeState.SLEEPING:
            _progress(progress, f"Deleting Cloud Run service {record.name}.")
            deleted = self._gcloud.delete_service(record.name, region=record.region, project=record.project_id)
            record.state = RuntimeState.SLEEPING
            record.last_slept_at = record.updated_at = self._timestamp()
            self._store.upsert(record)
        channel_disabled = False
        if disable_channel and record.new_api_channel_id:
            try:
                self._new_api.set_channel_enabled(record.new_api_channel_id, False)
                channel_disabled = True
            except CrGpuError:
                _progress(progress, "Unable to disable the configured gateway channel.")
        if deleted and self.config.post_sleep_hook.strip():
            self._hooks.run(self.config.post_sleep_hook, event="sleep", record=record)
        saved = self._cost(record).max_total_usd_per_hour / 4 if deleted else 0.0
        return SleepResult(record.name, deleted, deleted, record.image, channel_disabled, saved)

    def _live(self, record: ServiceRecord, refresh: bool) -> tuple[RuntimeState, bool, str, list[str]]:
        if not refresh or record.state == RuntimeState.SLEEPING:
            return record.state, record.state == RuntimeState.RUNNING, record.url, []
        try:
            remote = self._describe(record)
            if remote is None:
                return RuntimeState.SLEEPING, False, "", ["Cloud Run service was not found."]
            url, _, ready = service_location(remote)
        except GcloudError:
            return RuntimeState.UNKNOWN, False, record.url, ["Unable to refresh the Cloud Run service state."]
        return RuntimeState.RUNNING if ready else RuntimeState.UNKNOWN, ready, url or record.url, []

    def status(self, name: str | None = None, *, refresh_live: bool = True) -> list[ServiceStatus]:
        records = self.list_services() if name is None else [self.get_service(name)]
        now = self._clock()
        statuses = []
        for record in records:
            state, ready, url, warnings = self._live(record, refresh_live)
            cost = self._cost(record)
            tick = pricing.evaluate_guard_tick(record, cost, state, now)
            statuses.append(ServiceStatus(record, state, ready, url, cost, tick.uptime_seconds, tick.accrued_usd, tick.ratio, warnings))
        return statuses

    def guard_once(
        self, name: str | None = None, *, now_ts: float | None = None, on_progress: ProgressCallback | None = None,
    ) -> list[GuardTickResult]:
        names = [name] if name is not None else [record.name for record in self.list_services()]
        now = self._clock() if now_ts is None else now_ts
        results = []
        for name in names:
            with self._store.service_lock(name):
                record = self.get_service(name)
                state, _, _, warnings = self._live(record, refresh=True)
                tick = pricing.evaluate_guard_tick(record, self._cost(record), state, now)
                if tick.action in {"slept_budget", "slept_idle"}:
                    try:
                        self._sleep(record, True, on_progress)
                    except GcloudError:
                        tick.action = "sleep_failed"
                        tick.message += " Cloud Run deletion failed. The next guard tick will retry."
                    else:
                        tick.state = RuntimeState.SLEEPING
                if warnings:
                    tick.message += " " + " ".join(warnings)
                if tick.action not in {"ok", "skipped"}:
                    _progress(on_progress, f"{name}: {tick.message}")
                results.append(tick)
        return results

    def _gateway_headers(self) -> dict[str, str]:
        token = self._keychain.get(GATEWAY_TOKEN_REF)
        path = self.config.new_api_gateway_env
        if not token and path and Path(path).expanduser().is_file():
            token = read_gateway_token(path)
        if not token:
            raise AuthError("The local-new-api agent token is missing from macOS Keychain and no gateway token file was found.")
        return {"Authorization": f"Bearer {token}"}

    def test_service(
        self, name: str, *, prompt: str = "只回复 OK 两个字母。", max_tokens: int = 64, via_new_api: bool = False,
    ) -> TestResult:
        record = self.get_service(name)
        result = TestResult(name, record.url, False, 0, False, False, False, 0)
        if record.state == RuntimeState.SLEEPING or not record.url:
            result.error = "Wake the service before testing its endpoints."
            return result
        if max_tokens <= 0:
            raise CrGpuError("max_tokens must be positive.")

        try:
            headers = self._headers(record)
            with self._direct_client() as client:
                base = record.url.rstrip("/")
                started = self._monotonic()
                health = client.get(f"{base}/health", headers=headers if record.auth_mode == AuthMode.IAM else {}, timeout=30)
                result.health_ms = (self._monotonic() - started) * 1000
                result.health_ok = health.status_code == 200
                if record.auth_mode != AuthMode.IAM:
                    unauth = client.get(f"{base}/v1/models", timeout=30)
                    result.unauth_rejected_401 = unauth.status_code == 401
                if via_new_api:
                    gateway = self.config.new_api_url.rstrip("/")
                    if not gateway:
                        raise CrGpuError("Gateway URL (new_api_url) is not configured in config.toml.")
                    gateway_headers = self._gateway_headers()
                    upstream_key = headers["Authorization"].removeprefix("Bearer ")
                    with self._http_client_factory(trust_env=False, follow_redirects=False) as local:
                        self._test_openai(local, gateway, gateway_headers, record, result, prompt, max_tokens, upstream_key=upstream_key)
                else:
                    self._test_openai(client, base, headers, record, result, prompt, max_tokens)
        except CrGpuError as exc:
            result.error = str(exc)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            result.error = "Unable to complete the endpoint test."

        if not result.error:
            if not result.health_ok:
                result.error = "The /health endpoint did not return HTTP 200."
            elif record.auth_mode != AuthMode.IAM and not result.unauth_rejected_401:
                result.error = "The unauthenticated /v1/models request did not return HTTP 401."
        return result

    def _test_openai(
        self, client: httpx.Client, base: str, headers: dict[str, str], record: ServiceRecord,
        result: TestResult, prompt: str, max_tokens: int, *, upstream_key: str = "",
    ) -> None:
        models = client.get(f"{base}/v1/models", headers=headers, timeout=30)
        result.models_ok = models.status_code == 200
        if not result.models_ok:
            result.error = f"Authenticated /v1/models returned HTTP {models.status_code}."
            return
        started = self._monotonic()
        chat = client.post(
            f"{base}/v1/chat/completions", headers=headers, timeout=record.timeout_seconds,
            json={"model": record.model_alias, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": False},
        )
        elapsed = self._monotonic() - started
        result.chat_latency_ms = elapsed * 1000
        if chat.status_code != 200:
            result.error = f"The chat endpoint returned HTTP {chat.status_code}."
            return
        try:
            data = chat.json()
            reply = data["choices"][0]["message"]["content"]
            if not isinstance(reply, str):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError):
            result.error = "The chat endpoint returned an invalid completion."
            return
        key = headers["Authorization"].removeprefix("Bearer ")
        result.chat_ok = True
        result.reply_preview = redact_secret(redact_secret(reply, key), upstream_key)[:160]
        rate = (data.get("timings") or {}).get("predicted_per_second")
        tokens = (data.get("usage") or {}).get("completion_tokens")
        if isinstance(rate, (int, float)) and math.isfinite(rate) and rate >= 0:
            result.tokens_per_sec = float(rate)
        elif isinstance(tokens, int) and elapsed > 0:
            result.tokens_per_sec = tokens / elapsed

    def format_status_dict(self, statuses: list[ServiceStatus]) -> list[dict[str, Any]]:
        return [
            {
                **service_to_dict(item.record),
                "live_state": item.live_state.value, "live_ready": item.live_ready, "live_url": item.live_url,
                "cost": asdict(item.cost), "uptime_seconds": item.uptime_seconds,
                "accrued_session_usd": item.accrued_session_usd, "budget_ratio": item.budget_ratio,
                "warnings": list(item.warnings),
            }
            for item in statuses
        ]


def _build_duration(build: dict, fallback: float) -> float:
    try:
        start = datetime.fromisoformat(build["startTime"])
        finish = datetime.fromisoformat(build["finishTime"])
        return max(0.0, (finish - start).total_seconds())
    except (KeyError, ValueError, TypeError):
        return max(0.0, fallback)


_LLAMA_RECORD_FIELDS: dict[str, tuple[str, type]] = {
    "LLAMA_ARG_ALIAS": ("model_alias", str), "LLAMA_ARG_CTX_SIZE": ("ctx_size", int),
    "LLAMA_ARG_N_PARALLEL": ("n_parallel", int), "LLAMA_ARG_MODEL": ("model_path", str),
    "LLAMA_ARG_MMPROJ": ("mmproj_path", str),
}


def _parse_resource_limit(value: object, units: dict[str, int]) -> Decimal | None:
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([A-Za-z]*)", str(value))
    if not match or match[2] not in units:
        return None
    return Decimal(match[1]) * units[match[2]]


def _adopt_record(
    remote: dict, *, name: str, preset: GpuPreset, config: GlobalConfig, secret_ref: str,
    model_alias: str, max_hourly_usd: float,
) -> tuple[ServiceRecord, str | None]:
    meta = (remote.get("metadata") or {}).get("annotations") or {}
    template = (remote.get("spec") or {}).get("template") or {}
    annotations = (template.get("metadata") or {}).get("annotations") or {}
    spec = template.get("spec") or {}
    containers = spec.get("containers") or []
    if not containers:
        raise CrGpuError("Cloud Run did not return a container configuration to adopt.")
    ingress = next((container for container in containers if container.get("ports")), containers[0])
    inference = next((container for container in containers if (container.get("resources") or {}).get("limits", {}).get("nvidia.com/gpu")), ingress)
    if not inference.get("image"):
        raise CrGpuError("Cloud Run did not return the inference image to adopt.")

    env = {item["name"]: item.get("value", "") for item in inference.get("env", []) if "name" in item}
    proxy_key = next((item.get("value") for item in ingress.get("env", []) if item.get("name") == PROXY_KEY_ENV), None)
    sidecar = ingress is not inference and any(item.get("name") == PROXY_KEY_ENV for item in ingress.get("env", []))
    if len(containers) != (2 if sidecar else 1):
        raise CrGpuError("This multi-container service does not use the crgpu authentication sidecar layout.")
    runner = _detect_runner(inference["image"], env)
    key_name = runner_api_key_env(runner)
    iam = str(meta.get("run.googleapis.com/invoker-iam-disabled", "")).lower() == "false"
    auth_mode = AuthMode.SIDECAR if sidecar else AuthMode.IAM if iam or not secret_ref else AuthMode.BEARER
    if auth_mode != AuthMode.IAM and (not secret_ref or (auth_mode == AuthMode.BEARER and key_name is None)):
        raise AuthError("Cannot adopt this service's authentication configuration. Verify its runner and Keychain reference.")
    if auth_mode == AuthMode.IAM and str(meta.get("run.googleapis.com/invoker-iam-disabled", "")).lower() == "true":
        raise AuthError("Adopting this public Cloud Run service requires its Keychain API key reference.")

    limits = (inference.get("resources") or {}).get("limits") or {}
    accelerator = (spec.get("nodeSelector") or {}).get("run.googleapis.com/accelerator")
    if accelerator and accelerator != preset.accelerator:
        raise CrGpuError("The Cloud Run accelerator differs from the selected GPU preset.")
    if limits.get("nvidia.com/gpu") is not None and str(limits["nvidia.com/gpu"]) != preset.gpu_count:
        raise CrGpuError("The Cloud Run GPU count differs from the selected GPU preset.")
    cpu = _parse_resource_limit(limits.get("cpu"), {"": 1000, "m": 1})
    if cpu != preset.cpu * 1000:
        raise CrGpuError(f"Cloud Run CPU limit must match the selected preset {preset.id} ({preset.cpu} vCPU).")
    memory = _parse_resource_limit(limits.get("memory"), {
        "": 1, "Ki": 1024, "Mi": 1024**2, "Gi": 1024**3, "Ti": 1024**4,
        "k": 1000, "M": 1000**2, "G": 1000**3, "T": 1000**4,
    })
    if memory != preset.memory_gi * 1024**3:
        raise CrGpuError(f"Cloud Run memory limit must match the selected preset {preset.id} ({preset.memory_gi} GiB).")

    extra_env = {key: value for key, value in env.items() if isinstance(value, str) and safe_env_entry(key, value)}
    fields = {}
    try:
        if runner == RunnerType.LLAMA_CPP:
            for key, (field, convert) in _LLAMA_RECORD_FIELDS.items():
                if extra_env.get(key):
                    fields[field] = convert(extra_env.pop(key))
        elif runner in {RunnerType.VLLM, RunnerType.SGLANG}:
            args = inference.get("args") or []
            for flag, field in (("--model", "model_path"), ("--model-path", "model_path"), ("--served-model-name", "model_alias")):
                if flag in args:
                    fields[field] = args[args.index(flag) + 1]
        fields["model_alias"] = model_alias or fields.get("model_alias") or name
        ports = ingress.get("ports") or [{}]
        scale_limits = [int(value) for value in (
            annotations.get("autoscaling.knative.dev/maxScale"), meta.get("run.googleapis.com/maxScale"),
        ) if value is not None and int(value) > 0]
        if not scale_limits:
            raise CrGpuError("Set a Cloud Run maximum instance count before adopting a service with an hourly cap.")
        record = ServiceRecord(
            name=name, image=inference["image"], preset_id=preset.id, runner=runner, auth_mode=auth_mode,
            secret_ref=secret_ref if auth_mode != AuthMode.IAM else "", project_id=config.project_id, region=config.region,
            budget=HourlyBudgetPolicy(
                max_hourly_usd, disable_zonal_redundancy=str(annotations.get("run.googleapis.com/gpu-zonal-redundancy-disabled", "false")).lower() == "true",
            ),
            max_instances=min(scale_limits), port=int(ports[0].get("containerPort", 8080)),
            concurrency=int(spec.get("containerConcurrency", 4)), timeout_seconds=int(spec.get("timeoutSeconds", 600)),
            extra_env=extra_env, **fields,
        )
    except (IndexError, TypeError, ValueError):
        raise CrGpuError("Cloud Run returned invalid inference configuration values.") from None
    return record, proxy_key if sidecar else env.get(key_name)


def _detect_runner(image: str, env: dict[str, str]) -> RunnerType:
    image = image.lower()
    if "llama.cpp" in image or any(key.startswith("LLAMA_") for key in env):
        return RunnerType.LLAMA_CPP
    if "vllm" in image or any(key.startswith("VLLM_") for key in env):
        return RunnerType.VLLM
    if "sglang" in image or any(key.startswith("SGLANG_") for key in env):
        return RunnerType.SGLANG
    if "ollama" in image or any(key.startswith("OLLAMA_") for key in env):
        return RunnerType.OLLAMA
    return RunnerType.CUSTOM


def create_engine(config_dir: Path | None = None, **kwargs: Any) -> CrGpuEngine:
    return CrGpuEngine(config_dir, **kwargs)
