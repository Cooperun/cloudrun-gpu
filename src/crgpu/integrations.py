"""Local New API channel management and best-effort resman synchronization."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from .contracts import AuthError, CrGpuError, GlobalConfig, ServiceRecord

GATEWAY_TOKEN_REF = "keychain://resman/api/new-api-agent"


def _read_credentials(path: str) -> tuple[str, str]:
    try:
        contents = Path(path).expanduser().read_text(encoding="utf-8")
    except (OSError, ValueError):
        raise AuthError("Unable to read the New API credentials file.") from None
    fields = {}
    for line in contents.splitlines():
        match = re.fullmatch(r"\s*(?:export\s+)?(username|user|admin|管理员|用户名|password|密码)\s*[=:：]\s*(.*?)\s*", line, re.IGNORECASE)
        if match:
            key, value = match.groups()
            fields["password" if key.lower() in {"password", "密码"} else "username"] = value
    if not fields.get("username") or not fields.get("password"):
        raise AuthError("The New API credentials file must contain a username and password.")
    return fields["username"], fields["password"]


def read_gateway_token(path: str) -> str:
    try:
        for line in Path(path).expanduser().read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"\s*(?:export\s+)?(?:PERSONAL_NEWAPI_KEY|NEW_API_KEY|OPENAI_API_KEY)\s*=\s*(.*)", line)
            if match:
                values = shlex.split(match[1], comments=True)
                if len(values) == 1 and values[0]:
                    return values[0]
    except (OSError, ValueError):
        raise AuthError("Unable to read the configured New API gateway token file.") from None
    raise AuthError("The configured New API gateway token file contains no API key.")


class NewApiClient:
    def __init__(self, config: GlobalConfig, client_factory: Callable[..., httpx.Client] | None = None):
        self.config = config
        self._client_factory = client_factory or httpx.Client

    @staticmethod
    def _request(client: httpx.Client, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = client.request(method, path, **kwargs)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise CrGpuError("New API could not be reached.") from None
        if response.status_code >= 400:
            raise CrGpuError(f"New API returned HTTP {response.status_code} during {method} {path}.")
        try:
            payload = response.json()
        except ValueError:
            raise CrGpuError("New API returned an invalid JSON response.") from None
        if not isinstance(payload, dict) or payload.get("success") is False:
            raise CrGpuError(f"New API rejected {method} {path}.")
        return payload.get("data")

    def _login(self, client: httpx.Client) -> None:
        username, password = _read_credentials(self.config.new_api_creds_file)
        data = self._request(client, "POST", "/api/user/login", json={"username": username, "password": password})
        try:
            token, uid = data["access_token"], data["user"]["id"]
            if not isinstance(token, str) or not token or type(uid) is not int or uid < 1:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise AuthError("New API login did not return an access token and user ID.") from None
        client.headers.update({"Authorization": f"Bearer {token}", "New-Api-User": str(uid)})

    def _client(self) -> httpx.Client:
        return self._client_factory(base_url=self.config.new_api_url, timeout=15, trust_env=False)

    def _find_channel(self, client: httpx.Client, record: ServiceRecord) -> dict | None:
        page = 1
        matched_name = None
        matched_url = None
        while True:
            data = self._request(client, "GET", "/api/channel/", params={"p": page, "page_size": 100})
            items = data.get("items") if isinstance(data, dict) else data
            if not isinstance(items, list):
                raise CrGpuError("New API returned an invalid channel list.")
            for channel in items:
                if not isinstance(channel, dict):
                    raise CrGpuError("New API returned an invalid channel entry.")
                if record.new_api_channel_id is not None and channel.get("id") == record.new_api_channel_id:
                    return channel
                if channel.get("name") == record.name:
                    if record.new_api_channel_id is None:
                        return channel
                    matched_name = channel
                url = (channel.get("base_url") or "").rstrip("/").removesuffix("/v1")
                models = (channel.get("models") or "").split(",")
                if url == record.url.rstrip("/") and record.model_alias in models:
                    matched_url = channel
            total = data.get("total") if isinstance(data, dict) else None
            if not items or (isinstance(total, int) and page * 100 >= total) or (total is None and len(items) < 100):
                return matched_name or matched_url
            page += 1

    @staticmethod
    def _channel_id(channel: dict | None) -> int:
        channel_id = channel.get("id") if isinstance(channel, dict) else None
        if type(channel_id) is not int or channel_id < 1:
            raise CrGpuError("New API did not return a valid channel ID.")
        return channel_id

    def _set_status(self, client: httpx.Client, channel_id: int, enabled: bool) -> None:
        status = 1 if enabled else 2
        changed = self._request(client, "POST", f"/api/channel/{channel_id}/status", json={"status": status})
        if changed is False:
            existing = self._request(client, "GET", f"/api/channel/{channel_id}")
            if not isinstance(existing, dict) or existing.get("status") != status:
                raise CrGpuError("New API did not apply the requested channel status.")

    def upsert_channel(self, record: ServiceRecord, api_key: str) -> int:
        if not api_key or not record.url:
            raise AuthError("A service URL and Bearer key are required for New API registration.")
        with self._client() as client:
            self._login(client)
            existing = self._find_channel(client, record)
            fields = {"type": 1, "key": api_key, "base_url": record.url.rstrip("/"), "models": record.model_alias}
            if existing is None:
                channel = {**fields, "name": record.name, "group": "default", "status": 1, "auto_ban": 0}
                result = self._request(client, "POST", "/api/channel/", json={"mode": "single", "channel": channel})
                if isinstance(result, dict) and type(result.get("id")) is int:
                    return self._channel_id(result)
                return self._channel_id(self._find_channel(client, record))
            channel_id = self._channel_id(existing)
            fields.update(id=channel_id, name=existing.get("name") or record.name, group=existing.get("group") or "default")
            self._request(client, "PUT", "/api/channel/", json=fields)
            if existing.get("status") != 1:
                self._set_status(client, channel_id, True)
            return channel_id

    def set_channel_enabled(self, channel_id: int, enabled: bool) -> None:
        if type(channel_id) is not int or channel_id < 1:
            raise CrGpuError("Expected a positive New API channel ID.")
        with self._client() as client:
            self._login(client)
            self._set_status(client, channel_id, enabled)


class HookRunner:
    """Generic lifecycle hook executor (post_deploy / post_wake / post_sleep).

    Passes safe service metadata via `CRGPU_*` environment variables and NEVER
    exposes plaintext API keys in argv or environment.
    """

    def __init__(self, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None):
        self._run = runner or subprocess.run

    def run(self, hook_cmd: str, *, event: str, record: ServiceRecord) -> bool:
        raw = hook_cmd.strip()
        if not raw:
            return False
        try:
            argv = [str(Path(part).expanduser()) if idx == 0 and part.startswith("~") else part for idx, part in enumerate(shlex.split(raw))]
        except ValueError:
            return False
        if not argv:
            return False
        import os

        env = os.environ.copy()
        env.update(
            {
                "CRGPU_EVENT": event,
                "CRGPU_SERVICE_NAME": record.name,
                "CRGPU_SERVICE_URL": record.url,
                "CRGPU_MODEL_ALIAS": record.model_alias,
                "CRGPU_PRESET_ID": record.preset_id,
                "CRGPU_AUTH_MODE": record.auth_mode.value,
                "CRGPU_SECRET_REF": record.secret_ref,
                "CRGPU_MAX_HOURLY": str(record.budget.max_hourly_usd),
            }
        )
        try:
            result = self._run(
                argv,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return result.returncode == 0


class ResmanClient:
    def __init__(self, config: GlobalConfig, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None):
        self.config = config
        self._run = runner or subprocess.run

    def sync_new_api(self) -> bool:
        if not self.config.resman_project_dir.strip():
            return False
        directory = str(Path(self.config.resman_project_dir).expanduser())
        try:
            result = self._run(
                ["uv", "run", "--project", directory, "resman", "collect", "newapi"],
                capture_output=True, text=True, check=False, timeout=60,
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return result.returncode == 0
