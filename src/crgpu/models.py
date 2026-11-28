"""Serialization and atomic on-disk state for the engine."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path
from urllib.parse import urlsplit

from .auth import keychain_account
from .contracts import AuthMode, CrGpuError, GlobalConfig, HourlyBudgetPolicy, RunnerType, RuntimeState, ServiceRecord

_SENSITIVE_ENV = re.compile(
    r"(?:^|_)(?:PASS(?:WORD|WD|PHRASE)?|PWD|AUTH(?:ORIZATION)?|TOKEN|SECRET|CREDENTIALS?|API_?KEY|"
    r"ACCESS_?KEY|PRIVATE_?KEY|KEY)(?:_|$)", re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(?:\b(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{12,}|AIza[A-Za-z0-9_-]{30,})\b|"
    r"\bBearer\s+\S+|-----BEGIN [^-]*PRIVATE KEY-----|[a-z][a-z0-9+.-]*://[^/\s]*:[^/\s]*@)"
)


def validate_service_name(name: str) -> None:
    if not re.fullmatch(r"[a-z](?:[a-z0-9-]{0,47}[a-z0-9])?", name):
        raise CrGpuError("A Cloud Run service name must start with a lowercase letter, contain only lowercase letters, digits and hyphens, and be at most 49 characters.")


def safe_env_entry(name: str, value: str) -> bool:
    return not (
        _SENSITIVE_ENV.search(name) or _SECRET_VALUE.search(value)
        or name.upper().endswith(("APIKEY", "PASSWORD", "ACCESSTOKEN", "CLIENTSECRET"))
    )


def service_to_dict(record: ServiceRecord, *, secret: str | None = None) -> dict:
    validate_service_name(record.name)
    if record.secret_ref:
        keychain_account(record.secret_ref)
    if record.url:
        url = urlsplit(record.url)
        if url.username is not None or url.query or url.fragment:
            raise CrGpuError("Service URLs must omit credentials, query strings and fragments.")
    for name, value in record.extra_env.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise CrGpuError("Service environment names and values must be strings.")
        if not safe_env_entry(name, value):
            raise CrGpuError("Service environment contains credentials. Store API keys in Keychain.")
    result = asdict(record)
    result.update(runner=record.runner.value, auth_mode=record.auth_mode.value, state=record.state.value)
    for name, value in result.items():
        if name != "secret_ref" and isinstance(value, str) and _SECRET_VALUE.search(value):
            raise CrGpuError("Service record contains credentials. Store API keys in Keychain.")
    if secret and any(secret in value for value in (
        *(value for name, value in result.items() if name != "secret_ref" and isinstance(value, str)),
        *record.extra_env.keys(), *record.extra_env.values(),
    )):
        raise CrGpuError("Service record contains the API key. Store API keys in Keychain.")
    return result


def service_from_dict(data: dict) -> ServiceRecord:
    values = {field.name: data[field.name] for field in fields(ServiceRecord) if field.name in data}
    values["runner"] = RunnerType(values["runner"])
    values["auth_mode"] = AuthMode(values["auth_mode"])
    values["state"] = RuntimeState(values.get("state", RuntimeState.SLEEPING))
    if "budget" in values:
        budget = values["budget"]
        budget = HourlyBudgetPolicy(**{
            field.name: budget[field.name] for field in fields(HourlyBudgetPolicy) if field.name in budget
        })
        if type(budget.max_hourly_usd) not in (int, float) or not math.isfinite(budget.max_hourly_usd) or budget.max_hourly_usd <= 0:
            raise CrGpuError("Invalid stored hourly budget.")
        values["budget"] = budget
    record = ServiceRecord(**values)
    service_to_dict(record)
    return record


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(contents)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _toml_value(value: str | int | float | bool) -> str:
    if isinstance(value, str):
        # TOML basic strings use the JSON escapes except for DEL, which TOML also escapes.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return str(value)
    raise CrGpuError("Configuration requires strings and finite numeric values.")


def _validate_config(config: GlobalConfig) -> None:
    defaults = GlobalConfig()
    for name, value in asdict(config).items():
        expected = type(getattr(defaults, name))
        valid = type(value) is expected or (expected is float and type(value) is int)
        if not valid:
            raise CrGpuError(f"Invalid type for config field {name}.")
        if isinstance(value, str) and _SECRET_VALUE.search(value):
            raise CrGpuError("Configuration contains a plaintext credential.")
    if config.regional_memory_quota_gi <= 0:
        raise CrGpuError("regional_memory_quota_gi must be positive.")
    if not math.isfinite(config.default_max_hourly_usd) or config.default_max_hourly_usd <= 0:
        raise CrGpuError("default_max_hourly_usd must be a finite positive number.")
    for url in (config.proxy_url, config.new_api_url):
        if url:
            parts = urlsplit(url)
            if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
                raise CrGpuError("Configuration URLs must omit credentials, query strings and fragments.")


class LocalStore:
    def __init__(self, config_dir: Path | None = None):
        self.directory = Path(config_dir).expanduser() if config_dir is not None else Path.home() / ".config" / "crgpu"
        self.config_path = self.directory / "config.toml"
        self.services_path = self.directory / "services.json"

    def load_config(self) -> GlobalConfig:
        try:
            with self.config_path.open("rb") as stream:
                data = tomllib.load(stream)
        except FileNotFoundError:
            return GlobalConfig()
        except (OSError, ValueError):
            raise CrGpuError("Unable to read config.toml as TOML.") from None
        config = GlobalConfig(**{field.name: data[field.name] for field in fields(GlobalConfig) if field.name in data})
        _validate_config(config)
        return config

    def save_config(self, config: GlobalConfig) -> Path:
        _validate_config(config)
        toml = "".join(f"{field} = {_toml_value(value)}\n" for field, value in asdict(config).items())
        try:
            _atomic_write(self.config_path, toml)
        except (OSError, ValueError):
            raise CrGpuError("Unable to write config.toml.") from None
        return self.config_path

    def list_services(self) -> list[ServiceRecord]:
        try:
            raw = json.loads(self.services_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw = raw.get("services", raw)
            records = raw.values() if isinstance(raw, dict) else raw
            return sorted((service_from_dict(data) for data in records), key=lambda record: record.name)
        except FileNotFoundError:
            return []
        except (OSError, TypeError, ValueError, KeyError, AttributeError, CrGpuError):
            raise CrGpuError("Unable to read valid service records from services.json.") from None

    @contextmanager
    def _lock(self, filename: str) -> Iterator[None]:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.directory / filename).open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def service_lock(self, name: str):
        validate_service_name(name)
        return self._lock(f".service-{name}.lock")

    def upsert(self, record: ServiceRecord, *, secret: str | None = None) -> None:
        data = service_to_dict(record, secret=secret)
        try:
            with self._lock(".services.lock"):
                records = {item.name: service_to_dict(item) for item in self.list_services()}
                records[record.name] = data
                content = json.dumps(list(records.values()), ensure_ascii=False, indent=2, allow_nan=False)
                _atomic_write(self.services_path, content + "\n")
        except (OSError, ValueError):
            raise CrGpuError("Unable to write services.json.") from None
