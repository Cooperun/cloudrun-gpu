"""OS Keychain credential storage supporting generic `keychain://crgpu/api/<name>` and custom namespaces."""

from __future__ import annotations

import base64
import re
import secrets
import subprocess
from collections.abc import Callable

from .contracts import AuthError, RunnerType

_DEFAULT_NAMESPACE = "crgpu"
_ENCODED_PREFIX = "crgpu:utf8:b64:"
_LEGACY_ENCODED_PREFIX = "resman:utf8:b64:"
HF_TOKEN_REF = "keychain://crgpu/api/hf-token"
REDACTED = "<REDACTED_FROM_KEYCHAIN>"

_REF_RE = re.compile(r"keychain://([a-z][a-z0-9_-]{1,31})/api/([a-zA-Z0-9][a-zA-Z0-9_.@-]{0,127})")


def parse_keychain_ref(ref: str) -> tuple[str, str]:
    """Parse `keychain://<namespace>/api/<account>` into `(namespace, account)`."""
    match = _REF_RE.fullmatch(ref)
    if not match:
        raise AuthError(
            "Expected a Keychain reference in the form keychain://<namespace>/api/<service-key> "
            "(e.g. keychain://crgpu/api/my-model)."
        )
    return match[1], match[2]


def keychain_account(ref: str) -> str:
    _, account = parse_keychain_ref(ref)
    return account


def service_key_ref(name: str, *, namespace: str = _DEFAULT_NAMESPACE) -> str:
    ref = f"keychain://{namespace}/api/crgpu-{name}"
    parse_keychain_ref(ref)
    return ref


def generate_api_key() -> str:
    return secrets.token_urlsafe(32)


def runner_api_key_env(runner: RunnerType) -> str | None:
    return {
        RunnerType.LLAMA_CPP: "LLAMA_API_KEY",
        RunnerType.VLLM: "VLLM_API_KEY",
        RunnerType.SGLANG: "SGLANG_API_KEY",
    }.get(runner)


def redact_secret(text: str, secret: str) -> str:
    return text.replace(secret, REDACTED) if secret else text


class Keychain:
    def __init__(self, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None):
        self._run = runner or subprocess.run

    def _call(self, args: list[str], *, command: str | None = None) -> subprocess.CompletedProcess[str]:
        try:
            return self._run(
                ["/usr/bin/security", *args], input=command, text=True,
                capture_output=True, timeout=30, check=False,
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            raise AuthError("Unable to access macOS Keychain.") from None

    def get(self, ref: str) -> str | None:
        namespace, account = parse_keychain_ref(ref)
        service = f"{namespace}.api"
        result = self._call(["find-generic-password", "-s", service, "-a", account, "-w"])
        if result.returncode == 44:
            result = self._call(["find-generic-password", "-s", f"{namespace}/api/{account}", "-w"])
        if result.returncode == 44:
            return None
        if result.returncode:
            raise AuthError("Unable to read the API key from macOS Keychain.")
        value = result.stdout.removesuffix("\n")
        for prefix in (_ENCODED_PREFIX, _LEGACY_ENCODED_PREFIX):
            if value.startswith(prefix):
                try:
                    value = base64.b64decode(value[len(prefix):], validate=True).decode()
                except ValueError:
                    raise AuthError("Invalid API key encoding in macOS Keychain.") from None
                break
        if not value:
            raise AuthError("The API key stored in macOS Keychain is empty.")
        return value

    def set(self, ref: str, secret: str) -> None:
        namespace, account = parse_keychain_ref(ref)
        if not secret:
            raise AuthError("The API key must be nonempty.")
        prefix = _LEGACY_ENCODED_PREFIX if namespace == "resman" else _ENCODED_PREFIX
        value = secret
        if not secret.isascii() or not secret.isprintable() or secret.startswith((_ENCODED_PREFIX, _LEGACY_ENCODED_PREFIX)):
            value = prefix + base64.b64encode(secret.encode()).decode()
        service = f"{namespace}.api"
        # The interactive command reads hex from stdin, keeping credentials out of argv.
        command = f"add-generic-password -U -s {service} -a {account} -X {value.encode().hex()}\n"
        if len(command) >= 4096:
            raise AuthError("The API key exceeds the macOS Keychain command limit.")
        if self._call(["-i"], command=command).returncode:
            raise AuthError("Unable to write the API key to macOS Keychain.")

    def delete(self, ref: str) -> bool:
        namespace, account = parse_keychain_ref(ref)
        service = f"{namespace}.api"
        result = self._call(["delete-generic-password", "-s", service, "-a", account])
        if result.returncode == 44:
            return False
        if result.returncode:
            raise AuthError("Unable to remove the credential from macOS Keychain.")
        return True
