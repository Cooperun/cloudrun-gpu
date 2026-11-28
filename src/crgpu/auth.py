"""Keychain storage compatible with the resman API credential namespace."""

from __future__ import annotations

import base64
import re
import secrets
import subprocess
from collections.abc import Callable

from .contracts import AuthError, RunnerType

_REF_PREFIX = "keychain://resman/api/"
_ENCODED_PREFIX = "resman:utf8:b64:"
REDACTED = "<REDACTED_FROM_KEYCHAIN>"


def keychain_account(ref: str) -> str:
    match = re.fullmatch(r"keychain://resman/api/([a-zA-Z0-9][a-zA-Z0-9_.@-]{0,127})", ref)
    if not match:
        raise AuthError("Expected a Keychain reference in the form keychain://resman/api/<service-key>.")
    return match[1]


def service_key_ref(name: str) -> str:
    ref = f"{_REF_PREFIX}crgpu-{name}"
    keychain_account(ref)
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
        account = keychain_account(ref)
        result = self._call(["find-generic-password", "-s", "resman.api", "-a", account, "-w"])
        if result.returncode == 44:
            result = self._call(["find-generic-password", "-s", f"resman/api/{account}", "-w"])
        if result.returncode == 44:
            return None
        if result.returncode:
            raise AuthError("Unable to read the API key from macOS Keychain.")
        value = result.stdout.removesuffix("\n")
        if value.startswith(_ENCODED_PREFIX):
            try:
                value = base64.b64decode(value[len(_ENCODED_PREFIX):], validate=True).decode()
            except ValueError:
                raise AuthError("Invalid API key encoding in macOS Keychain.") from None
        if not value:
            raise AuthError("The API key stored in macOS Keychain is empty.")
        return value

    def set(self, ref: str, secret: str) -> None:
        account = keychain_account(ref)
        if not secret:
            raise AuthError("The API key must be nonempty.")
        value = secret
        if not secret.isascii() or not secret.isprintable() or secret.startswith(_ENCODED_PREFIX):
            value = _ENCODED_PREFIX + base64.b64encode(secret.encode()).decode()
        # The interactive command reads hex from stdin, keeping credentials out of argv.
        command = f"add-generic-password -U -s resman.api -a {account} -X {value.encode().hex()}\n"
        if len(command) >= 4096:
            raise AuthError("The API key exceeds the macOS Keychain command limit.")
        if self._call(["-i"], command=command).returncode:
            raise AuthError("Unable to write the API key to macOS Keychain.")
