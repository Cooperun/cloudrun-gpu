import base64
import subprocess
from unittest.mock import Mock, call

import pytest

from crgpu.auth import REDACTED, Keychain, generate_api_key, redact_secret, runner_api_key_env, service_key_ref
from crgpu.contracts import AuthError, RunnerType


def test_api_key_length_and_redaction():
    key = generate_api_key()
    assert len(base64.urlsafe_b64decode(key + "=")) == 32
    assert generate_api_key() != key
    assert redact_secret(f"Authorization: Bearer {key}; {key}", key) == f"Authorization: Bearer {REDACTED}; {REDACTED}"
    assert redact_secret("untouched", "") == "untouched"


@pytest.mark.parametrize("runner,expected", [("llama.cpp", "LLAMA_API_KEY"), ("vllm", "VLLM_API_KEY"), ("sglang", "SGLANG_API_KEY"), ("ollama", None), ("custom", None)])
def test_native_runner_key_env(runner, expected):
    assert runner_api_key_env(RunnerType(runner)) == expected


def test_keychain_crgpu_default_and_legacy_resman_namespace_through_stdin():
    fake_key = "fake-key-for-testing"
    run = Mock(side_effect=[subprocess.CompletedProcess([], 0, fake_key + "\n", ""), subprocess.CompletedProcess([], 0, "", "")])
    keychain = Keychain(run)
    # Backward-compatible read of legacy resman namespace
    assert keychain.get("keychain://resman/api/crgpu-legacy-demo") == fake_key
    assert run.call_args.args[0] == ["/usr/bin/security", "find-generic-password", "-s", "resman.api", "-a", "crgpu-legacy-demo", "-w"]
    # New vendor-neutral default namespace: keychain://crgpu/api/crgpu-<name>
    assert service_key_ref("example") == "keychain://crgpu/api/crgpu-example"
    keychain.set(service_key_ref("example"), fake_key)
    args, options = run.call_args
    assert args[0] == ["/usr/bin/security", "-i"]
    assert options["input"].strip() == f"add-generic-password -U -s crgpu.api -a crgpu-example -X {fake_key.encode().hex()}"


def test_keychain_missing_item_and_sanitized_failures():
    fake_key = "fake-key-for-testing"
    missing = subprocess.CompletedProcess([], 44, "", "missing")
    run = Mock(side_effect=[missing, missing, subprocess.CompletedProcess([], 51, "", fake_key)])
    keychain = Keychain(run)
    ref = service_key_ref("example")
    assert keychain.get(ref) is None
    with pytest.raises(AuthError) as err:
        keychain.set(ref, fake_key)
    assert fake_key not in str(err.value)
    with pytest.raises(AuthError, match="Keychain reference"):
        keychain.get("keychain://resman/api/bad key-with space\n")
    assert run.call_count == 3


def test_keychain_get_falls_back_to_legacy_service_without_account():
    run = Mock(side_effect=[
        subprocess.CompletedProcess([], 44, "", "missing"),
        subprocess.CompletedProcess([], 0, "fake-legacy-key\n", ""),
    ])
    assert Keychain(run).get("keychain://resman/api/crgpu-legacy-demo") == "fake-legacy-key"
    assert run.call_args_list == [
        call(["/usr/bin/security", "find-generic-password", "-s", "resman.api", "-a", "crgpu-legacy-demo", "-w"],
             input=None, text=True, capture_output=True, timeout=30, check=False),
        call(["/usr/bin/security", "find-generic-password", "-s", "resman/api/crgpu-legacy-demo", "-w"],
             input=None, text=True, capture_output=True, timeout=30, check=False),
    ]


def test_keychain_read_permission_failure_does_not_try_legacy_service():
    run = Mock(return_value=subprocess.CompletedProcess([], 51, "", "unexpected sensitive output"))
    with pytest.raises(AuthError, match="Unable to read") as err:
        Keychain(run).get(service_key_ref("example"))
    assert "sensitive output" not in str(err.value)
    assert run.call_count == 1
