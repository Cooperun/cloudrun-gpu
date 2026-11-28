"""Automated tests for the arrow-key interactive TUI wizard and AR image discovery."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parent))
from test_cli import FakeEngine  # noqa: E402

from crgpu import cli, wizard
from crgpu.contracts import GlobalConfig, RuntimeState
from crgpu.engine import CrGpuEngine
from crgpu.gcloud import Gcloud


class ScriptedDriver:
    """Deterministic PromptDriver double for testing arrow-key wizard flows."""

    def __init__(self, answers: list[Any]):
        self._answers = list(answers)
        self.select_calls: list[tuple[str, list[wizard.ChoiceOption]]] = []
        self.text_calls: list[str] = []
        self.confirm_calls: list[str] = []

    def _next(self) -> Any:
        if not self._answers:
            raise AssertionError("ScriptedDriver ran out of scripted answers.")
        return self._answers.pop(0)

    def select(self, message: str, choices: list[wizard.ChoiceOption]) -> Any:
        self.select_calls.append((message, list(choices)))
        return self._next()

    def text(self, message: str, *, default: str = "") -> str | None:
        self.text_calls.append(message)
        ans = self._next()
        return default if ans == "__DEFAULT__" else ans

    def confirm(self, message: str, *, default: bool = False) -> bool | None:
        self.confirm_calls.append(message)
        return self._next()


@pytest.fixture
def wizard_env():
    engine = FakeEngine()
    engine.adopt(
        "demo-qwen",
        preset_id="rtx6000-48g",
        max_hourly_usd=2.0,
        secret_ref="keychain://resman/api/crgpu-demo-qwen",
        model_alias="demo-qwen",
        new_api_channel_id=5,
    )
    cli.set_engine_factory(lambda: engine)
    yield engine
    cli.set_engine_factory(None)
    wizard.set_prompt_driver(None)


def test_gpu_picker_disables_over_budget_and_over_quota_cards_and_allows_budget_adjust(wizard_env):
    # First pick budget $1.20/h -> rtx6000-48g ($1.59/h) and rtx6000-96g ($3.19/h) must be disabled.
    # Then choose __CHANGE_BUDGET__ -> pick $2.00/h -> rtx6000-48g unlocks while rtx6000-96g stays disabled.
    driver = ScriptedDriver([
        wizard._SENTINEL_CHANGE_BUDGET,
        2.0,
        "rtx6000-48g",
    ])
    result = wizard.pick_gpu_with_budget(wizard_env, driver, max_hourly_usd=1.2)
    assert result == ("rtx6000-48g", 2.0, False)

    # Verify first render disabled both RTX 6000 presets under $1.20/h
    _, first_choices = driver.select_calls[0]
    by_val_1 = {c.value: c for c in first_choices}
    assert by_val_1["l4-24g"].disabled is None
    assert by_val_1["rtx6000-48g"].disabled is not None and "超出" in by_val_1["rtx6000-48g"].disabled
    assert by_val_1["rtx6000-96g"].disabled is not None and "超出" in by_val_1["rtx6000-96g"].disabled

    # Verify second render unlocked rtx6000-48g under $2.00/h
    _, second_choices = driver.select_calls[2]
    by_val_2 = {c.value: c for c in second_choices}
    assert by_val_2["l4-24g"].disabled is None
    assert by_val_2["rtx6000-48g"].disabled is None
    assert by_val_2["rtx6000-96g"].disabled is not None


def test_main_menu_interactive_deploy_dry_run_and_presets_and_exit(wizard_env):
    runner = CliRunner()
    driver = ScriptedDriver([
        # 1. Open presets budget explorer
        "presets",
        1.2,
        False,
        # 2. Open deploy wizard
        "deploy",
        {"mode": wizard._SENTINEL_CUSTOM},  # custom image
        "my-model:q6k",
        "llama.cpp",
        "bearer",
        2.0,                # hourly budget
        "rtx6000-48g",      # gpu card
        "wizard-model",     # service name
        "low",              # reasoning effort
        30,                 # auto sleep
        "dry_run",          # dry-run preview
        # 3. Exit main menu
        wizard._SENTINEL_EXIT,
    ])
    wizard.set_prompt_driver(driver)

    # Bare `crgpu` invokes interactive main menu when driver/TTY is active
    res = runner.invoke(cli.app, [])
    assert res.exit_code == 0, res.output
    assert "crgpu · Cloud Run GPU 交互控制台" in res.output
    assert "wizard-model" in res.output
    assert len(wizard_env.deploy_calls) == 1
    assert wizard_env.deploy_calls[0].dry_run is True
    assert wizard_env.deploy_calls[0].preset_id == "rtx6000-48g"
    assert wizard_env.deploy_calls[0].budget.max_hourly_usd == 2.0
    assert wizard_env.deploy_calls[0].reasoning_effort == "low"


def test_bare_crgpu_non_tty_prints_help_without_hanging(wizard_env):
    runner = CliRunner()
    wizard.set_prompt_driver(None)
    res = runner.invoke(cli.app, [])
    assert res.exit_code == 0
    assert "Usage:" in res.output
    assert "menu" in res.output


def test_wake_sleep_test_omit_name_opens_service_picker(wizard_env):
    runner = CliRunner()

    # wake without name -> selects demo-qwen
    wizard.set_prompt_driver(ScriptedDriver(["demo-qwen"]))
    res_wake = runner.invoke(cli.app, ["wake"])
    assert res_wake.exit_code == 0, res_wake.output
    assert wizard_env.wake_calls[-1] == ("demo-qwen", 180)

    # test without name -> selects demo-qwen
    wizard.set_prompt_driver(ScriptedDriver(["demo-qwen"]))
    res_test = runner.invoke(cli.app, ["test"])
    assert res_test.exit_code == 0, res_test.output
    assert wizard_env.test_calls[-1][0] == "demo-qwen"

    # sleep without name -> selects demo-qwen & confirms
    wizard.set_prompt_driver(ScriptedDriver(["demo-qwen"]))
    res_sleep = runner.invoke(cli.app, ["sleep"], input="y\n")
    assert res_sleep.exit_code == 0, res_sleep.output
    assert wizard_env.sleep_calls[-1] == ("demo-qwen", False)

    # Non-interactive JSON mode without name returns structured error
    wizard.set_prompt_driver(None)
    res_err = runner.invoke(cli.app, ["wake", "--json"])
    assert res_err.exit_code != 0
    payload = json.loads(res_err.output)
    assert payload["ok"] is False


def test_menu_command_handles_wake_sleep_status_guard_and_cancel(wizard_env):
    runner = CliRunner()
    driver = ScriptedDriver([
        "status",
        "offline",
        "guard",
        wizard._SENTINEL_ALL,
        "once",
        "sleep",
        "demo-qwen",
        True,
        True,
        None,  # Ctrl+C exits cleanly
    ])
    wizard.set_prompt_driver(driver)
    res = runner.invoke(cli.app, ["menu"])
    assert res.exit_code == 0, res.output
    assert wizard_env.sleep_calls[-1] == ("demo-qwen", True)
    assert wizard_env.get_service("demo-qwen").state == RuntimeState.SLEEPING


def test_gcloud_list_ar_images_handles_oci_index_none_size(tmp_path):
    cfg = GlobalConfig(
        project_id="my-gcp-project",
        region="us-central1",
        ar_repo="crgpu-models",
        gcloud_bin="/usr/bin/gcloud",
    )
    ar_payload = [
        {
            "package": "us-central1-docker.pkg.dev/my-gcp-project/crgpu-models/demo-model",
            "tags": ["q6k"],
            "metadata": {
                "imageSizeBytes": "None",
                "mediaType": "application/vnd.oci.image.index.v1+json",
            },
        },
        {
            "package": "us-central1-docker.pkg.dev/my-gcp-project/crgpu-models/demo-model",
            "tags": [],
            "metadata": {
                "imageSizeBytes": "25000000000",
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
            },
        },
    ]
    run = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(ar_payload), ""))
    gcloud = Gcloud(cfg, run)
    images = gcloud.list_ar_images()
    assert len(images) == 1
    assert images[0]["short_name"] == "demo-model:q6k"
    assert images[0]["size_gb"] == pytest.approx(25.0)

    # Engine combines managed + AR images without failing if remote is offline
    engine = CrGpuEngine(tmp_path, gcloud=gcloud)
    discovered = engine.list_available_images(include_remote=True)
    assert len(discovered) == 1
    assert discovered[0]["short_name"] == "demo-model:q6k"
