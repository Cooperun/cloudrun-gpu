"""Automated tests for the 5-step guided wizard, checkbox pickers, and HF catalog integration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parent))
from test_cli import FakeEngine  # noqa: E402

from crgpu import cli, wizard
from crgpu.contracts import GlobalConfig, RuntimeState
from crgpu.engine import CrGpuEngine
from crgpu.gcloud import Gcloud
from crgpu.hf_catalog import CatalogModel, GgufFileInfo, HuggingFaceCatalog, ModelCategory


class ScriptedDriver:
    """Deterministic PromptDriver double supporting select, checkbox, text, confirm."""

    def __init__(self, answers: list[Any]):
        self._answers = list(answers)
        self.select_calls: list[tuple[str, list[wizard.ChoiceOption]]] = []
        self.checkbox_calls: list[tuple[str, list[wizard.ChoiceOption]]] = []
        self.text_calls: list[str] = []
        self.confirm_calls: list[str] = []

    def _next(self) -> Any:
        if not self._answers:
            raise AssertionError("ScriptedDriver ran out of scripted answers.")
        return self._answers.pop(0)

    def select(self, message: str, choices: list[wizard.ChoiceOption]) -> Any:
        self.select_calls.append((message, list(choices)))
        return self._next()

    def checkbox(self, message: str, choices: list[wizard.ChoiceOption]) -> list[Any] | None:
        self.checkbox_calls.append((message, list(choices)))
        return self._next()

    def text(self, message: str, *, default: str = "") -> str | None:
        self.text_calls.append(message)
        ans = self._next()
        return default if ans == "__DEFAULT__" else ans

    def confirm(self, message: str, *, default: bool = False) -> bool | None:
        self.confirm_calls.append(message)
        return self._next()


class FakeCatalog(HuggingFaceCatalog):
    """In-memory HuggingFace catalog double (zero network)."""

    def __init__(self) -> None:
        super().__init__()
        self.demo_model = CatalogModel(
            repo_id="unsloth/Qwen3-14B-GGUF",
            title="Qwen3-14B",
            category=ModelCategory.LIGHTWEIGHT,
            description="14B 均衡模型，L4 24GB 友好",
            downloads=150_000,
            likes=820,
            tags=["gguf", "text-generation"],
            default_gguf="Qwen3-14B-Q6_K.gguf",
            default_mmproj="mmproj-BF16.gguf",
            recommended_gpu="l4-24g",
            is_live=True,
        )
        self.demo_weight = GgufFileInfo(
            path="Qwen3-14B-Q6_K.gguf",
            size_bytes=12_100_000_000,
            size_gb=12.1,
            quant_label="Q6_K",
            is_mmproj=False,
            is_split=False,
            estimated_vram_gb=17.8,
            recommended_gpu="l4-24g",
            storage_usd_per_month=1.16,
        )
        self.demo_mmproj = GgufFileInfo(
            path="mmproj-BF16.gguf",
            size_bytes=900_000_000,
            size_gb=0.9,
            quant_label="mmproj-BF16",
            is_mmproj=True,
            is_split=False,
            estimated_vram_gb=4.6,
            recommended_gpu="l4-24g",
            storage_usd_per_month=0.04,
        )

    def list_by_category(self, category: ModelCategory, *, limit: int = 10, live: bool = True):
        return [self.demo_model], live

    def search_models(self, query: str = "", *, sort: str = "trendingScore", limit: int = 12, category_hint=None):
        if "notfound" in query:
            return []
        return [self.demo_model]

    def inspect_repo_ggufs(self, repo_id: str):
        return [self.demo_weight], [self.demo_mmproj]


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
    fake_cat = FakeCatalog()
    cli.set_engine_factory(lambda: engine)
    wizard.set_catalog_factory(lambda _cfg: fake_cat)
    yield engine, fake_cat
    cli.set_engine_factory(None)
    wizard.set_prompt_driver(None)
    wizard.set_catalog_factory(None)


def test_gpu_picker_disables_over_budget_and_shows_vram_recommendation(wizard_env):
    engine, _ = wizard_env
    driver = ScriptedDriver([
        wizard._SENTINEL_CHANGE_BUDGET,
        2.0,
        "rtx6000-48g",
    ])
    result = wizard.pick_gpu_with_budget(
        engine,
        driver,
        max_hourly_usd=1.2,
        required_vram_gb=28.0,
        recommended_gpu="rtx6000-48g",
    )
    assert result == ("rtx6000-48g", 2.0, False)

    _, first_choices = driver.select_calls[0]
    by_val_1 = {c.value: c for c in first_choices}
    assert by_val_1["l4-24g"].disabled is None
    assert "显存偏紧" in by_val_1["l4-24g"].title
    assert by_val_1["rtx6000-48g"].disabled is not None and "超出" in by_val_1["rtx6000-48g"].disabled
    assert "⭐推荐" in by_val_1["rtx6000-48g"].title

    _, second_choices = driver.select_calls[2]
    by_val_2 = {c.value: c for c in second_choices}
    assert by_val_2["rtx6000-48g"].disabled is None
    assert by_val_2["rtx6000-96g"].disabled is not None


def test_five_step_guided_hf_deploy_with_checkboxes(wizard_env):
    engine, fake_cat = wizard_env
    runner = CliRunner()
    driver = ScriptedDriver([
        # Main menu -> guided deploy
        "deploy",
        # Step 1: pick HF categorized browser -> lightweight -> select demo_model
        {"mode": wizard._SENTINEL_HF_CATALOG},
        ModelCategory.LIGHTWEIGHT,
        fake_cat.demo_model,
        # Step 2: pick quantization file from Rich table
        fake_cat.demo_weight,
        # Step 3: auth mode -> hourly budget -> GPU card
        "bearer",
        1.2,
        "l4-24g",
        # Step 4: checkbox feature toggles -> service name -> reasoning effort -> auto sleep
        ["bundle_mmproj", "register_newapi", "cleanup_gcs"],
        "qwen3-14b",
        "low",
        30,
        # Step 5: dry-run preview (builds dry-run YAML + deploy dry-run YAML)
        "dry_run",
        # Exit main menu
        wizard._SENTINEL_EXIT,
    ])
    wizard.set_prompt_driver(driver)

    res = runner.invoke(cli.app, [])
    assert res.exit_code == 0, res.output
    assert "● 1" in res.output and "● 5" in res.output
    assert "Qwen3-14B-Q6_K.gguf" in res.output
    assert len(driver.checkbox_calls) == 1
    checkbox_vals = [c.value for c in driver.checkbox_calls[0][1]]
    assert "bundle_mmproj" in checkbox_vals
    assert "register_newapi" in checkbox_vals
    assert "cleanup_gcs" in checkbox_vals
    assert len(engine.build_calls) == 1
    assert engine.build_calls[0].mmproj_file == "mmproj-BF16.gguf"
    assert engine.build_calls[0].dry_run is True
    assert len(engine.deploy_calls) == 1
    assert engine.deploy_calls[0].preset_id == "l4-24g"
    assert engine.deploy_calls[0].mmproj_path == "/models/mmproj.gguf"
    assert engine.deploy_calls[0].dry_run is True


def test_main_menu_batch_checkbox_sleep(wizard_env):
    engine, _ = wizard_env
    engine.adopt(
        "demo-l4",
        preset_id="l4-24g",
        max_hourly_usd=1.5,
        secret_ref="keychain://resman/api/crgpu-demo-l4",
    )
    runner = CliRunner()
    driver = ScriptedDriver([
        "sleep",
        ["demo-qwen", "demo-l4"],  # checkbox selects BOTH services!
        True,                      # disable channels
        True,                      # confirm batch sleep
        None,                      # Ctrl+C exit
    ])
    wizard.set_prompt_driver(driver)

    res = runner.invoke(cli.app, ["menu"])
    assert res.exit_code == 0, res.output
    assert ("demo-qwen", True) in engine.sleep_calls
    assert ("demo-l4", True) in engine.sleep_calls
    assert engine.get_service("demo-qwen").state == RuntimeState.SLEEPING
    assert engine.get_service("demo-l4").state == RuntimeState.SLEEPING


def test_bare_crgpu_non_tty_prints_help_without_hanging(wizard_env):
    runner = CliRunner()
    wizard.set_prompt_driver(None)
    res = runner.invoke(cli.app, [])
    assert res.exit_code == 0
    assert "Usage:" in res.output
    assert "catalog" in res.output
    assert "search" in res.output


def test_catalog_and_search_commands_json_and_table(wizard_env):
    runner = CliRunner()
    wizard.set_prompt_driver(None)

    res_cat = runner.invoke(cli.app, ["catalog", "--category", "lightweight", "--json"])
    assert res_cat.exit_code == 0, res_cat.output
    data = json.loads(res_cat.output)
    assert data["category"] == "lightweight"
    assert data["models"][0]["repo_id"] == "unsloth/Qwen3-14B-GGUF"

    res_search = runner.invoke(cli.app, ["search", "qwen3", "--json"])
    assert res_search.exit_code == 0, res_search.output
    sdata = json.loads(res_search.output)
    assert sdata["query"] == "qwen3"
    assert len(sdata["models"]) == 1

    res_empty = runner.invoke(cli.app, ["search", "notfound-xyz"])
    assert res_empty.exit_code == 0
    assert "未在 HuggingFace 找到" in res_empty.output


def test_wake_sleep_test_omit_name_opens_service_picker(wizard_env):
    engine, _ = wizard_env
    runner = CliRunner()

    wizard.set_prompt_driver(ScriptedDriver(["demo-qwen"]))
    res_wake = runner.invoke(cli.app, ["wake"])
    assert res_wake.exit_code == 0, res_wake.output
    assert engine.wake_calls[-1] == ("demo-qwen", 180)

    wizard.set_prompt_driver(ScriptedDriver(["demo-qwen"]))
    res_test = runner.invoke(cli.app, ["test"])
    assert res_test.exit_code == 0, res_test.output
    assert engine.test_calls[-1][0] == "demo-qwen"

    wizard.set_prompt_driver(ScriptedDriver(["demo-qwen"]))
    res_sleep = runner.invoke(cli.app, ["sleep"], input="y\n")
    assert res_sleep.exit_code == 0, res_sleep.output
    assert engine.sleep_calls[-1] == ("demo-qwen", False)

    wizard.set_prompt_driver(None)
    res_err = runner.invoke(cli.app, ["wake", "--json"])
    assert res_err.exit_code != 0
    assert json.loads(res_err.output)["ok"] is False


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

    engine = CrGpuEngine(tmp_path, gcloud=gcloud)
    discovered = engine.list_available_images(include_remote=True)
    assert len(discovered) == 1
    assert discovered[0]["short_name"] == "demo-model:q6k"
