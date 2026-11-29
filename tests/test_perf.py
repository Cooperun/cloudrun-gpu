"""Tests for physics-calibrated GPU performance & VRAM prediction and `crgpu predict`."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from crgpu.cli import app, set_engine_factory
from crgpu.perf import detect_moe_ratio, predict_performance

runner = CliRunner()


def test_calibrated_gemma_4b_matches_real_cloud_run_benchmark():
    # Real measurement in us-central1 on 0.5x RTX Pro 6000 (rtx6000-48g):
    # Gemma-3-4B-IT Q6_K (3.19 GB + 0.85 GB mmproj): 168.4 tok/s decode, 5.2s Zstd cold load
    pred = predict_performance(
        "rtx6000-48g",
        weight_gb=3.19,
        mmproj_gb=0.85,
        ctx_size=32768,
        n_parallel=2,
        model_hint="unsloth/gemma-3-4b-it-GGUF",
    )
    assert pred.vram_fit == "comfortable"
    assert pred.vram_total_gib < 10.0
    assert pred.decode_tok_s_low <= 168.4 <= pred.decode_tok_s_high
    assert 4.0 <= pred.cold_load_sec <= 7.0
    assert pred.is_moe is False


def test_calibrated_qwen_27b_matches_real_cloud_run_benchmark():
    # Real measurement in us-central1 on 0.5x RTX Pro 6000 (rtx6000-48g):
    # Qwen3.8-27B UD-Q6_K_XL (24.83 GB + 0.93 GB mmproj, 65536 ctx):
    # 29.4 tok/s decode, 2,027 tok/s 12K prefill, 26.7s Zstd cold load, 28.0 GiB VRAM
    pred = predict_performance(
        "rtx6000-48g",
        weight_gb=24.83,
        mmproj_gb=0.93,
        ctx_size=65536,
        n_parallel=2,
        model_hint="Qwen3.8-27B-UD-Q6_K_XL",
    )
    assert pred.vram_fit == "comfortable"
    assert 26.5 <= pred.vram_total_gib <= 31.0
    assert pred.decode_tok_s_low <= 29.4 <= pred.decode_tok_s_high
    assert pred.prefill_tok_s_low <= 2027 <= pred.prefill_tok_s_high
    assert 25.0 <= pred.cold_load_sec <= 28.5


def test_moe_detection_accelerates_decode_without_reducing_vram_weights():
    is_moe, ratio = detect_moe_ratio("Qwen3-Coder-30B-A3B-Instruct")
    assert is_moe is True
    assert 0.14 <= ratio <= 0.25

    dense = predict_performance("rtx6000-48g", weight_gb=22.0, ctx_size=65536, model_hint="Qwen3-30B")
    moe = predict_performance("rtx6000-48g", weight_gb=22.0, ctx_size=65536, model_hint="Qwen3-Coder-30B-A3B")
    assert moe.is_moe is True
    assert moe.vram_weights_gib == dense.vram_weights_gib
    assert moe.decode_tok_s_mid > dense.decode_tok_s_mid * 3.0


def test_oom_detection_flags_oversized_model_on_l4_and_fits_on_96g():
    l4 = predict_performance("l4-24g", weight_gb=42.5, ctx_size=32768, model_hint="Llama-3.3-70B")
    assert l4.vram_fit == "oom"
    assert any("超出" in note for note in l4.notes)

    rtx96 = predict_performance("rtx6000-96g", weight_gb=42.5, ctx_size=32768, model_hint="Llama-3.3-70B")
    assert rtx96.vram_fit == "comfortable"
    assert rtx96.decode_tok_s_mid > l4.decode_tok_s_mid * 5.0


def test_cli_predict_json_and_table_and_validation():
    set_engine_factory(None)
    res_json = runner.invoke(
        app,
        [
            "predict",
            "--size-gb",
            "24.83",
            "--mmproj-gb",
            "0.93",
            "--ctx-size",
            "65536",
            "--model",
            "Qwen3.8-27B",
            "--max-hourly",
            "2.0",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.stdout
    data = json.loads(res_json.stdout)
    assert data["model"] == "Qwen3.8-27B"
    assert len(data["predictions"]) == 3
    by_id = {item["preset_id"]: item for item in data["predictions"]}
    assert by_id["l4-24g"]["within_budget"] is True
    assert by_id["l4-24g"]["prediction"]["vram_fit"] == "oom"
    assert by_id["rtx6000-48g"]["within_budget"] is True
    assert by_id["rtx6000-48g"]["prediction"]["vram_fit"] == "comfortable"
    assert by_id["rtx6000-96g"]["within_budget"] is False

    res_table = runner.invoke(app, ["predict", "--size-gb", "3.19", "--gpu", "rtx6000-48g"])
    assert res_table.exit_code == 0
    assert "rtx6000-48g" in res_table.stdout
    assert "tok/s" in res_table.stdout

    res_bad = runner.invoke(app, ["predict", "--size-gb", "-1"])
    assert res_bad.exit_code != 0
