"""Physics-calibrated GPU deployment performance & VRAM predictor.

Calibrated against real Cloud Run GPU measurements in us-central1:
- 0.5x NVIDIA RTX Pro 6000 Blackwell (MIG 2g.48gb, ~798.5 GB/s GDDR7):
  * Gemma-3-4B-IT Q6_K (3.19 GB + 0.85 GB mmproj): measured 168.4 tok/s decode, 5.2s Zstd cold load
  * Qwen3.8-27B UD-Q6_K_XL (24.83 GB + 0.93 GB mmproj): measured 29.4 tok/s decode, 2,027 tok/s 12K prefill, 26.7s Zstd cold load, 28.0 GiB VRAM
- 1x NVIDIA L4 (24 GB GDDR6, 300 GB/s) & 1x RTX Pro 6000 (96 GB GDDR7, 1,597 GB/s):
  scaled by official memory bandwidth and FP16 tensor throughput specs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from crgpu.pricing import get_preset

# Hardware specs per GPU preset:
# (effective_mem_bw_gb_s, per_token_overhead_ms, prefill_tflops_eff, zstd_stream_gb_s)
_GPU_HW_PROFILE: dict[str, tuple[float, float, float, float]] = {
    # NVIDIA L4: 300 GB/s GDDR6 (~230 GB/s effective in llama.cpp), 121 TFLOPS FP16 dense
    "l4-24g": (230.0, 2.2, 65.0, 0.85),
    # 0.5x RTX Pro 6000 Blackwell MIG 2g.48gb: ~798.5 GB/s GDDR7 (~735 GB/s eff), ~250 TFLOPS FP16
    "rtx6000-48g": (735.0, 1.5, 210.0, 1.02),
    # 1x RTX Pro 6000 Blackwell: 1,597 GB/s GDDR7 (~1,410 GB/s eff), ~500 TFLOPS FP16
    "rtx6000-96g": (1410.0, 1.3, 410.0, 1.15),
}

_MOE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)b[-_ ]*a(\d+(?:\.\d+)?)b", re.IGNORECASE)
_PARAMS_PATTERN = re.compile(r"(\d+(?:\.\d+)?)b\b", re.IGNORECASE)


@dataclass(frozen=True)
class PerformancePrediction:
    preset_id: str
    weight_gb: float
    mmproj_gb: float
    ctx_size: int
    n_parallel: int
    is_moe: bool
    active_weight_gb: float
    vram_weights_gib: float
    vram_kv_gib: float
    vram_mmproj_gib: float
    vram_compute_gib: float
    vram_total_gib: float
    vram_capacity_gib: float
    vram_ratio: float
    vram_fit: str                   # "comfortable" | "tight" | "oom"
    decode_tok_s_low: float
    decode_tok_s_mid: float
    decode_tok_s_high: float
    prefill_tok_s_low: float
    prefill_tok_s_high: float
    cold_load_sec: float            # Container Zstd image streaming into VRAM
    auto_wake_sec_low: float        # Including Cloud Run GPU scheduling
    auto_wake_sec_high: float
    notes: list[str]


def detect_moe_ratio(model_hint: str) -> tuple[bool, float]:
    """Detect MoE models like `Qwen3-Coder-30B-A3B` and return `(is_moe, active_ratio)`."""
    if not model_hint:
        return False, 1.0
    m = _MOE_PATTERN.search(model_hint)
    if not m:
        return False, 1.0
    total_b = float(m.group(1))
    active_b = float(m.group(2))
    if total_b <= 0 or active_b <= 0 or active_b >= total_b:
        return False, 1.0
    # MoE still reads router + shared experts + embeddings, so effective active fraction is slightly above active/total.
    ratio = min(0.85, max(0.14, (active_b / total_b) * 1.35))
    return True, ratio


def _estimate_params_b(weight_gb: float, model_hint: str) -> float:
    m = _PARAMS_PATTERN.search(model_hint or "")
    if m:
        val = float(m.group(1))
        if 0.5 <= val <= 500:
            return val
    # Fallback assuming ~Q5/Q6 (~0.78 GB per billion params)
    return max(1.0, weight_gb / 0.78)


def predict_performance(
    preset_id: str,
    *,
    weight_gb: float,
    mmproj_gb: float = 0.0,
    ctx_size: int = 32768,
    n_parallel: int = 2,
    model_hint: str = "",
) -> PerformancePrediction:
    """Predict VRAM footprint, decode/prefill tok/s, and Zstd cold-start latency for a GPU preset."""
    preset = get_preset(preset_id)
    eff_bw, overhead_ms, prefill_tflops, stream_gb_s = _GPU_HW_PROFILE.get(
        preset_id,
        (300.0, 2.0, 80.0, 0.9),
    )

    safe_weight = max(0.5, float(weight_gb))
    safe_mmproj = max(0.0, float(mmproj_gb))
    safe_ctx = max(2048, int(ctx_size))
    safe_parallel = max(1, int(n_parallel))

    is_moe, moe_ratio = detect_moe_ratio(model_hint)
    active_weight_gb = safe_weight * moe_ratio
    params_b = _estimate_params_b(safe_weight, model_hint)
    active_params_b = params_b * (moe_ratio if is_moe else 1.0)

    # 1. VRAM breakdown (decimal GB -> GiB factor ~0.931; GGUF in VRAM is ~0.90-0.93x file GB)
    vram_weights_gib = round(safe_weight * 0.915, 2)
    vram_mmproj_gib = round(safe_mmproj * 0.96 + (0.25 if safe_mmproj > 0 else 0.0), 2)
    # KV cache scales with total ctx_size (llama.cpp splits ctx_size across n_parallel slots)
    # Calibrated to Qwen3.8-27B 65536 ctx -> ~4.30 GiB with FlashAttention GQA
    kv_per_64k_gib = max(0.8, min(9.0, 0.16 * (params_b ** 0.97)))
    vram_kv_gib = round(kv_per_64k_gib * (safe_ctx / 65536.0), 2)
    vram_compute_gib = round(0.45 + 0.015 * params_b + 0.12 * safe_parallel, 2)
    vram_total_gib = round(vram_weights_gib + vram_mmproj_gib + vram_kv_gib + vram_compute_gib, 2)
    vram_cap = float(preset.vram_gb)
    vram_ratio = vram_total_gib / vram_cap

    if vram_total_gib > vram_cap * 0.97:
        vram_fit = "oom"
    elif vram_total_gib > vram_cap * 0.85:
        vram_fit = "tight"
    else:
        vram_fit = "comfortable"

    # 2. Decode throughput (memory-bandwidth bound: s/tok = active_GB / eff_BW + kernel_overhead)
    sec_per_tok = (active_weight_gb / eff_bw) + (overhead_ms / 1000.0)
    decode_mid = 1.0 / sec_per_tok
    if vram_fit == "oom":
        # Partial CPU offload penalty if VRAM overflows
        decode_mid *= 0.25
    decode_low = round(decode_mid * 0.88, 1)
    decode_high = round(decode_mid * 1.12, 1)
    decode_mid = round(decode_mid, 1)

    # 3. Prefill throughput (compute-bound: ~2 * active_params FLOPs/token)
    # Calibrated: 27B on 0.5x RTX Pro 6000 (210 eff TFLOPS) -> ~2,000 tok/s
    prefill_mid = (prefill_tflops * 1000.0) / max(2.0, 2.0 * active_params_b * 1.85)
    prefill_mid = min(prefill_mid, 14000.0)
    if vram_fit == "oom":
        prefill_mid *= 0.25
    prefill_low = round(prefill_mid * 0.82, 0)
    prefill_high = round(prefill_mid * 1.18, 0)

    # 4. Zstd Image Streaming cold-start load time (calibrated: 1.4s CUDA init + GB / stream_gb_s)
    total_baked_gb = safe_weight + safe_mmproj
    cold_load_sec = round(1.4 + total_baked_gb / stream_gb_s, 1)
    auto_wake_low = round(cold_load_sec + 12.0, 0)
    auto_wake_high = round(cold_load_sec + 26.0, 0)

    notes: list[str] = []
    if vram_fit == "oom":
        notes.append(f"预计显存 {vram_total_gib:.1f} GiB 超出 {preset.vram_gb} GiB 上限，需降量化、缩 ctx 或换更大显存卡型。")
    elif vram_fit == "tight":
        notes.append("显存余量较紧（>85%），长上下文高并发时建议适当调低 ctx_size 或 n_parallel。")
    if is_moe:
        notes.append(f"识别到 MoE 架构（按活跃权重 ~{active_weight_gb:.1f} GB 估算吐字，显存仍需装载完整 {safe_weight:.1f} GB）。")
    notes.append("基于显存带宽与 Cloud Run Zstd 实测校准估算（±15% 误差）。")

    return PerformancePrediction(
        preset_id=preset_id,
        weight_gb=safe_weight,
        mmproj_gb=safe_mmproj,
        ctx_size=safe_ctx,
        n_parallel=safe_parallel,
        is_moe=is_moe,
        active_weight_gb=round(active_weight_gb, 2),
        vram_weights_gib=vram_weights_gib,
        vram_kv_gib=vram_kv_gib,
        vram_mmproj_gib=vram_mmproj_gib,
        vram_compute_gib=vram_compute_gib,
        vram_total_gib=vram_total_gib,
        vram_capacity_gib=vram_cap,
        vram_ratio=round(vram_ratio, 3),
        vram_fit=vram_fit,
        decode_tok_s_low=decode_low,
        decode_tok_s_mid=decode_mid,
        decode_tok_s_high=decode_high,
        prefill_tok_s_low=prefill_low,
        prefill_tok_s_high=prefill_high,
        cold_load_sec=cold_load_sec,
        auto_wake_sec_low=auto_wake_low,
        auto_wake_sec_high=auto_wake_high,
        notes=notes,
    )
