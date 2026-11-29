"""Unit tests for HuggingFace GGUF catalog, live search, offline fallback, and tree parsing."""

from __future__ import annotations

import struct

import httpx
import pytest

from crgpu.hf_catalog import (
    HuggingFaceCatalog,
    ModelCategory,
    estimate_vram_and_gpu,
    extract_quant_label,
    infer_category,
    is_auxiliary_gguf,
    is_fork_only_gguf,
    parse_gguf_header,
    validate_gguf_header,
)


def _mock_client_factory(handler):
    transport = httpx.MockTransport(handler)

    def _factory(**kwargs):
        kwargs.pop("proxy", None)
        kwargs.pop("trust_env", None)
        return httpx.Client(transport=transport, **kwargs)

    return _factory


def test_quant_extraction_and_vram_estimation():
    assert extract_quant_label("Huihui-Qwen3.8-27B-abliterated-UD-Q6_K_XL.gguf") == "UD-Q6_K_XL"
    assert extract_quant_label("Qwen3-14B-Q4_K_M.gguf") == "Q4_K_M"
    assert extract_quant_label("mmproj-model-bf16.gguf") == "mmproj-BF16"

    vram_l4, gpu_l4 = estimate_vram_and_gpu(12.0)
    assert gpu_l4 == "l4-24g" and vram_l4 < 22.0

    vram_48, gpu_48 = estimate_vram_and_gpu(24.8, extra_gb=0.93)
    assert gpu_48 == "rtx6000-48g" and 22.0 < vram_48 <= 45.0

    _, gpu_96 = estimate_vram_and_gpu(60.0)
    assert gpu_96 == "rtx6000-96g"


def test_category_inference():
    assert infer_category("huihui-ai/Model-abliterated-GGUF", ["gguf"]) == ModelCategory.ABLITERATED
    assert infer_category("unsloth/Qwen2.5-VL-32B-GGUF", ["gguf", "image-text-to-text"]) == ModelCategory.VISION
    assert infer_category("bartowski/Qwen2.5-Coder-32B-GGUF", ["gguf"]) == ModelCategory.CODING
    assert infer_category("unsloth/Qwen3-14B-GGUF", ["gguf"]) == ModelCategory.LIGHTWEIGHT


def test_live_search_and_category_merge_and_offline_fallback():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "unsloth/Qwen3-32B-GGUF",
                        "downloads": 500_000,
                        "likes": 1200,
                        "tags": ["gguf", "text-generation"],
                    },
                    {
                        "id": "community/New-Hot-Coder-24B-GGUF",
                        "downloads": 95_000,
                        "likes": 450,
                        "tags": ["gguf", "code"],
                    },
                ],
            )
        return httpx.Response(404)

    cat = HuggingFaceCatalog(client_factory=_mock_client_factory(handler))
    models, live = cat.list_by_category(ModelCategory.CODING, limit=6, live=True)
    assert live is True
    assert any(m.repo_id == "community/New-Hot-Coder-24B-GGUF" for m in models)

    # Offline graceful fallback when network fails
    def failing_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    offline_cat = HuggingFaceCatalog(client_factory=_mock_client_factory(failing_handler))
    fallback_models, live2 = offline_cat.list_by_category(ModelCategory.LIGHTWEIGHT, limit=5, live=True)
    assert live2 is False
    assert len(fallback_models) >= 2
    assert all(m.recommended_gpu == "l4-24g" for m in fallback_models)


def test_inspect_repo_ggufs_separates_weights_mmproj_and_filters_splits():
    tree_payload = [
        {"path": "README.md", "size": 1000},
        {"path": "model-Q4_K_M.gguf", "size": 16_000_000_000, "lfs": {"size": 16_000_000_000}},
        {"path": "model-UD-Q6_K_XL.gguf", "size": 24_800_000_000, "lfs": {"size": 24_800_000_000}},
        {"path": "model-Q8_0-00001-of-00002.gguf", "size": 15_000_000_000},
        {"path": "mmproj-model-bf16.gguf", "size": 931_000_000, "lfs": {"size": 931_000_000}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tree/main"):
            return httpx.Response(200, json=tree_payload)
        return httpx.Response(404)

    cat = HuggingFaceCatalog(client_factory=_mock_client_factory(handler))
    weights, mmprojs = cat.inspect_repo_ggufs("demo/Repo-GGUF")
    assert [w.quant_label for w in weights] == ["UD-Q6_K_XL", "Q4_K_M"]  # prioritized & split filtered
    assert weights[0].recommended_gpu == "rtx6000-48g"
    assert weights[1].recommended_gpu == "l4-24g"
    assert len(mmprojs) == 1
    assert mmprojs[0].path == "mmproj-model-bf16.gguf"


def test_search_models_marks_gated_and_skips_private_repos():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"id": "org/Gated-Model-GGUF", "gated": "auto", "private": False, "downloads": 99999, "tags": ["gguf"]},
                {"id": "org/Private-Model-GGUF", "gated": False, "private": True, "downloads": 88888, "tags": ["gguf"]},
                {"id": "org/Open-Model-GGUF", "gated": False, "private": False, "downloads": 12345, "tags": ["gguf"]},
            ],
        )

    cat = HuggingFaceCatalog(client_factory=_mock_client_factory(handler))
    # Default: shows gated repos clearly marked is_gated=True, skips private/disabled
    default_models = cat.search_models("model", limit=5)
    assert [m.repo_id for m in default_models] == ["org/Gated-Model-GGUF", "org/Open-Model-GGUF"]
    assert default_models[0].is_gated is True
    assert "需 HF 授权" in default_models[0].description
    assert default_models[1].is_gated is False

    # Opt-out filter still available when include_gated=False
    open_only = cat.search_models("model", limit=5, include_gated=False)
    assert [m.repo_id for m in open_only] == ["org/Open-Model-GGUF"]


def test_inspect_repo_ggufs_excludes_imatrix_and_vocab_while_keeping_imatrix_quantized_models():
    tree_root = [
        {"type": "file", "path": "imatrix.gguf", "size": 1_578_000_000},
        {"type": "file", "path": "ggml-vocab-demo.gguf", "size": 5_000_000},
        {"type": "file", "path": "mmproj-BF16.gguf", "size": 972_000_000},
        {"type": "directory", "path": "Mix-128G"},
    ]
    tree_rec = [
        *tree_root,
        {"type": "file", "path": "Mix-128G/model-00001-of-00003.gguf", "size": 45_000_000_000},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("recursive") == "true":
            return httpx.Response(200, json=tree_rec)
        return httpx.Response(200, json=tree_root)

    cat = HuggingFaceCatalog(client_factory=_mock_client_factory(handler))
    weights, mmprojs = cat.inspect_repo_ggufs("org/Split-Only-GGUF")
    assert weights == []
    assert [m.path for m in mmprojs] == ["mmproj-BF16.gguf"]

    # Meanwhile, a real model quantized WITH imatrix (e.g. Qwen3-Q4_K_M-imatrix.gguf) MUST be kept!
    def handler2(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"type": "file", "path": "Qwen3-14B-Q4_K_M-imatrix.gguf", "size": 9_000_000_000}])

    cat2 = HuggingFaceCatalog(client_factory=_mock_client_factory(handler2))
    w2, _ = cat2.inspect_repo_ggufs("org/Imatrix-Quant-GGUF")
    assert [w.path for w in w2] == ["Qwen3-14B-Q4_K_M-imatrix.gguf"]


def test_auxiliary_and_fork_only_gguf_filtering_real_world_patterns():
    # Must exclude standalone draft heads, dspark, delta patches, engram, and non-quant imatrix files
    for bad in [
        "Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf",
        "mtp-Qwen3.8-Flash-Next-Q8_0.gguf",
        "mtp-RVN.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
        "dspark-Inkling-2-Mini-BF16.gguf",
        "LingSante-3.1-air-VL-imatrix.gguf",
        "Cyber-Tiel-Coder-35B-A3B.imatrix.gguf",
        "unsloth/patch-UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-patch.gguf",
        "patch-unsloth/patch-unsloth-all/Huihui-Qwen3.8-Flash-Next-abliterated-patch-all.gguf",
        "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
    ]:
        assert is_auxiliary_gguf(bad) is True, f"expected auxiliary: {bad}"

    # Must KEEP real full models that bundle MTP layers or imatrix quantization
    for good in [
        "Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q6_K_XL.gguf",
        "RVN-Q6_K-mtp.gguf",
        "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        "Qwen3-14B-Q4_K_M-imatrix.gguf",
        "Inkling-2-Mini-abliterated-Mix-12G.gguf",
    ]:
        assert is_auxiliary_gguf(good) is False, f"expected runnable: {good}"
        assert is_fork_only_gguf(good) == ""

    # Fork-only quants rejected by stock llama.cpp
    assert is_fork_only_gguf("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
    assert is_fork_only_gguf("Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf")
    assert is_fork_only_gguf("Qwen3.8-27B-NariQ-2.0bpw.gguf")


def test_search_models_excludes_non_llm_diffusion_and_video_pipelines():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"id": "chatrlabs/Qwen-Image-2.1", "pipeline_tag": "text-to-image", "library_name": "diffusers", "tags": ["gguf", "diffusers"]},
                {"id": "QuantStack/Wan2.2-I2V-A14B-GGUF", "pipeline_tag": "image-to-video", "library_name": "gguf", "tags": ["gguf", "image-to-video"]},
                {"id": "unsloth/Qwen3-14B-GGUF", "pipeline_tag": "text-generation", "library_name": "transformers", "tags": ["gguf", "text-generation"]},
                {"id": "unsloth/Inkling-2-Mini-GGUF", "pipeline_tag": "image-text-to-text", "tags": ["gguf", "image-text-to-text"]},
            ],
        )

    cat = HuggingFaceCatalog(client_factory=_mock_client_factory(handler))
    models = cat.search_models("", limit=10)
    assert [m.repo_id for m in models] == ["unsloth/Qwen3-14B-GGUF", "unsloth/Inkling-2-Mini-GGUF"]


def _build_fake_gguf_header(tensor_count: int, kvs: dict[str, str | int]) -> bytes:
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, tensor_count, len(kvs))
    for k, v in kvs.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<IQ", 8, len(vb)) + vb
        else:
            buf += struct.pack("<II", 4, v)
    return bytes(buf)


def test_parse_and_validate_gguf_header_catches_draft_imatrix_split_patch_and_diffusion():
    # Valid standalone LLM
    valid_bytes = _build_fake_gguf_header(866, {"general.type": "model", "general.architecture": "qwen35", "qwen35.block_count": 65})
    ok, reason = validate_gguf_header(parse_gguf_header(valid_bytes), filename="model.gguf")
    assert ok is True and reason == ""

    # MTP draft head: 49 blocks declared, only 34 tensors -> signal 11 trap!
    draft_bytes = _build_fake_gguf_header(34, {"general.type": "model", "general.architecture": "qwen4exp", "qwen4exp.block_count": 49})
    ok, reason = validate_gguf_header(parse_gguf_header(draft_bytes), filename="MTP-draft.gguf")
    assert ok is False and "signal 11" in reason

    # imatrix calibration file
    imatrix_bytes = _build_fake_gguf_header(2340, {"general.type": "imatrix"})
    ok, reason = validate_gguf_header(parse_gguf_header(imatrix_bytes), filename="weird.gguf")
    assert ok is False and "imatrix" in reason

    # Unnamed split shard (split.count > 1)
    split_bytes = _build_fake_gguf_header(1, {"split.count": 6})
    ok, reason = validate_gguf_header(parse_gguf_header(split_bytes), filename="engram.gguf")
    assert ok is False and "分片" in reason

    # DSpark draft architecture
    dflash_bytes = _build_fake_gguf_header(58, {"general.type": "model", "general.architecture": "dflash", "dflash.block_count": 3})
    ok, reason = validate_gguf_header(parse_gguf_header(dflash_bytes), filename="spark.gguf")
    assert ok is False and "dflash" in reason

    # Diffusion video model
    wan_bytes = _build_fake_gguf_header(1095, {"general.architecture": "wan"})
    ok, reason = validate_gguf_header(parse_gguf_header(wan_bytes), filename="wan.gguf")
    assert ok is False and "wan" in reason

    # Delta patch without general.architecture
    patch_bytes = _build_fake_gguf_header(276, {"general.name": "delta"})
    ok, reason = validate_gguf_header(parse_gguf_header(patch_bytes), filename="delta.gguf")
    assert ok is False and "general.architecture" in reason

    # Git-LFS pointer text instead of binary
    ok, reason = validate_gguf_header(parse_gguf_header(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc"))
    assert ok is False and "Git-LFS" in reason
