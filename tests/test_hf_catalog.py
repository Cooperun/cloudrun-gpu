"""Unit tests for HuggingFace GGUF catalog, live search, offline fallback, and tree parsing."""

from __future__ import annotations

import httpx
import pytest

from crgpu.hf_catalog import (
    HuggingFaceCatalog,
    ModelCategory,
    estimate_vram_and_gpu,
    extract_quant_label,
    infer_category,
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
