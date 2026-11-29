"""HuggingFace GGUF model catalog: categorized curated presets + live Hub search & file inspection."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from urllib.parse import quote

import httpx

HF_API_BASE = "https://huggingface.co/api"


class ModelCategory(StrEnum):
    TRENDING = "trending"
    GENERAL = "general"
    CODING = "coding"
    VISION = "vision"
    ABLITERATED = "abliterated"
    LIGHTWEIGHT = "lightweight"


CATEGORY_META: dict[ModelCategory, tuple[str, str, str]] = {
    # category -> (display label, HF search query for live discovery, short guide)
    ModelCategory.TRENDING: ("🔥 全站实时热门 GGUF", "", "HuggingFace 当前趋势榜最热 GGUF 模型"),
    ModelCategory.GENERAL: ("🧠 通用对话 & 深度推理", "Qwen3", "适合复杂推理、综合问答、长上下文分析"),
    ModelCategory.CODING: ("💻 代码编程 & Agent", "Coder", "适合代码生成、重构、调试与工具调用"),
    ModelCategory.VISION: ("👁️ 多模态识图 / VLM", "VL", "支持图文理解（自动检测 mmproj 视觉编码器）"),
    ModelCategory.ABLITERATED: ("🔓 去审查 / 创意写作", "abliterated", "低误拒、适合小说创作/红蓝对抗教学/自由对话"),
    ModelCategory.LIGHTWEIGHT: ("⚡ 轻量高性价比 (L4 24GB)", "14B", "体积 <= 16 GB，NVIDIA L4 ($1.05/h) 即可流畅运行"),
}


@dataclass(frozen=True)
class CatalogModel:
    repo_id: str
    title: str
    category: ModelCategory
    description: str
    downloads: int = 0
    likes: int = 0
    tags: list[str] = field(default_factory=list)
    default_gguf: str = ""
    default_mmproj: str = ""
    recommended_gpu: str = "rtx6000-48g"
    is_live: bool = False
    is_gated: bool = False


@dataclass(frozen=True)
class GgufFileInfo:
    path: str
    size_bytes: int
    size_gb: float
    quant_label: str
    is_mmproj: bool
    is_split: bool
    estimated_vram_gb: float
    recommended_gpu: str
    storage_usd_per_month: float


# Verified public HuggingFace GGUF curated presets grouped by use-case category.
CURATED_PRESETS: list[CatalogModel] = [
    CatalogModel(
        repo_id="unsloth/Qwen3-32B-GGUF",
        title="Qwen3-32B",
        category=ModelCategory.GENERAL,
        description="阿里通义千问 32B 旗舰稠密推理模型，中英文与逻辑极强（Q4_K_M ~19.8 GB）",
        tags=["gguf", "reasoning", "chinese"],
        default_gguf="Qwen3-32B-Q4_K_M.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        title="DeepSeek-R1-Distill-Qwen-32B",
        category=ModelCategory.GENERAL,
        description="DeepSeek-R1 蒸馏 32B 深度推理模型，数学与复杂逻辑突出",
        tags=["gguf", "reasoning", "deepseek"],
        default_gguf="DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="unsloth/gemma-3-27b-it-GGUF",
        title="Gemma-3-27B-IT",
        category=ModelCategory.GENERAL,
        description="Google Gemma 3 27B 指令与多模态模型，写作自然、128K 长上下文",
        tags=["gguf", "multimodal", "gemma"],
        default_gguf="gemma-3-27b-it-Q6_K.gguf",
        default_mmproj="mmproj-BF16.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="bartowski/Qwen2.5-Coder-32B-Instruct-GGUF",
        title="Qwen2.5-Coder-32B-Instruct",
        category=ModelCategory.CODING,
        description="经典 32B 开源代码王牌，多语言编程、Diff 修复与测试生成稳健",
        tags=["gguf", "code"],
        default_gguf="Qwen2.5-Coder-32B-Instruct-Q6_K.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        title="Qwen3-Coder-30B-A3B (MoE)",
        category=ModelCategory.CODING,
        description="30B MoE 仅激活 3B 参数，高吞吐极速编程与 Agent 工具调用",
        tags=["gguf", "code", "moe"],
        default_gguf="Qwen3-Coder-30B-A3B-Instruct-UD-Q6_K_XL.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="unsloth/Qwen2.5-VL-32B-Instruct-GGUF",
        title="Qwen2.5-VL-32B-Instruct",
        category=ModelCategory.VISION,
        description="高分辨率文档/图表/界面识图专家，支持自动挂载 mmproj 视觉编码器",
        tags=["gguf", "vision", "image-text-to-text"],
        default_gguf="Qwen2.5-VL-32B-Instruct-Q4_K_M.gguf",
        default_mmproj="mmproj-BF16.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        title="Qwen3.8-27B-Abliterated (+mmproj)",
        category=ModelCategory.VISION,
        description="27B 稠密多模态 + 推理模型（本项目已实测：26.7s 冷启 / 2027 tok/s Prefill）",
        tags=["gguf", "vision", "abliterated", "multimodal"],
        default_gguf="Huihui-Qwen3.8-27B-abliterated-UD-Q6_K_XL.gguf",
        default_mmproj="mmproj-model-bf16.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        title="Qwen3.8-27B-Abliterated (UD-Q6_K_XL)",
        category=ModelCategory.ABLITERATED,
        description="已实测验证：零误拒不降智，UD-Q6_K_XL (24.8 GB) + mmproj，RTX Pro 6000 48GB 绝配",
        tags=["gguf", "abliterated", "multimodal"],
        default_gguf="Huihui-Qwen3.8-27B-abliterated-UD-Q6_K_XL.gguf",
        default_mmproj="mmproj-model-bf16.gguf",
        recommended_gpu="rtx6000-48g",
    ),
    CatalogModel(
        repo_id="unsloth/Qwen3-14B-GGUF",
        title="Qwen3-14B",
        category=ModelCategory.LIGHTWEIGHT,
        description="14B 均衡主力模型，Q6_K 仅 ~12 GB，NVIDIA L4 24GB ($1.05/h) 轻松高并发",
        tags=["gguf", "lightweight", "chinese"],
        default_gguf="Qwen3-14B-Q6_K.gguf",
        recommended_gpu="l4-24g",
    ),
    CatalogModel(
        repo_id="unsloth/gemma-3-12b-it-GGUF",
        title="Gemma-3-12B-IT",
        category=ModelCategory.LIGHTWEIGHT,
        description="12B 轻量多模态模型，Q6_K 仅 ~10 GB，L4 24GB ($1.05/h) 性价比极高",
        tags=["gguf", "lightweight", "multimodal"],
        default_gguf="gemma-3-12b-it-Q6_K.gguf",
        default_mmproj="mmproj-BF16.gguf",
        recommended_gpu="l4-24g",
    ),
    CatalogModel(
        repo_id="unsloth/Qwen3-8B-GGUF",
        title="Qwen3-8B",
        category=ModelCategory.LIGHTWEIGHT,
        description="8B 超轻量极速模型，Q8_0 仅 ~8.7 GB，冷启 <15 秒、L4 24GB 极速吐字",
        tags=["gguf", "lightweight", "fast"],
        default_gguf="Qwen3-8B-Q8_0.gguf",
        recommended_gpu="l4-24g",
    ),
]


_QUANT_PATTERN = re.compile(
    r"(UD-[A-Z0-9_]+|IQ[1-4]_[A-Z0-9_]+|Q[2-8]_[A-Z0-9_]+|BF16|F16|F32)",
    re.IGNORECASE,
)
_SPLIT_PATTERN = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_AUX_GGUF_RE = re.compile(
    r"(?:^imatrix|(?:^|[_.-])(?:vocab|tokenizer|adapter|lora)(?:[_.-]|\.gguf$))",
    re.IGNORECASE,
)


def is_auxiliary_gguf(path: str) -> bool:
    """Return True for non-runnable calibration/vocab/adapter GGUF files like `imatrix.gguf`."""
    base = path.rsplit("/", 1)[-1]
    return bool(_AUX_GGUF_RE.search(base))

# Higher priority = shown closer to top of quantization table.
_QUANT_PRIORITY: dict[str, int] = {
    "UD-Q6_K_XL": 100,
    "Q6_K": 95,
    "Q6_K_L": 93,
    "UD-Q5_K_XL": 90,
    "Q5_K_M": 88,
    "Q5_K_L": 86,
    "UD-Q4_K_XL": 85,
    "Q4_K_M": 84,
    "Q4_K": 82,
    "Q8_0": 80,
    "UD-Q8_K_XL": 78,
    "Q4_K_S": 72,
    "Q3_K_M": 60,
    "Q3_K_L": 58,
    "IQ4_XS": 65,
}


def extract_quant_label(filename: str) -> str:
    leaf = filename.rsplit("/", 1)[-1]
    if "mmproj" in leaf.lower():
        m = _QUANT_PATTERN.search(leaf)
        return f"mmproj-{m.group(1).upper()}" if m else "mmproj"
    m = _QUANT_PATTERN.search(leaf)
    return m.group(1).upper() if m else "GGUF"


def estimate_vram_and_gpu(size_gb: float, *, extra_gb: float = 0.0) -> tuple[float, str]:
    """Estimate total GPU VRAM in GiB (decimal GB -> GiB + compute buffer + ~3.5 GiB KV cache)."""
    total_weights = max(0.0, size_gb + extra_gb)
    est_vram = round(total_weights * 0.96 + 3.5, 1)
    if est_vram <= 22.5:
        return est_vram, "l4-24g"
    if est_vram <= 45.0:
        return est_vram, "rtx6000-48g"
    if est_vram <= 92.0:
        return est_vram, "rtx6000-96g"
    return est_vram, "over-96g"


def infer_category(repo_id: str, tags: list[str]) -> ModelCategory:
    low = repo_id.lower()
    tag_set = {t.lower() for t in tags}
    if "abliterated" in low or "uncensored" in low:
        return ModelCategory.ABLITERATED
    if "image-text-to-text" in tag_set or "vision" in tag_set or "-vl" in low or "vl-" in low:
        return ModelCategory.VISION
    if "coder" in low or "code" in tag_set or "devstral" in low:
        return ModelCategory.CODING
    if any(tok in low for tok in ("1b", "3b", "4b", "7b", "8b", "9b", "12b", "14b", "mini")):
        return ModelCategory.LIGHTWEIGHT
    return ModelCategory.GENERAL


def infer_recommended_gpu_from_name(repo_id: str) -> str:
    low = repo_id.lower()
    m = re.search(r"(\d+(?:\.\d+)?)b\b", low)
    if not m:
        return "rtx6000-48g"
    params_b = float(m.group(1))
    if params_b <= 16:
        return "l4-24g"
    if params_b <= 38:
        return "rtx6000-48g"
    return "rtx6000-96g"


def format_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


class HuggingFaceCatalog:
    """Client for browsing curated presets and querying live HuggingFace Hub GGUF models."""

    def __init__(
        self,
        *,
        proxy_url: str = "",
        hf_token: str | None = None,
        timeout: float = 15.0,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
    ) -> None:
        self.proxy_url = proxy_url
        self.hf_token = (hf_token or "").strip()
        self.timeout = timeout
        self._client_factory = client_factory

    def _client(self) -> httpx.Client:
        headers = {"Authorization": f"Bearer {self.hf_token}"} if self.hf_token else {}
        if self.proxy_url:
            return self._client_factory(proxy=self.proxy_url, timeout=self.timeout, trust_env=False, headers=headers)
        return self._client_factory(timeout=self.timeout, headers=headers)

    def curated_for_category(self, category: ModelCategory) -> list[CatalogModel]:
        if category == ModelCategory.TRENDING:
            # Return deduplicated highlights across all categories
            seen: set[str] = set()
            items: list[CatalogModel] = []
            for m in CURATED_PRESETS:
                if m.repo_id not in seen:
                    seen.add(m.repo_id)
                    items.append(m)
            return items
        return [m for m in CURATED_PRESETS if m.category == category]

    def search_models(
        self,
        query: str = "",
        *,
        sort: str = "trendingScore",
        limit: int = 12,
        category_hint: ModelCategory | None = None,
        include_gated: bool = True,
    ) -> list[CatalogModel]:
        fetch_limit = max(1, min(limit + (0 if include_gated else 6), 30))
        params: dict[str, Any] = {
            "filter": "gguf",
            "sort": sort,
            "direction": "-1",
            "limit": fetch_limit,
            "expand[]": ["gated", "downloads", "likes", "tags", "private", "disabled"],
        }
        if query.strip():
            params["search"] = query.strip()

        with self._client() as client:
            resp = client.get(f"{HF_API_BASE}/models", params=params)
            resp.raise_for_status()
            data = resp.json()

        if not isinstance(data, list):
            return []

        models: list[CatalogModel] = []
        for raw in data:
            if not isinstance(raw, dict):
                continue
            if raw.get("private") or raw.get("disabled"):
                continue
            is_gated = bool(raw.get("gated"))
            if is_gated and not include_gated:
                continue
            repo_id = str(raw.get("id") or raw.get("modelId") or "").strip()
            if not repo_id or "/" not in repo_id:
                continue
            tags = [str(t) for t in (raw.get("tags") or []) if isinstance(t, str)]
            cat = category_hint if category_hint and category_hint != ModelCategory.TRENDING else infer_category(repo_id, tags)
            short_title = repo_id.split("/", 1)[1]
            dl = int(raw.get("downloads") or 0)
            likes = int(raw.get("likes") or 0)
            is_vlm = "image-text-to-text" in tags or "vision" in tags
            desc_parts = ["多模态 VLM" if is_vlm else "文本/推理 GGUF"]
            if is_gated:
                desc_parts.append("需 HF 授权")
            if dl:
                desc_parts.append(f"月下载 {format_count(dl)}")
            if likes:
                desc_parts.append(f"❤ {format_count(likes)}")
            models.append(
                CatalogModel(
                    repo_id=repo_id,
                    title=short_title,
                    category=cat,
                    description=" · ".join(desc_parts),
                    downloads=dl,
                    likes=likes,
                    tags=tags[:8],
                    recommended_gpu=infer_recommended_gpu_from_name(repo_id),
                    is_live=True,
                    is_gated=is_gated,
                )
            )
            if len(models) >= limit:
                break
        return models

    def list_by_category(
        self,
        category: ModelCategory,
        *,
        limit: int = 10,
        live: bool = True,
    ) -> tuple[list[CatalogModel], bool]:
        """Return `(models, fetched_live)` blending curated presets with live HF results."""
        curated = self.curated_for_category(category)
        if not live:
            return curated[:limit], False

        _, search_q, _ = CATEGORY_META[category]
        try:
            live_items = self.search_models(
                search_q,
                sort="trendingScore",
                limit=limit,
                category_hint=category,
            )
        except Exception:
            return curated[:limit], False

        # Merge: put curated first for non-trending categories (with live downloads/likes enriched),
        # or put live trending first for TRENDING.
        live_by_id = {m.repo_id: m for m in live_items}
        merged: list[CatalogModel] = []
        seen: set[str] = set()

        if category == ModelCategory.TRENDING:
            for item in live_items:
                if item.repo_id not in seen:
                    seen.add(item.repo_id)
                    merged.append(item)
            for item in curated:
                if item.repo_id not in seen and len(merged) < limit:
                    seen.add(item.repo_id)
                    merged.append(item)
        else:
            for item in curated:
                if item.repo_id in live_by_id:
                    lv = live_by_id[item.repo_id]
                    merged.append(
                        CatalogModel(
                            repo_id=item.repo_id,
                            title=item.title,
                            category=item.category,
                            description=item.description,
                            downloads=lv.downloads,
                            likes=lv.likes,
                            tags=item.tags,
                            default_gguf=item.default_gguf,
                            default_mmproj=item.default_mmproj,
                            recommended_gpu=item.recommended_gpu,
                            is_live=True,
                            is_gated=lv.is_gated,
                        )
                    )
                else:
                    merged.append(item)
                seen.add(item.repo_id)
            for item in live_items:
                if item.repo_id not in seen and len(merged) < limit:
                    seen.add(item.repo_id)
                    merged.append(item)
        return merged[:limit], True

    def inspect_repo_ggufs(self, repo_id: str) -> tuple[list[GgufFileInfo], list[GgufFileInfo]]:
        """Fetch real `.gguf` weight files and `mmproj` files with exact sizes from HF Hub."""
        owner, _, name = repo_id.partition("/")
        if not owner or not name:
            raise ValueError(f"无效的 HuggingFace 仓库名: {repo_id}")
        encoded = f"{quote(owner, safe='')}/{quote(name, safe='')}"

        def _fetch(recursive: bool) -> list[dict[str, Any]]:
            params = {"recursive": "true"} if recursive else {}
            with self._client() as client:
                resp = client.get(f"{HF_API_BASE}/models/{encoded}/tree/main", params=params)
                resp.raise_for_status()
                payload = resp.json()
            return payload if isinstance(payload, list) else []

        def _parse(entries: list[dict[str, Any]]) -> tuple[list[GgufFileInfo], list[GgufFileInfo]]:
            weights_out: list[GgufFileInfo] = []
            mmprojs_out: list[GgufFileInfo] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                path = str(entry.get("path", ""))
                if not path.lower().endswith(".gguf"):
                    continue
                if is_auxiliary_gguf(path):
                    continue
                lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
                size_bytes = int(lfs.get("size") or entry.get("size") or 0)
                size_gb = size_bytes / 1_000_000_000 if size_bytes > 0 else 0.0
                is_mmproj = "mmproj" in path.lower()
                is_split = bool(_SPLIT_PATTERN.search(path))
                quant = extract_quant_label(path)
                est_vram, rec_gpu = estimate_vram_and_gpu(size_gb)
                storage_usd = max(0.0, size_gb - 0.5) * 0.10 if size_gb > 0 else 0.0
                info = GgufFileInfo(
                    path=path,
                    size_bytes=size_bytes,
                    size_gb=size_gb,
                    quant_label=quant,
                    is_mmproj=is_mmproj,
                    is_split=is_split,
                    estimated_vram_gb=est_vram,
                    recommended_gpu=rec_gpu,
                    storage_usd_per_month=storage_usd,
                )
                if is_mmproj:
                    mmprojs_out.append(info)
                elif not is_split:
                    weights_out.append(info)
            return weights_out, mmprojs_out

        root_entries = _fetch(recursive=False)
        weights, mmprojs = _parse(root_entries)
        has_subdirs = any(isinstance(e, dict) and e.get("type") == "directory" for e in root_entries)
        if not weights and has_subdirs:
            rec_weights, rec_mmprojs = _parse(_fetch(recursive=True))
            weights = rec_weights
            if not mmprojs:
                mmprojs = rec_mmprojs

        # Sort mmprojs (prefer bf16/f16) and weights (prefer curated popular quantizations first)
        mmprojs.sort(key=lambda f: (0 if "bf16" in f.path.lower() else 1, -f.size_bytes))
        weights.sort(key=lambda f: (-_QUANT_PRIORITY.get(f.quant_label, 40), f.size_bytes))
        return weights, mmprojs
