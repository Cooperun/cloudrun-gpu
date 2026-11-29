"""HuggingFace GGUF model catalog: categorized curated presets + live Hub search & file inspection."""

from __future__ import annotations

import re
import struct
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
    r"(UD-[A-Z0-9_]+|IQ[1-4]_[A-Z0-9_]+|Q[2-8]_[A-Z0-9_]+|MXFP4_MOE|Mix-\d+G|BF16|FP16|F16|F32)",
    re.IGNORECASE,
)
_SPLIT_PATTERN = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_AUX_GGUF_BASE_RE = re.compile(
    r"(?:^(?:imatrix|mtp|dspark|dflash|eagle|medusa)(?:[_.-]|\.gguf$)"
    r"|(?:^|[_.-])(?:vocab|tokenizer|adapter|lora|draft|engram)(?:[_.-]|\.gguf$))",
    re.IGNORECASE,
)
_IMATRIX_SUFFIX_RE = re.compile(r"[_.-]imatrix\.gguf$", re.IGNORECASE)
_PATCH_GGUF_PATH_RE = re.compile(r"(?:^|[/_.-])patch(?:[/_.-]|\.gguf$)", re.IGNORECASE)
_FORK_ONLY_QUANT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:^|[_.-])(?:PTQ1_0|PQ2_0)(?:[_.-]|\.gguf$)", re.IGNORECASE),
        "PrismML 定制 llama.cpp fork 专用格式 (PTQ1_0/PQ2_0)，官方 llama.cpp 镜像不支持（同仓库 Q2_0 支持官方镜像）",
    ),
    (
        re.compile(r"(?:^|[_.-])NariQ(?:[_.-]|\.gguf$)", re.IGNORECASE),
        "NariQ 定制 llama.cpp fork (nari-llama.cpp) 专用格式，官方 llama.cpp 镜像不支持",
    ),
)
_NON_LLM_PIPELINES: frozenset[str] = frozenset({
    "text-to-image",
    "image-to-image",
    "image-to-video",
    "text-to-video",
    "video-to-video",
    "text-to-audio",
    "text-to-speech",
    "automatic-speech-recognition",
    "audio-to-audio",
    "image-classification",
    "object-detection",
    "depth-estimation",
    "feature-extraction",
})
_NON_LLM_GGUF_ARCHS: frozenset[str] = frozenset({
    "dflash",
    "clip",
    "wan",
    "flux",
    "sdxl",
    "sd3",
    "cosmos",
    "chroma",
    "ltxv",
    "hunyuan_video",
    "lumina2",
    "hidream",
})
_NON_LLM_GGUF_ARCH_PREFIXES: tuple[str, ...] = ("qwen_image", "stable_diffusion", "diffusion", "sd_", "wan_")


def is_auxiliary_gguf(path: str) -> bool:
    """Return True for non-standalone GGUF files (imatrix, draft/MTP/dspark heads, patches, adapters, engram)."""
    clean = path.strip()
    if not clean:
        return False
    base = clean.rsplit("/", 1)[-1]
    if _AUX_GGUF_BASE_RE.search(base):
        return True
    if _IMATRIX_SUFFIX_RE.search(base) and not _QUANT_PATTERN.search(base):
        return True
    if _PATCH_GGUF_PATH_RE.search(clean):
        return True
    return False


def is_fork_only_gguf(path: str) -> str:
    """Return an incompatibility reason if `path` uses a custom llama.cpp fork quantization format."""
    base = path.rsplit("/", 1)[-1]
    for pattern, reason in _FORK_ONLY_QUANT_PATTERNS:
        if pattern.search(base):
            return reason
    return ""


def parse_gguf_header(data: bytes) -> dict[str, Any]:
    """Parse GGUF v2/v3 binary header metadata from the leading bytes (typically 64-128 KB)."""
    if len(data) < 24:
        return {"error": "数据长度不足 24 字节，不是有效 GGUF 文件"}
    if data[:4] != b"GGUF":
        if data.startswith(b"version https://git-lfs.github.com/spec"):
            return {"error": "文件是 Git-LFS 指针文本而非实际二进制权重"}
        return {"error": f"文件头魔数不是 GGUF（实际为 {data[:4]!r}）"}
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", data, 4)
    if version not in (2, 3):
        return {"error": f"不支持的 GGUF 版本: v{version}"}

    off = 24
    data_len = len(data)
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    scalar_fmts = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }

    def read_str() -> str:
        nonlocal off
        if off + 8 > data_len:
            raise EOFError("truncated string length")
        n = struct.unpack_from("<Q", data, off)[0]
        off += 8
        if n > 10_000_000 or off + n > data_len:
            raise EOFError("truncated string payload")
        s = data[off : off + n].decode("utf-8", errors="replace")
        off += n
        return s

    def read_val(vtype: int) -> Any:
        nonlocal off
        if vtype == 8:
            return read_str()
        if vtype == 9:
            if off + 12 > data_len:
                raise EOFError("truncated array header")
            atype, alen = struct.unpack_from("<IQ", data, off)
            off += 12
            if atype in scalar_sizes:
                skip = scalar_sizes[atype] * alen
                if off + skip > data_len:
                    raise EOFError("truncated scalar array")
                off += skip
                return f"<array[{alen}]>"
            if atype == 8:
                for _ in range(alen):
                    if off + 8 > data_len:
                        raise EOFError("truncated string array")
                    slen = struct.unpack_from("<Q", data, off)[0]
                    off += 8 + slen
                    if off > data_len:
                        raise EOFError("truncated string array item")
                return f"<str_array[{alen}]>"
            raise ValueError(f"unsupported nested array type {atype}")
        if vtype not in scalar_sizes:
            raise ValueError(f"unknown gguf value type {vtype}")
        size = scalar_sizes[vtype]
        if off + size > data_len:
            raise EOFError("truncated scalar")
        val = struct.unpack_from(scalar_fmts[vtype], data, off)[0]
        off += size
        return val

    meta: dict[str, Any] = {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "partial": False,
    }
    for _ in range(min(kv_count, 4096)):
        try:
            key = read_str()
            if off + 4 > data_len:
                meta["partial"] = True
                break
            vtype = struct.unpack_from("<I", data, off)[0]
            off += 4
            val = read_val(vtype)
        except (EOFError, struct.error, ValueError):
            meta["partial"] = True
            break
        if not key.startswith("tokenizer."):
            meta[key] = val
    return meta


def validate_gguf_header(meta: dict[str, Any], *, filename: str = "") -> tuple[bool, str]:
    """Validate parsed GGUF header metadata to reject non-standalone/draft/imatrix/patch/diffusion/split files."""
    if meta.get("error"):
        return False, str(meta["error"])
    label = filename.rsplit("/", 1)[-1] if filename else "GGUF 文件"

    gtype = str(meta.get("general.type") or "").strip().lower()
    if gtype in {"imatrix", "adapter"}:
        return False, f"{label} 的 GGUF 类型为 `{gtype}`（非独立可运行模型权重）"

    split_count = meta.get("split.count")
    if isinstance(split_count, int) and split_count > 1:
        return False, f"{label} 是分片 GGUF（共 {split_count} 片），当前单文件镜像不支持单独加载该分片"

    arch = str(meta.get("general.architecture") or "").strip().lower()
    partial = bool(meta.get("partial"))
    if not arch:
        if not partial:
            return False, f"{label} 缺少 `general.architecture` 元数据（通常是权重补丁 patch / 辅助查找表，不能独立推理）"
    else:
        if arch in _NON_LLM_GGUF_ARCHS or arch.startswith(_NON_LLM_GGUF_ARCH_PREFIXES):
            if arch == "dflash":
                return False, f"{label} 是投机解码草稿头（架构 `{arch}`），不是独立主模型"
            if arch == "clip":
                return False, f"{label} 是视觉投影器（架构 `clip`），不能作为主模型加载"
            return False, f"{label} 是图像/视频扩散等非文本架构（`{arch}`），llama.cpp 无法运行"

    tensor_count = meta.get("tensor_count")
    if isinstance(tensor_count, int):
        if tensor_count <= 4:
            return False, f"{label} 仅包含 {tensor_count} 个张量（辅助表或损坏文件，非完整模型）"
        if arch:
            block_count = meta.get(f"{arch}.block_count")
            if isinstance(block_count, int) and block_count >= 8 and tensor_count < block_count * 2:
                return (
                    False,
                    f"{label} 声明 {block_count} 层但仅含 {tensor_count} 个张量（典型 MTP/Draft 投机草稿头或权重补丁 patch，直接加载会触发 signal 11 崩溃）",
                )
    return True, ""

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
        fetch_limit = max(1, min(limit + (8 if include_gated else 12), 40))
        params: dict[str, Any] = {
            "filter": "gguf",
            "sort": sort,
            "direction": "-1",
            "limit": fetch_limit,
            "expand[]": [
                "gated",
                "downloads",
                "likes",
                "tags",
                "private",
                "disabled",
                "pipeline_tag",
                "library_name",
            ],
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
            pipeline_tag = str(raw.get("pipeline_tag") or "").strip().lower()
            library_name = str(raw.get("library_name") or "").strip().lower()
            if pipeline_tag in _NON_LLM_PIPELINES or library_name == "diffusers":
                continue
            is_gated = bool(raw.get("gated"))
            if is_gated and not include_gated:
                continue
            repo_id = str(raw.get("id") or raw.get("modelId") or "").strip()
            if not repo_id or "/" not in repo_id:
                continue
            tags = [str(t) for t in (raw.get("tags") or []) if isinstance(t, str)]
            tag_set_low = {t.lower() for t in tags}
            if tag_set_low & _NON_LLM_PIPELINES or "diffusers" in tag_set_low:
                continue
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
                if is_auxiliary_gguf(path) or is_fork_only_gguf(path):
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

    def inspect_gguf_header(self, repo_id: str, file_path: str, *, max_bytes: int = 131_072) -> dict[str, Any]:
        """Fetch only the leading header bytes of a remote GGUF via HTTP Range and parse its metadata."""
        owner, _, name = repo_id.partition("/")
        if not owner or not name or not file_path:
            return {"error": f"无效的仓库或文件路径: {repo_id}/{file_path}"}
        url = f"https://huggingface.co/{owner}/{name}/resolve/main/{file_path}"
        headers = {"Range": f"bytes=0-{max(4095, max_bytes - 1)}"}
        with self._client() as client:
            resp = client.get(url, headers=headers, follow_redirects=True)
            if resp.status_code not in (200, 206):
                return {"http_status": resp.status_code, "error": f"HTTP {resp.status_code}"}
            meta = parse_gguf_header(resp.content)
            meta["http_status"] = resp.status_code
            return meta
