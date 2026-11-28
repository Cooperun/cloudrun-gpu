"""Arrow-key & checkbox interactive TUI wizard for `crgpu` (questionary + rich).

Features:
- Rich table previews paired with arrow-key `select` and Space-toggle `checkbox` pickers
- 5-step guided new-model deployment wizard (Catalog/Search -> Quantization/VRAM ->
  Budget/GPU card -> Checkbox options & Auth -> Confirm & Deploy)
- Categorized open-source GGUF presets + live HuggingFace Hub trending & keyword search
- Batch checkbox sleep for stopping multiple Cloud Run services at once
- Injectable `PromptDriver` & `HuggingFaceCatalog` for deterministic testing
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import questionary
from questionary import Choice, Style
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from crgpu.contracts import (
    AuthMode,
    BuildRequest,
    CrGpuEngineProtocol,
    CrGpuError,
    DeployRequest,
    GlobalConfig,
    HourlyBudgetPolicy,
    RunnerType,
    RuntimeState,
)
from crgpu.hf_catalog import (
    CATEGORY_META,
    CatalogModel,
    GgufFileInfo,
    HuggingFaceCatalog,
    ModelCategory,
    estimate_vram_and_gpu,
    format_count,
)
from crgpu.ui import (
    USD_TO_CNY,
    apply_sidecar_overhead,
    get_console,
    render_adopt_result,
    render_budget_exceeded,
    render_build_result,
    render_catalog_table,
    render_config_summary,
    render_deploy_plan,
    render_deploy_result,
    render_error,
    render_gguf_files_table,
    render_guard_ticks,
    render_presets_table,
    render_sleep_result,
    render_status_table,
    render_step_banner,
    render_test_result,
    render_wake_result,
    safe_markup,
)

# ---------------------------------------------------------------------------
# Styling & Sentinels
# ---------------------------------------------------------------------------

WIZARD_STYLE = Style(
    [
        ("qmark", "fg:#22d3ee bold"),
        ("question", "bold"),
        ("answer", "fg:#4ade80 bold"),
        ("pointer", "fg:#22d3ee bold"),
        ("highlighted", "fg:#22d3ee bold"),
        ("selected", "fg:#4ade80"),
        ("disabled", "fg:#71717a italic"),
        ("instruction", "fg:#94a3b8"),
    ]
)

BUDGET_CHOICES: list[tuple[str, float]] = [
    ("$1.20/h (≈¥8.6/h)  — 经济档（L4 24GB 可用）", 1.2),
    ("$2.00/h (≈¥14.4/h) — 推荐档（L4 24GB + RTX Pro 6000 48GB 可用）", 2.0),
    ("$3.50/h (≈¥25.2/h) — 旗舰档（含 RTX Pro 6000 96GB，需配额 >= 80 GiB）", 3.5),
]

_SENTINEL_CHANGE_BUDGET = "__CHANGE_BUDGET__"
_SENTINEL_TOGGLE_ZONAL = "__TOGGLE_ZONAL__"
_SENTINEL_CUSTOM = "__CUSTOM__"
_SENTINEL_HF_CATALOG = "__HF_CATALOG__"
_SENTINEL_HF_SEARCH = "__HF_SEARCH__"
_SENTINEL_HF_CUSTOM = "__HF_CUSTOM__"
_SENTINEL_BACK = "__BACK__"
_SENTINEL_EXIT = "__EXIT__"
_SENTINEL_ALL = "__ALL__"


# ---------------------------------------------------------------------------
# Prompt Driver & Catalog Dependency Injection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChoiceOption:
    title: str
    value: Any
    disabled: str | None = None
    checked: bool = False


class PromptDriver(Protocol):
    def select(self, message: str, choices: list[ChoiceOption]) -> Any: ...
    def checkbox(self, message: str, choices: list[ChoiceOption]) -> list[Any] | None: ...
    def text(self, message: str, *, default: str = "") -> str | None: ...
    def confirm(self, message: str, *, default: bool = False) -> bool | None: ...


class QuestionaryDriver:
    """Real terminal arrow-key & checkbox driver backed by `questionary`."""

    def select(self, message: str, choices: list[ChoiceOption]) -> Any:
        q_choices = [
            Choice(title=c.title, value=c.value, disabled=c.disabled)
            for c in choices
        ]
        try:
            return questionary.select(
                message,
                choices=q_choices,
                use_arrow_keys=True,
                use_shortcuts=False,
                instruction="（↑/↓ 选择，Enter 确认，Ctrl+C 返回）",
                style=WIZARD_STYLE,
            ).ask()
        except KeyboardInterrupt:
            return None

    def checkbox(self, message: str, choices: list[ChoiceOption]) -> list[Any] | None:
        q_choices = [
            Choice(title=c.title, value=c.value, disabled=c.disabled, checked=c.checked)
            for c in choices
        ]
        try:
            return questionary.checkbox(
                message,
                choices=q_choices,
                use_arrow_keys=True,
                instruction="（↑/↓ 移动，空格 Space 勾选/取消，a 全选，Enter 确认）",
                style=WIZARD_STYLE,
            ).ask()
        except KeyboardInterrupt:
            return None

    def text(self, message: str, *, default: str = "") -> str | None:
        try:
            return questionary.text(
                message,
                default=default,
                style=WIZARD_STYLE,
            ).ask()
        except KeyboardInterrupt:
            return None

    def confirm(self, message: str, *, default: bool = False) -> bool | None:
        try:
            return questionary.confirm(
                message,
                default=default,
                style=WIZARD_STYLE,
            ).ask()
        except KeyboardInterrupt:
            return None


_PROMPT_DRIVER: PromptDriver | None = None
_CATALOG_FACTORY: Callable[[GlobalConfig], HuggingFaceCatalog] | None = None


def set_prompt_driver(driver: PromptDriver | None) -> None:
    """Override the interactive prompt driver (used by tests)."""
    global _PROMPT_DRIVER
    _PROMPT_DRIVER = driver


def get_prompt_driver() -> PromptDriver:
    if _PROMPT_DRIVER is not None:
        return _PROMPT_DRIVER
    return QuestionaryDriver()


def set_catalog_factory(factory: Callable[[GlobalConfig], HuggingFaceCatalog] | None) -> None:
    """Override the HuggingFace catalog client factory (used by tests)."""
    global _CATALOG_FACTORY
    _CATALOG_FACTORY = factory


def get_hf_catalog(config: GlobalConfig) -> HuggingFaceCatalog:
    if _CATALOG_FACTORY is not None:
        return _CATALOG_FACTORY(config)
    return HuggingFaceCatalog(proxy_url=config.proxy_url)


def is_interactive_tty() -> bool:
    """Return True when running in a real interactive terminal or with an injected test driver."""
    if _PROMPT_DRIVER is not None:
        return True
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Helpers & Reusable Pickers
# ---------------------------------------------------------------------------


def _parse_positive_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(val) or val <= 0:
        return None
    return val


def _sanitize_service_name(seed: str) -> str:
    clean = re.sub(r"[^a-z0-9-]+", "-", seed.lower()).strip("-")
    if not clean or not clean[0].isalpha():
        clean = f"m-{clean}" if clean else "gpu-model"
    return clean[:49].rstrip("-")


def pick_hourly_budget(
    driver: PromptDriver,
    *,
    default_cap: float = 2.0,
) -> float | None:
    """Arrow-key hourly spend cap selector with custom USD input."""
    choices: list[ChoiceOption] = []
    seen: set[float] = set()
    for label, val in BUDGET_CHOICES:
        choices.append(ChoiceOption(title=label, value=val))
        seen.add(val)
    if default_cap not in seen and math.isfinite(default_cap) and default_cap > 0:
        choices.insert(
            0,
            ChoiceOption(
                title=f"${default_cap:.2f}/h (≈¥{default_cap * USD_TO_CNY:.1f}/h) — 当前全局默认上限",
                value=default_cap,
            ),
        )
    choices.append(ChoiceOption(title="✏️ 自定义小时账单上限 (USD/h)...", value=_SENTINEL_CUSTOM))
    choices.append(ChoiceOption(title="↩️ 返回", value=_SENTINEL_BACK))

    picked = driver.select("请设定小时账单硬上限 (USD/h)：", choices)
    if picked is None or picked == _SENTINEL_BACK:
        return None
    if picked == _SENTINEL_CUSTOM:
        while True:
            raw = driver.text("输入小时账单上限 (USD/h，例如 1.80)：", default=f"{default_cap:.2f}")
            if raw is None:
                return None
            val = _parse_positive_float(raw)
            if val is not None:
                return val
            get_console().print("[red]请输入大于 0 的有限数字（如 1.50 或 2.00）。[/red]")
    return float(picked)


def pick_gpu_with_budget(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    max_hourly_usd: float,
    zonal: bool = False,
    max_instances: int = 1,
    sidecar: bool = False,
    required_vram_gb: float = 0.0,
    recommended_gpu: str = "",
) -> tuple[str, float, bool] | None:
    """Table-backed arrow-key GPU card selector with live hourly budget, quota & VRAM guidance."""
    console = get_console()
    cfg = engine.load_config()
    cur_cap = max_hourly_usd
    cur_zonal = zonal

    while True:
        presets = engine.list_presets()
        estimates: dict[str, Any] = {}
        choices: list[ChoiceOption] = []

        for preset in presets:
            est = engine.estimate_cost(
                preset.id,
                max_instances=max_instances,
                zonal_redundancy=cur_zonal,
            )
            if sidecar:
                est = apply_sidecar_overhead(est)
            estimates[preset.id] = est

            hourly = est.max_total_usd_per_hour
            cny = hourly * USD_TO_CNY
            mem_needed = (preset.memory_gi + (0.5 if sidecar else 0.0)) * max_instances
            over_budget = hourly > cur_cap + 1e-9
            over_quota = mem_needed > cfg.regional_memory_quota_gi + 1e-9
            tight_vram = required_vram_gb > 0 and required_vram_gb > preset.vram_gb

            rec_badge = " ⭐推荐" if recommended_gpu and preset.id == recommended_gpu else ""
            vram_badge = f" ⚠显存偏紧(需~{required_vram_gb:.0f}GB)" if tight_vram else ""

            title = (
                f"{preset.id:<12} | {preset.label:<21} | "
                f"{preset.cpu:>2} vCPU / {preset.memory_gi:>2} GiB | "
                f"${hourly:.2f}/h (≈¥{cny:.1f}/h){rec_badge}{vram_badge}"
            )
            if over_budget:
                diff = hourly - cur_cap
                choices.append(
                    ChoiceOption(
                        title=f"❌ {title}",
                        value=preset.id,
                        disabled=f"超出 ${cur_cap:.2f}/h 上限 (+${diff:.2f}/h)",
                    )
                )
            elif over_quota:
                choices.append(
                    ChoiceOption(
                        title=f"⚠  {title}",
                        value=preset.id,
                        disabled=f"需 {mem_needed:.1f} GiB > 区域配额 {cfg.regional_memory_quota_gi} GiB",
                    )
                )
            else:
                headroom = max(0.0, cur_cap - hourly)
                choices.append(
                    ChoiceOption(
                        title=f"✅ {title} · 余量 ${headroom:.2f}/h",
                        value=preset.id,
                    )
                )

        # Show the Rich aligned comparison table right above the picker
        console.print(
            render_presets_table(
                presets,
                estimates,
                max_hourly_usd=cur_cap,
                zonal=cur_zonal,
                max_instances=max_instances,
                sidecar=sidecar,
            )
        )

        choices.append(
            ChoiceOption(
                title=f"💰 调整小时账单上限（当前 ${cur_cap:.2f}/h）...",
                value=_SENTINEL_CHANGE_BUDGET,
            )
        )
        zonal_label = "关闭区域冗余（省 ~36%）" if cur_zonal else "开启 GPU 区域冗余（更高可用）"
        choices.append(ChoiceOption(title=f"🔄 {zonal_label}", value=_SENTINEL_TOGGLE_ZONAL))
        choices.append(ChoiceOption(title="↩️ 返回取消", value=_SENTINEL_BACK))

        mode_hint = "含 Sidecar" if sidecar else "原生容器"
        zonal_hint = "开启冗余" if cur_zonal else "非冗余省36%"
        vram_hint = f" · 预估显存 ~{required_vram_gb:.1f}GB" if required_vram_gb > 0 else ""
        picked = driver.select(
            f"勾选 GPU 卡型 [预算 <= ${cur_cap:.2f}/h · {zonal_hint} · {mode_hint}{vram_hint}]：",
            choices,
        )
        if picked is None or picked == _SENTINEL_BACK:
            return None
        if picked == _SENTINEL_CHANGE_BUDGET:
            new_cap = pick_hourly_budget(driver, default_cap=cur_cap)
            if new_cap is not None:
                cur_cap = new_cap
            continue
        if picked == _SENTINEL_TOGGLE_ZONAL:
            cur_zonal = not cur_zonal
            continue
        return str(picked), cur_cap, cur_zonal


# ---------------------------------------------------------------------------
# HuggingFace Categorized Browser, Live Search & Quantization Picker
# ---------------------------------------------------------------------------


def pick_hf_model_from_catalog(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    initial_category: ModelCategory | None = None,
    initial_query: str = "",
) -> CatalogModel | None:
    """Browse categorized popular open-source GGUF models or live-search HuggingFace Hub."""
    console = get_console()
    cfg = engine.load_config()
    catalog = get_hf_catalog(cfg)

    while True:
        models: list[CatalogModel] = []
        fetched_live = False
        table_title = "开源 GGUF 模型目录"

        if initial_query:
            query = initial_query
            initial_query = ""
            with console.status(f"[cyan]正在实时搜索 HuggingFace GGUF: {safe_markup(query)}...[/cyan]"):
                try:
                    models = catalog.search_models(query, limit=12)
                    fetched_live = True
                    table_title = f"HuggingFace 实时搜索: {query}"
                except Exception as exc:
                    console.print(render_error("HuggingFace 搜索失败", str(exc), hint="请检查网络或代理配置，可改选内置分类预设。"))
                    models = []
        elif initial_category is not None:
            cat = initial_category
            initial_category = None
            label, _, _ = CATEGORY_META[cat]
            with console.status(f"[cyan]正在拉取 {label}（实时热门 + 精选预设）...[/cyan]"):
                models, fetched_live = catalog.list_by_category(cat, limit=10, live=True)
            table_title = label
        else:
            cat_choices = [
                ChoiceOption(title=f"{label:<26} — {guide}", value=cat)
                for cat, (label, _, guide) in CATEGORY_META.items()
            ]
            cat_choices.append(
                ChoiceOption(title="🔍 实时搜索 HuggingFace 任意关键词（如 qwen3 / deepseek / gemma）", value=_SENTINEL_HF_SEARCH)
            )
            cat_choices.append(
                ChoiceOption(title="✏️ 手动输入精确 HuggingFace 仓库名 (owner/repo)...", value=_SENTINEL_HF_CUSTOM)
            )
            cat_choices.append(ChoiceOption(title="↩️ 返回", value=_SENTINEL_BACK))

            picked_cat = driver.select("按模型类型浏览热门开源 GGUF，或实时搜索：", cat_choices)
            if picked_cat is None or picked_cat == _SENTINEL_BACK:
                return None
            if picked_cat == _SENTINEL_HF_SEARCH:
                q = (driver.text("输入 HuggingFace GGUF 搜索关键词（如 qwen3 / coder / vl / abliterated）：") or "").strip()
                if not q:
                    continue
                initial_query = q
                continue
            if picked_cat == _SENTINEL_HF_CUSTOM:
                repo = (driver.text("输入 HuggingFace 仓库 ID (owner/repo)：") or "").strip()
                if not repo or "/" not in repo:
                    console.print("[yellow]格式应为 owner/repo（如 unsloth/Qwen3-14B-GGUF）。[/yellow]")
                    continue
                return CatalogModel(
                    repo_id=repo,
                    title=repo.split("/", 1)[1],
                    category=ModelCategory.GENERAL,
                    description="用户自定义 HuggingFace GGUF 仓库",
                )
            initial_category = ModelCategory(picked_cat)
            continue

        if not models:
            console.print("[yellow]未找到匹配的 GGUF 模型，换个关键词或分类试试。[/yellow]")
            continue

        console.print(render_catalog_table(models, title=table_title, fetched_live=fetched_live))

        model_choices: list[ChoiceOption] = []
        for idx, m in enumerate(models, start=1):
            heat = f"↓{format_count(m.downloads)}" if m.downloads else "⭐精选"
            model_choices.append(
                ChoiceOption(
                    title=f"#{idx:<2} {m.repo_id:<48} | {m.recommended_gpu:<11} | {heat}",
                    value=m,
                )
            )
        model_choices.append(ChoiceOption(title="🔍 换个关键词继续搜索...", value=_SENTINEL_HF_SEARCH))
        model_choices.append(ChoiceOption(title="↩️ 返回分类列表", value=_SENTINEL_BACK))

        picked = driver.select("从上方表格中选择要部署的开源模型：", model_choices)
        if picked is None:
            return None
        if picked == _SENTINEL_BACK:
            continue
        if picked == _SENTINEL_HF_SEARCH:
            q = (driver.text("输入搜索关键词：") or "").strip()
            if q:
                initial_query = q
            continue
        return picked


def pick_gguf_quantization(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    model: CatalogModel,
) -> tuple[GgufFileInfo, GgufFileInfo | None] | None:
    """Inspect real `.gguf` files in a HuggingFace repo, display a VRAM table, and let user pick one."""
    console = get_console()
    cfg = engine.load_config()
    catalog = get_hf_catalog(cfg)

    weights: list[GgufFileInfo] = []
    mmprojs: list[GgufFileInfo] = []
    with console.status(f"[cyan]正在解析仓库 {safe_markup(model.repo_id)} 的 GGUF 量化文件与精确体积...[/cyan]"):
        try:
            weights, mmprojs = catalog.inspect_repo_ggufs(model.repo_id)
        except Exception as exc:
            console.print(f"[yellow]⚠ 实时拉取文件列表失败（{safe_markup(str(exc))}），回退至预设/手动文件名。[/yellow]")

    if not weights:
        default_file = model.default_gguf or ""
        raw_gguf = (driver.text("输入仓库内的 GGUF 文件名（如 model-Q6_K.gguf）：", default=default_file) or "").strip()
        if not raw_gguf:
            return None
        est_vram, rec_gpu = estimate_vram_and_gpu(16.0 if model.recommended_gpu == "l4-24g" else 24.0)
        fallback = GgufFileInfo(
            path=raw_gguf,
            size_bytes=0,
            size_gb=0.0,
            quant_label="GGUF",
            is_mmproj=False,
            is_split=False,
            estimated_vram_gb=est_vram,
            recommended_gpu=model.recommended_gpu or rec_gpu,
            storage_usd_per_month=0.0,
        )
        fallback_mm = (
            GgufFileInfo(
                path=model.default_mmproj,
                size_bytes=0,
                size_gb=0.9,
                quant_label="mmproj",
                is_mmproj=True,
                is_split=False,
                estimated_vram_gb=1.2,
                recommended_gpu="l4-24g",
                storage_usd_per_month=0.09,
            )
            if model.default_mmproj
            else None
        )
        return fallback, fallback_mm

    shown = weights[:12]
    console.print(render_gguf_files_table(model.repo_id, weights, mmprojs, limit=12))

    q_choices: list[ChoiceOption] = []
    for idx, f in enumerate(shown, start=1):
        rec_mark = " ⭐" if model.default_gguf and f.path == model.default_gguf else ""
        q_choices.append(
            ChoiceOption(
                title=(
                    f"#{idx:<2} {f.quant_label:<12} | {f.size_gb:>6.2f} GB | "
                    f"预估显存 ~{f.estimated_vram_gb:>4.1f} GB | 推荐 {f.recommended_gpu:<11} | "
                    f"AR ~${f.storage_usd_per_month:.2f}/月{rec_mark}"
                ),
                value=f,
            )
        )
    q_choices.append(ChoiceOption(title="↩️ 返回重新选模型", value=_SENTINEL_BACK))

    picked = driver.select("从上方表格中选择要打包的量化精度档位：", q_choices)
    if picked is None or picked == _SENTINEL_BACK:
        return None
    best_mmproj = mmprojs[0] if mmprojs else None
    return picked, best_mmproj


def pick_model_source(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
) -> dict[str, Any] | None:
    """Step 1 source selector with table preview of discovered local/AR images + HF catalog/search."""
    console = get_console()
    discovered: list[dict[str, Any]] = []
    list_fn = getattr(engine, "list_available_images", None)
    if callable(list_fn):
        with console.status("[cyan]正在发现 Artifact Registry 与本地已纳管镜像...[/cyan]"):
            try:
                discovered = list_fn(include_remote=True)
            except Exception:
                discovered = []

    if discovered:
        tbl = Table(title="已有可秒启 Zstd 镜像（无需重打，约 30 秒拉起）", header_style="bold cyan")
        tbl.add_column("#", justify="right", style="dim")
        tbl.add_column("来源", no_wrap=True)
        tbl.add_column("镜像短名", style="bold")
        tbl.add_column("体积", justify="right", no_wrap=True)
        tbl.add_column("AR 月存储", justify="right", no_wrap=True)
        for i, item in enumerate(discovered, start=1):
            gb = float(item.get("size_gb") or 0.0)
            mo = max(0.0, gb - 0.5) * 0.10 if gb > 0 else 0.0
            tbl.add_row(
                str(i),
                "已纳管" if item.get("source") == "managed" else "AR 仓库",
                safe_markup(str(item.get("short_name", item["image"]))),
                f"{gb:.2f} GB" if gb > 0 else "-",
                f"${mo:.2f}/月" if gb > 0 else "-",
            )
        console.print(tbl)

    choices: list[ChoiceOption] = []
    for item in discovered:
        size_gb = float(item.get("size_gb") or 0.0)
        monthly = max(0.0, size_gb - 0.5) * 0.10 if size_gb > 0 else 0.0
        size_note = f"{size_gb:.1f} GB · ~${monthly:.2f}/月" if size_gb > 0 else "体积待查"
        tag = "已纳管" if item.get("source") == "managed" else "AR镜像"
        choices.append(
            ChoiceOption(
                title=f"📦 [{tag}] {item.get('short_name', item['image'])}  ({size_note}) — 30秒秒启",
                value={"mode": "image", **item},
            )
        )

    choices.append(
        ChoiceOption(
            title="🔥 浏览热门开源 GGUF 模型（按推理/代码/多模态/去审查/轻量分类，实时拉取）",
            value={"mode": _SENTINEL_HF_CATALOG},
        )
    )
    choices.append(
        ChoiceOption(
            title="🔍 实时搜索 HuggingFace 开源 GGUF 模型（输入任意关键词）",
            value={"mode": _SENTINEL_HF_SEARCH},
        )
    )
    choices.append(
        ChoiceOption(
            title="🐳 手动输入已有容器镜像地址（Artifact Registry / ghcr.io / docker.io）",
            value={"mode": _SENTINEL_CUSTOM},
        )
    )
    choices.append(ChoiceOption(title="↩️ 返回", value=_SENTINEL_BACK))

    picked = driver.select("选择模型来源（新部署推荐按类型浏览或直接搜索 HuggingFace）：", choices)
    if picked is None or picked == _SENTINEL_BACK:
        return None

    mode = picked.get("mode")
    if mode in {"image", _SENTINEL_HF_CATALOG, _SENTINEL_HF_SEARCH}:
        return picked
    if mode == _SENTINEL_CUSTOM:
        uri = driver.text("输入容器镜像地址（如 my-model:q6k 或 ghcr.io/...）：")
        if not uri or not uri.strip():
            return None
        uri = uri.strip()
        short = uri.rsplit("/", 1)[-1]
        return {"mode": "image", "image": uri, "short_name": short, "size_gb": 0.0}
    return None


def pick_managed_service(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    prompt_title: str = "选择要操作的托管模型：",
    allow_all: bool = False,
) -> str | None:
    """Table-backed arrow-key selector for locally managed services."""
    services = engine.list_services()
    if not services:
        get_console().print("[yellow]当前没有已纳管的服务。请先执行「部署新模型」或「纳管已有服务」。[/yellow]")
        return None

    choices: list[ChoiceOption] = []
    if allow_all:
        choices.append(ChoiceOption(title=f"🌐 全部已纳管服务（共 {len(services)} 个）", value=_SENTINEL_ALL))

    for rec in services:
        try:
            est = engine.estimate_cost(
                rec.preset_id,
                max_instances=rec.max_instances,
                zonal_redundancy=not rec.budget.disable_zonal_redundancy,
                storage_gb=rec.storage_gb,
            )
            if rec.auth_mode == AuthMode.SIDECAR:
                est = apply_sidecar_overhead(est)
            rate_str = f"${est.max_total_usd_per_hour:.2f}/h"
        except Exception:
            rate_str = "-"

        icon = {
            RuntimeState.RUNNING: "●",
            RuntimeState.IDLE_ZERO: "◐",
            RuntimeState.SLEEPING: "○",
            RuntimeState.UNKNOWN: "?",
        }.get(rec.state, "?")
        choices.append(
            ChoiceOption(
                title=(
                    f"{icon} {rec.name:<24} | {rec.preset_id:<11} | "
                    f"时价 {rate_str} / 上限 ${rec.budget.max_hourly_usd:.2f}/h | "
                    f"{rec.state.value.upper()}"
                ),
                value=rec.name,
            )
        )
    choices.append(ChoiceOption(title="↩️ 返回", value=_SENTINEL_BACK))

    picked = driver.select(prompt_title, choices)
    if picked is None or picked == _SENTINEL_BACK:
        return None
    return str(picked)


def pick_managed_services_checkbox(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    prompt_title: str = "用空格勾选要批量休眠停费的模型：",
) -> list[str] | None:
    """Table-backed Space-toggle checkbox selector for batch operations (e.g. batch sleep)."""
    console = get_console()
    statuses = engine.status(refresh_live=False)
    if not statuses:
        console.print("[yellow]当前没有已纳管的服务。[/yellow]")
        return None

    console.print(render_status_table(statuses))
    choices: list[ChoiceOption] = []
    for st in statuses:
        rec = st.record
        is_sleeping = st.live_state == RuntimeState.SLEEPING
        choices.append(
            ChoiceOption(
                title=(
                    f"{rec.name:<24} | {rec.preset_id:<11} | "
                    f"${st.cost.max_total_usd_per_hour:.2f}/h | {st.live_state.value.upper()}"
                ),
                value=rec.name,
                disabled="已休眠 ($0/秒)" if is_sleeping else None,
                checked=(not is_sleeping),
            )
        )
    if all(c.disabled for c in choices):
        console.print("[green]所有托管服务均已处于休眠状态（$0/秒），无需操作。[/green]")
        return []
    return driver.checkbox(prompt_title, choices)


# ---------------------------------------------------------------------------
# 5-Step Guided New-Model Deployment Wizard
# ---------------------------------------------------------------------------


def interactive_deploy_flow(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    on_progress: Callable[[str], None] | None = None,
    preselected_model: CatalogModel | None = None,
) -> None:
    """5-step guided deploy wizard with tables, checkbox options, VRAM & hourly budget guardrails."""
    console = get_console()
    cfg = engine.load_config()

    # ------------------------------------------------------------------
    # Step 1/5: Choose Model or Existing Image
    # ------------------------------------------------------------------
    console.print(
        render_step_banner(
            1,
            5,
            "选择开源模型或已有镜像",
            "已有 AR Zstd 镜像可 30 秒秒启；新开源模型可按分类浏览热门或实时搜索 HuggingFace。",
        )
    )
    hf_model: CatalogModel | None = preselected_model
    selected_gguf: GgufFileInfo | None = None
    detected_mmproj: GgufFileInfo | None = None
    image_uri = ""
    default_name = ""
    required_vram_gb = 0.0
    recommended_gpu = ""

    if hf_model is None:
        source = pick_model_source(engine, driver)
        if source is None:
            return
        mode = source.get("mode")
        if mode == _SENTINEL_HF_CATALOG:
            hf_model = pick_hf_model_from_catalog(engine, driver)
            if hf_model is None:
                return
        elif mode == _SENTINEL_HF_SEARCH:
            q = (driver.text("输入 HuggingFace GGUF 搜索关键词（如 qwen3 / deepseek / coder / vl）：") or "").strip()
            if not q:
                return
            hf_model = pick_hf_model_from_catalog(engine, driver, initial_query=q)
            if hf_model is None:
                return
        else:
            image_uri = str(source["image"])
            size_gb = float(source.get("size_gb") or 0.0)
            if size_gb > 0:
                required_vram_gb, recommended_gpu = estimate_vram_and_gpu(size_gb)
            default_name = str(
                source.get("service_name")
                or _sanitize_service_name(str(source.get("short_name", image_uri)).split(":")[0])
            )

    # ------------------------------------------------------------------
    # Step 2/5: Inspect & Select GGUF Quantization (for HuggingFace repos)
    # ------------------------------------------------------------------
    if hf_model is not None:
        console.print(
            render_step_banner(
                2,
                5,
                f"选择量化精度与显存匹配 ({hf_model.repo_id})",
                "实时解析仓库内每个 GGUF 的精确体积、预估显存占用与推荐 GPU 卡型；Q4 省钱、Q6 兼顾高精度。",
            )
        )
        q_pick = pick_gguf_quantization(engine, driver, hf_model)
        if q_pick is None:
            return
        selected_gguf, detected_mmproj = q_pick
        extra_mm = detected_mmproj.size_gb if detected_mmproj else 0.0
        required_vram_gb, recommended_gpu = estimate_vram_and_gpu(selected_gguf.size_gb, extra_gb=extra_mm)
        if selected_gguf.size_gb == 0 and hf_model.recommended_gpu:
            recommended_gpu = hf_model.recommended_gpu
        default_name = _sanitize_service_name(
            hf_model.repo_id.split("/", 1)[1].removesuffix("-GGUF").removesuffix("-gguf")
        )
    else:
        console.print(
            render_step_banner(
                2,
                5,
                "已选定现成容器镜像（跳过 GGUF 构建）",
                f"目标镜像：{image_uri}",
            )
        )

    # ------------------------------------------------------------------
    # Step 3/5: Runner, Auth & Budget-First GPU Selection
    # ------------------------------------------------------------------
    console.print(
        render_step_banner(
            3,
            5,
            "设定小时账单硬上限并选择 GPU 卡型",
            "先定预算，超预算或超区域内存配额的卡型会自动灰掉禁选，同时标出显存推荐档位。",
        )
    )
    if hf_model is not None:
        runner = RunnerType.LLAMA_CPP
    else:
        runner_pick = driver.select(
            "选择推理引擎（Runner）：",
            [
                ChoiceOption(title="llama.cpp (GGUF · Zstd 流式冷启 + 原生 LLAMA_API_KEY，推荐)", value=RunnerType.LLAMA_CPP),
                ChoiceOption(title="vLLM (OpenAI 兼容 · 原生 VLLM_API_KEY)", value=RunnerType.VLLM),
                ChoiceOption(title="SGLang (OpenAI 兼容 · 原生 SGLANG_API_KEY)", value=RunnerType.SGLANG),
                ChoiceOption(title="Ollama (自动挂载 Sidecar Bearer 代理)", value=RunnerType.OLLAMA),
                ChoiceOption(title="Custom 自定义容器镜像", value=RunnerType.CUSTOM),
            ],
        )
        if runner_pick is None:
            return
        runner = RunnerType(runner_pick)

    auth_pick = driver.select(
        "选择服务鉴权方式：",
        [
            ChoiceOption(title="🔐 Bearer API Key（默认，自动生成强随机 Key 写入 macOS Keychain）", value=AuthMode.BEARER),
            ChoiceOption(title="🛡️ Auth Sidecar 代理（双容器 +1 vCPU/+512 MiB，适用无原生 Key 镜像）", value=AuthMode.SIDECAR),
            ChoiceOption(title="☁️ GCP Cloud Run IAM 边缘鉴权（零公网匿名访问）", value=AuthMode.IAM),
        ],
    )
    if auth_pick is None:
        return
    auth_mode = AuthMode(auth_pick)
    auth_upgraded = False
    if auth_mode == AuthMode.BEARER and runner in (RunnerType.OLLAMA, RunnerType.CUSTOM):
        auth_mode = AuthMode.SIDECAR
        auth_upgraded = True
    is_sidecar = auth_mode == AuthMode.SIDECAR

    cap = pick_hourly_budget(driver, default_cap=cfg.default_max_hourly_usd)
    if cap is None:
        return

    gpu_pick = pick_gpu_with_budget(
        engine,
        driver,
        max_hourly_usd=cap,
        zonal=False,
        max_instances=1,
        sidecar=is_sidecar,
        required_vram_gb=required_vram_gb,
        recommended_gpu=recommended_gpu,
    )
    if gpu_pick is None:
        return
    preset_id, resolved_cap, zonal = gpu_pick

    # ------------------------------------------------------------------
    # Step 4/5: Checkbox Feature Toggles + Service Name / Reasoning / Auto-Sleep
    # ------------------------------------------------------------------
    console.print(
        render_step_banner(
            4,
            5,
            "勾选部署功能项与自动休眠策略",
            "用方向键移动、空格 Space 勾选/取消，一键完成多模态、网关同步与防忘关机配置。",
        )
    )
    feature_choices: list[ChoiceOption] = []
    if detected_mmproj is not None:
        mm_mb = detected_mmproj.size_gb * 1000
        feature_choices.append(
            ChoiceOption(
                title=f"👁️ 打包多模态视觉编码器 ({detected_mmproj.path} · {mm_mb:.0f} MB)",
                value="bundle_mmproj",
                checked=True,
            )
        )
    if auth_mode != AuthMode.IAM:
        feature_choices.append(
            ChoiceOption(
                title="🔗 部署后自动注册到 local-new-api 渠道并同步 resman 台账",
                value="register_newapi",
                checked=True,
            )
        )
    if hf_model is not None:
        feature_choices.append(
            ChoiceOption(
                title="🧹 构建完成后自动清理 GCS 暂存权重（避免双份存储费）",
                value="cleanup_gcs",
                checked=True,
            )
        )
    feature_choices.append(
        ChoiceOption(
            title="🛡️ 开启 GPU 区域冗余（+36% 单价，更高可用性）",
            value="zonal",
            checked=zonal,
        )
    )

    checked_features = driver.checkbox("勾选本次部署启用的功能项：", feature_choices)
    if checked_features is None:
        return
    selected_flags = set(checked_features)
    bundle_mmproj = "bundle_mmproj" in selected_flags and detected_mmproj is not None
    register_newapi = "register_newapi" in selected_flags and auth_mode != AuthMode.IAM
    cleanup_gcs = "cleanup_gcs" in selected_flags
    zonal = "zonal" in selected_flags

    name = (driver.text("Cloud Run 服务名（小写字母、数字、连字符）：", default=default_name) or "").strip()
    if not name:
        return

    reasoning_effort = ""
    if runner == RunnerType.LLAMA_CPP:
        re_pick = driver.select(
            "推理思考强度（Reasoning Effort）：",
            [
                ChoiceOption(title="⚡ none（关闭思考，1.5~2s 直出，最省 token）", value="none"),
                ChoiceOption(title="🧠 low（轻量思考，日常推荐）", value="low"),
                ChoiceOption(title="🔬 medium（中等深度思考）", value="medium"),
                ChoiceOption(title="📌 保持模型内置默认（如 Qwen3.8 默认 xhigh）", value=""),
            ],
        )
        if re_pick is None:
            return
        reasoning_effort = str(re_pick)

    sleep_pick = driver.select(
        "自动休眠保护时长（由 `crgpu guard` 强制执行，防忘关机）：",
        [
            ChoiceOption(title="⏱️ 30 分钟后自动休眠（默认）", value=30),
            ChoiceOption(title="⏱️ 15 分钟后自动休眠（极省模式）", value=15),
            ChoiceOption(title="⏱️ 60 分钟后自动休眠", value=60),
            ChoiceOption(title="💰 仅按小时账单上限触发（不限时长）", value=0),
        ],
    )
    if sleep_pick is None:
        return
    auto_sleep = int(sleep_pick)

    # ------------------------------------------------------------------
    # Step 5/5: Budget Validation, Summary Table & Execute
    # ------------------------------------------------------------------
    console.print(
        render_step_banner(
            5,
            5,
            "核对配置与小时账单并执行",
            "先检查是否需要 Cloud Build 构建 Zstd 镜像，再校验小时预算硬限后执行。",
        )
    )
    budget = HourlyBudgetPolicy(
        max_hourly_usd=resolved_cap,
        auto_sleep_minutes=auto_sleep,
        idle_sleep_minutes=10,
        enforce_single_instance=True,
        disable_zonal_redundancy=not zonal,
    )
    estimate = engine.validate_hourly_budget(preset_id, budget, max_instances=1)
    display_estimate = apply_sidecar_overhead(estimate) if is_sidecar else estimate
    preset = engine.get_preset(preset_id)

    build_req: BuildRequest | None = None
    mmproj_container_path = ""
    if hf_model is not None and selected_gguf is not None:
        tag = _sanitize_service_name(selected_gguf.quant_label)
        mm_file = detected_mmproj.path if (bundle_mmproj and detected_mmproj) else None
        build_req = BuildRequest(
            name=name,
            hf_repo=hf_model.repo_id,
            gguf_file=selected_gguf.path,
            mmproj_file=mm_file,
            tag=tag,
            cleanup_gcs=cleanup_gcs,
            dry_run=False,
        )
        image_uri = f"{cfg.region}-docker.pkg.dev/{cfg.project_id}/{cfg.ar_repo}/{name}:{tag}"
        mmproj_container_path = "/models/mmproj.gguf" if mm_file else ""

    req = DeployRequest(
        name=name,
        image=image_uri,
        preset_id=preset_id,
        budget=budget,
        runner=runner,
        auth_mode=auth_mode,
        model_alias=name,
        model_path="/models/model.gguf" if build_req else "",
        mmproj_path=mmproj_container_path,
        reasoning_effort=reasoning_effort,
        max_instances=1,
        register_new_api=register_newapi,
        sync_resman=register_newapi,
        dry_run=False,
    )

    console.print(render_deploy_plan(req, display_estimate, preset, auth_upgraded_from_bearer=auth_upgraded))

    confirm_label = "构建 Zstd 镜像并部署到 Cloud Run" if build_req else "立即部署到 Cloud Run"
    confirm_action = driver.select(
        "确认以上配置与小时账单上限：",
        [
            ChoiceOption(title="👁️ 先预览脱敏 YAML (Dry-Run，0 费用)", value="dry_run"),
            ChoiceOption(title=f"🚀 确认无误，{confirm_label}", value="deploy"),
            ChoiceOption(title="❌ 取消", value=_SENTINEL_BACK),
        ],
    )
    if confirm_action is None or confirm_action == _SENTINEL_BACK:
        console.print("[yellow]已取消部署。[/yellow]")
        return

    is_dry = confirm_action == "dry_run"
    if build_req is not None:
        build_req.dry_run = is_dry
        b_res = engine.build_image(build_req, on_progress=on_progress)
        console.print(render_build_result(b_res))
        if b_res.status not in {"SUCCESS", "DRY_RUN"}:
            console.print(render_error("Zstd 镜像构建失败", f"构建状态: {b_res.status}，已中止后续 Cloud Run 部署。"))
            return
        req.image = b_res.image_uri

    req.dry_run = is_dry
    result = engine.deploy(req, on_progress=on_progress)
    console.print(render_deploy_result(result))


# ---------------------------------------------------------------------------
# Supporting Flows & Root Interactive Console
# ---------------------------------------------------------------------------


def _render_dashboard_banner(engine: CrGpuEngineProtocol) -> None:
    cfg = engine.load_config()
    services = engine.list_services()
    running = sum(1 for s in services if s.state == RuntimeState.RUNNING)
    sleeping = sum(1 for s in services if s.state == RuntimeState.SLEEPING)
    total_gb = sum(s.storage_gb for s in services)
    monthly_usd = max(0.0, total_gb - 0.5) * 0.10 if total_gb > 0 else 0.0

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", no_wrap=True)
    grid.add_column()
    grid.add_row("GCP 项目 / 区域", f"{safe_markup(cfg.project_id)}  ({safe_markup(cfg.region)})")
    grid.add_row(
        "默认小时上限",
        f"[bold green]${cfg.default_max_hourly_usd:.2f}/h[/bold green] "
        f"(≈¥{cfg.default_max_hourly_usd * USD_TO_CNY:.1f}/h)  ·  "
        f"区域内存配额 {cfg.regional_memory_quota_gi} GiB",
    )
    grid.add_row(
        "已纳管模型",
        f"共 [bold]{len(services)}[/bold] 个（已部署 {running} / 已休眠 {sleeping}）  ·  "
        f"AR 镜像 {total_gb:.1f} GB（≈${monthly_usd:.2f}/月）",
    )
    get_console().print(
        Panel(
            grid,
            title="[bold cyan]crgpu · Cloud Run GPU 交互控制台[/bold cyan]",
            subtitle="[dim]↑/↓ 方向键选择 · 空格勾选多选 · 全程零明文密钥[/dim]",
            border_style="cyan",
            expand=False,
        )
    )


def interactive_budget_explorer(engine: CrGpuEngineProtocol, driver: PromptDriver) -> None:
    """Interactive budget & card comparison calculator."""
    cfg = engine.load_config()
    cap = pick_hourly_budget(driver, default_cap=cfg.default_max_hourly_usd)
    if cap is None:
        return
    zonal_choice = driver.select(
        "GPU 区域冗余模式：",
        [
            ChoiceOption(title="💰 非区域冗余（默认推荐，GPU 便宜 ~36%）", value=False),
            ChoiceOption(title="🛡️ 开启区域冗余（更高可用，GPU 单价更高）", value=True),
        ],
    )
    if zonal_choice is None:
        return
    presets = engine.list_presets()
    estimates = {
        p.id: engine.estimate_cost(p.id, max_instances=1, zonal_redundancy=bool(zonal_choice))
        for p in presets
    }
    get_console().print(
        render_presets_table(
            presets,
            estimates,
            max_hourly_usd=cap,
            zonal=bool(zonal_choice),
        )
    )


def interactive_build_flow(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[str, str, str] | None:
    """Interactive HF GGUF -> Zstd OCI build wizard backed by live catalog & quantization table."""
    console = get_console()
    model = pick_hf_model_from_catalog(engine, driver)
    if model is None:
        return None
    q_pick = pick_gguf_quantization(engine, driver, model)
    if q_pick is None:
        return None
    gguf, mmproj = q_pick

    default_name = _sanitize_service_name(
        model.repo_id.split("/", 1)[1].removesuffix("-GGUF").removesuffix("-gguf")
    )
    name = (driver.text("镜像/产物短名（小写字母数字连字符）：", default=default_name) or default_name).strip()
    tag = (driver.text("镜像 Tag：", default=_sanitize_service_name(gguf.quant_label)) or "latest").strip()

    mm_file: str | None = None
    if mmproj is not None:
        use_mm = driver.confirm(f"同时打包多模态视觉文件 {mmproj.path} ({mmproj.size_gb * 1000:.0f} MB)？", default=True)
        if use_mm:
            mm_file = mmproj.path

    action = driver.select(
        f"确认构建 {name}:{tag} ({model.repo_id} / {gguf.path})：",
        [
            ChoiceOption(title="👁️ 先预览 Cloud Build Zstd YAML (Dry-Run)", value="dry_run"),
            ChoiceOption(title="🚀 正式提交云端 Cloud Build 构建（E2_HIGHCPU_8 · ~$0.0156/分）", value="build"),
            ChoiceOption(title="↩️ 取消", value=_SENTINEL_BACK),
        ],
    )
    if action is None or action == _SENTINEL_BACK:
        return None

    req = BuildRequest(
        name=name,
        hf_repo=model.repo_id,
        gguf_file=gguf.path,
        mmproj_file=mm_file,
        tag=tag,
        dry_run=(action == "dry_run"),
    )
    res = engine.build_image(req, on_progress=on_progress)
    console.print(render_build_result(res))
    if res.status == "SUCCESS":
        return name, res.image_uri, ("/models/mmproj.gguf" if mm_file else "")
    return None


def run_main_menu(
    engine: CrGpuEngineProtocol,
    *,
    driver: PromptDriver | None = None,
    on_progress: Callable[[str], None] | None = None,
    run_guard_fn: Callable[..., None] | None = None,
) -> None:
    """Interactive root dashboard & arrow-key action loop (`crgpu` / `crgpu menu`)."""
    drv = driver or get_prompt_driver()
    console = get_console()

    while True:
        _render_dashboard_banner(engine)
        action = drv.select(
            "请选择操作：",
            [
                ChoiceOption(title="🚀 引导式部署新模型（5 步向导：选模型 → 选量化 → 预算选卡 → 勾选功能 → 部署）", value="deploy"),
                ChoiceOption(title="🔥 热门开源模型目录 & HuggingFace 实时搜索（按分类浏览并一键部署）", value="catalog"),
                ChoiceOption(title="📊 预算 & 卡型计算器（按小时预算对比可选 GPU 与月存储费）", value="presets"),
                ChoiceOption(title="⚡ 唤醒模型 (wake / wake --watch)", value="wake"),
                ChoiceOption(title="💤 勾选批量休眠停费 (sleep，支持空格多选停机)", value="sleep"),
                ChoiceOption(title="📋 查看全部托管服务状态与消费 (status)", value="status"),
                ChoiceOption(title="🛡️ 启动小时账单看门狗 (guard)", value="guard"),
                ChoiceOption(title="🧪 端到端测试模型 (test：/health + 401 + 对话测速)", value="test"),
                ChoiceOption(title="📦 仅构建 Zstd 镜像 (build)", value="build"),
                ChoiceOption(title="📥 纳管线上 Cloud Run 服务 (adopt)", value="adopt"),
                ChoiceOption(title="⚙️ 全局配置向导 (init)", value="init"),
                ChoiceOption(title="🚪 退出", value=_SENTINEL_EXIT),
            ],
        )
        if action is None or action == _SENTINEL_EXIT:
            console.print("[dim]已退出 crgpu 交互控制台。[/dim]")
            return

        try:
            if action == "deploy":
                interactive_deploy_flow(engine, drv, on_progress=on_progress)
            elif action == "catalog":
                picked_model = pick_hf_model_from_catalog(engine, drv)
                if picked_model is not None:
                    go = drv.confirm(f"直接进入 {picked_model.repo_id} 的 5 步引导式部署？", default=True)
                    if go:
                        interactive_deploy_flow(
                            engine,
                            drv,
                            on_progress=on_progress,
                            preselected_model=picked_model,
                        )
            elif action == "presets":
                interactive_budget_explorer(engine, drv)
            elif action == "status":
                mode = drv.select(
                    "状态刷新方式：",
                    [
                        ChoiceOption(title="⚡ 仅读本地缓存（--offline，瞬时返回）", value="offline"),
                        ChoiceOption(title="☁️ 实时查询 Cloud Run 控制面（不唤醒 GPU）", value="live"),
                    ],
                )
                if mode is not None:
                    statuses = engine.status(refresh_live=(mode == "live"))
                    console.print(render_status_table(statuses))
            elif action == "wake":
                svc = pick_managed_service(engine, drv, prompt_title="选择要唤醒的模型：")
                if svc:
                    watch_mode = drv.select(
                        f"如何唤醒 {svc}？",
                        [
                            ChoiceOption(title="⚡ 仅唤醒并等待 /health 就绪", value="wake"),
                            ChoiceOption(title="🛡️ 唤醒后自动挂载小时账单看门狗 (wake --watch)", value="watch"),
                            ChoiceOption(title="↩️ 取消", value=_SENTINEL_BACK),
                        ],
                    )
                    if watch_mode in {"wake", "watch"}:
                        res = engine.wake(svc, timeout_seconds=180, on_progress=on_progress)
                        console.print(render_wake_result(res))
                        if watch_mode == "watch" and (res.ready or res.redeployed) and run_guard_fn is not None:
                            run_guard_fn(engine, name=svc, once=False, interval=30, json_output=False)
            elif action == "sleep":
                selected = pick_managed_services_checkbox(engine, drv)
                if selected:
                    disable_ch = drv.confirm("同时在 local-new-api 禁用所选服务的渠道？", default=False)
                    if disable_ch is not None:
                        ok = drv.confirm(
                            f"确认立即休眠停费以下 {len(selected)} 个服务（{', '.join(selected)}）？",
                            default=True,
                        )
                        if ok:
                            for svc in selected:
                                res = engine.sleep(svc, disable_new_api_channel=bool(disable_ch), on_progress=on_progress)
                                console.print(render_sleep_result(res))
            elif action == "guard":
                svc = pick_managed_service(engine, drv, prompt_title="选择看门狗监控范围：", allow_all=True)
                if svc:
                    target = None if svc == _SENTINEL_ALL else svc
                    gmode = drv.select(
                        "看门狗运行模式：",
                        [
                            ChoiceOption(title="🔍 单次检查 (--once)", value="once"),
                            ChoiceOption(title="🔄 持续看守（每 30s 检查，超限自动 sleep，Ctrl+C 退出）", value="loop"),
                        ],
                    )
                    if gmode == "once":
                        ticks = engine.guard_once(name=target, on_progress=on_progress)
                        console.print(render_guard_ticks(ticks))
                    elif gmode == "loop" and run_guard_fn is not None:
                        run_guard_fn(engine, name=target, once=False, interval=30, json_output=False)
            elif action == "test":
                svc = pick_managed_service(engine, drv, prompt_title="选择要端到端测试的模型：")
                if svc:
                    route = drv.select(
                        "测试链路：",
                        [
                            ChoiceOption(title="🌐 经 local-new-api 网关测试（推荐，验证完整调用链）", value=True),
                            ChoiceOption(title="🎯 直连 Cloud Run 端点测试", value=False),
                        ],
                    )
                    if route is not None:
                        rec = engine.get_service(svc)
                        res = engine.test_service(svc, via_new_api=bool(route))
                        console.print(render_test_result(res, auth_mode=rec.auth_mode))
            elif action == "build":
                interactive_build_flow(engine, drv, on_progress=on_progress)
            elif action == "adopt":
                svc_name = (drv.text("输入已线上运行的 Cloud Run 服务名：") or "").strip()
                if svc_name:
                    cap = pick_hourly_budget(drv, default_cap=engine.load_config().default_max_hourly_usd)
                    if cap is not None:
                        gp = pick_gpu_with_budget(engine, drv, max_hourly_usd=cap)
                        if gp is not None:
                            preset_id, resolved_cap, _ = gp
                            ref = (
                                drv.text(
                                    "Keychain 凭据引用（如 keychain://resman/api/crgpu-xxx）：",
                                    default=f"keychain://resman/api/crgpu-{svc_name}",
                                )
                                or ""
                            ).strip()
                            if ref:
                                rec = engine.adopt(
                                    svc_name,
                                    preset_id=preset_id,
                                    max_hourly_usd=resolved_cap,
                                    secret_ref=ref,
                                )
                                est = engine.estimate_cost(
                                    rec.preset_id,
                                    max_instances=rec.max_instances,
                                    zonal_redundancy=not rec.budget.disable_zonal_redundancy,
                                    storage_gb=rec.storage_gb,
                                )
                                console.print(render_adopt_result(rec, est))
            elif action == "init":
                cfg = engine.load_config()
                proj = (drv.text("GCP Project ID：", default=cfg.project_id) or cfg.project_id).strip()
                reg = (drv.text("GCP 区域：", default=cfg.region) or cfg.region).strip()
                proxy = (drv.text("可选代理地址（如 http://127.0.0.1:7890，留空直连）：", default=cfg.proxy_url) or "").strip()
                cap = pick_hourly_budget(drv, default_cap=cfg.default_max_hourly_usd)
                if cap is not None:
                    new_cfg = GlobalConfig(
                        project_id=proj,
                        project_number=cfg.project_number,
                        region=reg,
                        ar_repo=cfg.ar_repo,
                        ghcr_proxy_repo=cfg.ghcr_proxy_repo,
                        staging_bucket=cfg.staging_bucket,
                        service_account=cfg.service_account,
                        gcloud_bin=cfg.gcloud_bin,
                        gcloud_python=cfg.gcloud_python,
                        proxy_url=proxy,
                        regional_memory_quota_gi=cfg.regional_memory_quota_gi,
                        billing_hard_cap_name=cfg.billing_hard_cap_name,
                        new_api_url=cfg.new_api_url,
                        new_api_creds_file=cfg.new_api_creds_file,
                        new_api_gateway_env=cfg.new_api_gateway_env,
                        resman_project_dir=cfg.resman_project_dir,
                        default_max_hourly_usd=cap,
                    )
                    path = engine.save_config(new_cfg)
                    console.print(render_config_summary(new_cfg, saved_path=path))
        except CrGpuError as exc:
            if hasattr(exc, "estimated_hourly_usd") and hasattr(exc, "max_hourly_usd"):
                console.print(render_budget_exceeded(exc))  # type: ignore[arg-type]
            else:
                console.print(render_error("操作失败", str(exc)))
        except Exception as exc:
            console.print(render_error(f"未预期错误 ({type(exc).__name__})", str(exc)))
