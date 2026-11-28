"""Arrow-key interactive TUI wizard for `crgpu` (powered by questionary + rich).

Provides menu-driven GPU preset selection with live hourly budget filtering,
model/image discovery, one-key wake/sleep/guard/test flows, and clean
dependency injection (`PromptDriver`) for deterministic automated testing.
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
    CostEstimate,
    CrGpuEngineProtocol,
    CrGpuError,
    DeployRequest,
    GlobalConfig,
    GpuPreset,
    HourlyBudgetPolicy,
    RunnerType,
    RuntimeState,
    ServiceRecord,
)
from crgpu.ui import (
    USD_TO_CNY,
    apply_sidecar_overhead,
    get_console,
    mask_secret_ref,
    render_adopt_result,
    render_budget_exceeded,
    render_build_result,
    render_config_summary,
    render_deploy_plan,
    render_deploy_result,
    render_error,
    render_guard_ticks,
    render_presets_table,
    render_sleep_result,
    render_status_table,
    render_test_result,
    render_wake_result,
    safe_markup,
)

# ---------------------------------------------------------------------------
# Styling & Curated Presets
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

CURATED_HF_MODELS: list[dict[str, str]] = [
    {
        "label": "Qwen3.8-27B-Abliterated (UD-Q6_K_XL · 24.8 GB + mmproj 多模态 · 推荐 48GB 显存)",
        "name": "qwen38-27b-abliterated",
        "hf_repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        "gguf_file": "Huihui-Qwen3.8-27B-abliterated-UD-Q6_K_XL.gguf",
        "mmproj_file": "mmproj-model-bf16.gguf",
        "tag": "q6k",
        "recommended_gpu": "rtx6000-48g",
    },
    {
        "label": "Qwen3.8-27B-Abliterated (UD-Q4_K_XL · ~16 GB · 24GB L4 可跑)",
        "name": "qwen38-27b-q4",
        "hf_repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        "gguf_file": "Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf",
        "mmproj_file": "",
        "tag": "q4k",
        "recommended_gpu": "l4-24g",
    },
]

_SENTINEL_CHANGE_BUDGET = "__CHANGE_BUDGET__"
_SENTINEL_TOGGLE_ZONAL = "__TOGGLE_ZONAL__"
_SENTINEL_CUSTOM = "__CUSTOM__"
_SENTINEL_HF_BUILD = "__HF_BUILD__"
_SENTINEL_BACK = "__BACK__"
_SENTINEL_EXIT = "__EXIT__"
_SENTINEL_ALL = "__ALL__"


# ---------------------------------------------------------------------------
# Prompt Driver Abstraction (real questionary + injectable test double)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChoiceOption:
    title: str
    value: Any
    disabled: str | None = None


class PromptDriver(Protocol):
    def select(self, message: str, choices: list[ChoiceOption]) -> Any: ...
    def text(self, message: str, *, default: str = "") -> str | None: ...
    def confirm(self, message: str, *, default: bool = False) -> bool | None: ...


class QuestionaryDriver:
    """Real terminal arrow-key driver backed by `questionary`."""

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
                instruction="（↑/↓ 方向键选择，Enter 确认，Ctrl+C 返回）",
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


def set_prompt_driver(driver: PromptDriver | None) -> None:
    """Override the interactive prompt driver (used by tests)."""
    global _PROMPT_DRIVER
    _PROMPT_DRIVER = driver


def get_prompt_driver() -> PromptDriver:
    if _PROMPT_DRIVER is not None:
        return _PROMPT_DRIVER
    return QuestionaryDriver()


def is_interactive_tty() -> bool:
    """Return True when running in a real interactive terminal or with an injected test driver."""
    if _PROMPT_DRIVER is not None:
        return True
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Reusable Pickers (Budget / GPU / Model / Service)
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

    picked = driver.select("请先设定小时账单硬上限 (USD/h)：", choices)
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
) -> tuple[str, float, bool] | None:
    """Interactive arrow-key GPU card selector that greys out over-budget or over-quota cards.

    Allows adjusting the hourly budget or toggling zonal redundancy inline until the user
    picks a valid card or cancels.
    Returns `(preset_id, resolved_max_hourly_usd, resolved_zonal)` or `None` if cancelled.
    """
    cfg = engine.load_config()
    cur_cap = max_hourly_usd
    cur_zonal = zonal

    while True:
        presets = engine.list_presets()
        choices: list[ChoiceOption] = []
        for preset in presets:
            est = engine.estimate_cost(
                preset.id,
                max_instances=max_instances,
                zonal_redundancy=cur_zonal,
            )
            if sidecar:
                est = apply_sidecar_overhead(est)

            hourly = est.max_total_usd_per_hour
            cny = hourly * USD_TO_CNY
            mem_needed = (preset.memory_gi + (0.5 if sidecar else 0.0)) * max_instances
            over_budget = hourly > cur_cap + 1e-9
            over_quota = mem_needed > cfg.regional_memory_quota_gi + 1e-9

            title = (
                f"{preset.id:<12} | {preset.label:<21} | "
                f"{preset.cpu:>2} vCPU / {preset.memory_gi:>2} GiB | "
                f"${hourly:.2f}/h (≈¥{cny:.1f}/h)"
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

        choices.append(
            ChoiceOption(
                title=f"💰 调整小时账单上限（当前 ${cur_cap:.2f}/h）...",
                value=_SENTINEL_CHANGE_BUDGET,
            )
        )
        zonal_label = "关闭区域冗余（省 ~36%）" if cur_zonal else "开启 GPU 区域冗余（更高可用）"
        choices.append(
            ChoiceOption(
                title=f"🔄 {zonal_label}",
                value=_SENTINEL_TOGGLE_ZONAL,
            )
        )
        choices.append(ChoiceOption(title="↩️ 返回取消", value=_SENTINEL_BACK))

        mode_hint = "含 Sidecar (+1 vCPU/+512 MiB)" if sidecar else "原生容器"
        zonal_hint = "开启冗余" if cur_zonal else "非冗余省36%"
        picked = driver.select(
            f"选择 GPU 卡型 [预算 <= ${cur_cap:.2f}/h · {max_instances} 实例 · {zonal_hint} · {mode_hint}]：",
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


def pick_model_source(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
) -> dict[str, Any] | None:
    """Arrow-key selector for existing AR/managed images, custom image URI, or HF build."""
    console = get_console()
    discovered: list[dict[str, Any]] = []
    list_fn = getattr(engine, "list_available_images", None)
    if callable(list_fn):
        with console.status("[cyan]正在发现 Artifact Registry 与本地已纳管镜像...[/cyan]"):
            try:
                discovered = list_fn(include_remote=True)
            except Exception:
                discovered = []

    choices: list[ChoiceOption] = []
    for item in discovered:
        size_gb = float(item.get("size_gb") or 0.0)
        monthly = max(0.0, size_gb - 0.5) * 0.10 if size_gb > 0 else 0.0
        size_note = f"{size_gb:.1f} GB · ~${monthly:.2f}/月" if size_gb > 0 else "体积待查询"
        tag = "已有纳管" if item.get("source") == "managed" else "AR 镜像"
        choices.append(
            ChoiceOption(
                title=f"📦 [{tag}] {item.get('short_name', item['image'])}  ({size_note}) — 约 30s 拉起",
                value={"mode": "image", **item},
            )
        )

    choices.append(
        ChoiceOption(
            title="🐳 手动输入容器镜像地址（Artifact Registry / ghcr.io / docker.io）",
            value={"mode": _SENTINEL_CUSTOM},
        )
    )
    choices.append(
        ChoiceOption(
            title="🤗 从 HuggingFace GGUF 现打 Zstd 镜像并部署（支持预设模板）",
            value={"mode": _SENTINEL_HF_BUILD},
        )
    )
    choices.append(ChoiceOption(title="↩️ 返回", value=_SENTINEL_BACK))

    picked = driver.select("选择要部署的模型 / 容器镜像来源：", choices)
    if picked is None or picked == _SENTINEL_BACK:
        return None

    mode = picked.get("mode")
    if mode == "image":
        return picked
    if mode == _SENTINEL_CUSTOM:
        uri = driver.text("输入容器镜像地址（如 my-model:q6k 或 ghcr.io/...）：")
        if not uri or not uri.strip():
            return None
        uri = uri.strip()
        short = uri.rsplit("/", 1)[-1]
        return {"mode": "image", "image": uri, "short_name": short, "size_gb": 0.0}
    if mode == _SENTINEL_HF_BUILD:
        return {"mode": "hf_build"}
    return None


def pick_managed_service(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    prompt_title: str = "选择要操作的托管模型：",
    allow_all: bool = False,
) -> str | None:
    """Arrow-key selector for locally managed services. Returns service name, `_SENTINEL_ALL`, or `None`."""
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


# ---------------------------------------------------------------------------
# Interactive Flows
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
            subtitle="[dim]↑/↓ 方向键选择 · 全程零明文密钥[/dim]",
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
    """Interactive HF GGUF -> Zstd OCI build wizard. Returns `(name, image_uri, mmproj_path)` if built."""
    console = get_console()
    choices = [
        ChoiceOption(title=f"⭐ {m['label']}", value=m)
        for m in CURATED_HF_MODELS
    ]
    choices.append(ChoiceOption(title="✏️ 自定义 HuggingFace 仓库与 GGUF 文件名...", value=_SENTINEL_CUSTOM))
    choices.append(ChoiceOption(title="↩️ 返回", value=_SENTINEL_BACK))

    picked = driver.select("选择要构建 Zstd 镜像的 HuggingFace 模型：", choices)
    if picked is None or picked == _SENTINEL_BACK:
        return None

    if picked == _SENTINEL_CUSTOM:
        hf_repo = (driver.text("HuggingFace 仓库（owner/repo，如 huihui-ai/xxx-GGUF）：") or "").strip()
        if not hf_repo:
            return None
        gguf_file = (driver.text("GGUF 权重文件名（如 model-Q6_K.gguf）：") or "").strip()
        if not gguf_file:
            return None
        mmproj_file = (driver.text("可选 mmproj 多模态文件名（无则直接回车跳过）：") or "").strip()
        default_name = _sanitize_service_name(hf_repo.split("/")[-1].removesuffix("-GGUF").removesuffix("-gguf"))
        name = (driver.text("镜像/产物短名（小写字母数字连字符）：", default=default_name) or "").strip()
        tag = (driver.text("镜像 Tag：", default="latest") or "latest").strip()
    else:
        hf_repo = picked["hf_repo"]
        gguf_file = picked["gguf_file"]
        mmproj_file = picked["mmproj_file"]
        name = (driver.text("镜像/产物短名：", default=picked["name"]) or picked["name"]).strip()
        tag = (driver.text("镜像 Tag：", default=picked["tag"]) or picked["tag"]).strip()

    action = driver.select(
        f"确认构建 {name}:{tag} ({hf_repo} / {gguf_file})：",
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
        hf_repo=hf_repo,
        gguf_file=gguf_file,
        mmproj_file=mmproj_file or None,
        tag=tag,
        dry_run=(action == "dry_run"),
    )
    res = engine.build_image(req, on_progress=on_progress)
    console.print(render_build_result(res))
    if res.status == "SUCCESS":
        return name, res.image_uri, ("/models/mmproj.gguf" if mmproj_file else "")
    return None


def interactive_deploy_flow(
    engine: CrGpuEngineProtocol,
    driver: PromptDriver,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> None:
    """Full step-by-step arrow-key deploy wizard: Model -> Budget -> GPU -> Auth -> Confirm -> Deploy."""
    console = get_console()
    cfg = engine.load_config()

    source = pick_model_source(engine, driver)
    if source is None:
        return

    default_name = ""
    default_mmproj = ""
    if source.get("mode") == "hf_build":
        built = interactive_build_flow(engine, driver, on_progress=on_progress)
        if built is None:
            return
        default_name, image_uri, default_mmproj = built
    else:
        image_uri = str(source["image"])
        default_name = str(
            source.get("service_name")
            or _sanitize_service_name(str(source.get("short_name", image_uri)).split(":")[0])
        )

    # Step 2: Runner & Auth selection
    runner_pick = driver.select(
        "选择推理引擎（Runner）：",
        [
            ChoiceOption(title="llama.cpp (GGUF · 支持 Zstd 流式冷启与原生 LLAMA_API_KEY，推荐)", value=RunnerType.LLAMA_CPP),
            ChoiceOption(title="vLLM (OpenAI 兼容 · 原生 VLLM_API_KEY)", value=RunnerType.VLLM),
            ChoiceOption(title="SGLang (OpenAI 兼容 · 原生 SGLANG_API_KEY)", value=RunnerType.SGLANG),
            ChoiceOption(title="Ollama (自动挂载 Sidecar Bearer 鉴权代理)", value=RunnerType.OLLAMA),
            ChoiceOption(title="Custom 自定义容器镜像", value=RunnerType.CUSTOM),
        ],
    )
    if runner_pick is None:
        return
    runner = RunnerType(runner_pick)

    auth_choices = [
        ChoiceOption(title="🔐 Bearer API Key（默认，自动生成强密钥写入 macOS Keychain）", value=AuthMode.BEARER),
        ChoiceOption(title="🛡️ Auth Sidecar 代理（双容器，+1 vCPU/+512 MiB，适用无原生 Key 镜像）", value=AuthMode.SIDECAR),
        ChoiceOption(title="☁️ GCP Cloud Run IAM 边缘鉴权（零公网匿名访问）", value=AuthMode.IAM),
    ]
    auth_pick = driver.select("选择鉴权方式：", auth_choices)
    if auth_pick is None:
        return
    auth_mode = AuthMode(auth_pick)
    auth_upgraded = False
    if auth_mode == AuthMode.BEARER and runner in (RunnerType.OLLAMA, RunnerType.CUSTOM):
        auth_mode = AuthMode.SIDECAR
        auth_upgraded = True
    is_sidecar = auth_mode == AuthMode.SIDECAR

    # Step 3: Budget first -> GPU card selection with live budget filtering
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
    )
    if gpu_pick is None:
        return
    preset_id, resolved_cap, zonal = gpu_pick

    # Step 4: Service name, optional reasoning effort & auto-sleep
    name = (driver.text("Cloud Run 服务名（小写字母、数字、连字符）：", default=default_name) or "").strip()
    if not name:
        return

    reasoning_effort = ""
    if runner == RunnerType.LLAMA_CPP:
        re_pick = driver.select(
            "推理思考强度（Reasoning Effort）：",
            [
                ChoiceOption(title="⚡ none（关闭思考，1.5~2s 直出，省 token）", value="none"),
                ChoiceOption(title="🧠 low（轻量思考，日常推荐）", value="low"),
                ChoiceOption(title="🔬 medium（中等深度思考）", value="medium"),
                ChoiceOption(title="📌 保持模型内置默认（如 Qwen3.8 默认 xhigh）", value=""),
            ],
        )
        if re_pick is None:
            return
        reasoning_effort = str(re_pick)

    sleep_pick = driver.select(
        "自动休眠时长（由 `crgpu guard` 强制执行，防止忘记关机）：",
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

    req = DeployRequest(
        name=name,
        image=image_uri,
        preset_id=preset_id,
        budget=budget,
        runner=runner,
        auth_mode=auth_mode,
        model_alias=name,
        mmproj_path=default_mmproj,
        reasoning_effort=reasoning_effort,
        max_instances=1,
        register_new_api=(auth_mode != AuthMode.IAM),
        sync_resman=(auth_mode != AuthMode.IAM),
        dry_run=False,
    )

    console.print(render_deploy_plan(req, display_estimate, preset, auth_upgraded_from_bearer=auth_upgraded))

    confirm_action = driver.select(
        "确认以上配置与小时账单上限：",
        [
            ChoiceOption(title="👁️ 先预览脱敏 YAML (Dry-Run，不产生任何费用)", value="dry_run"),
            ChoiceOption(title="🚀 确认无误，立即部署到 Cloud Run", value="deploy"),
            ChoiceOption(title="❌ 取消", value=_SENTINEL_BACK),
        ],
    )
    if confirm_action is None or confirm_action == _SENTINEL_BACK:
        console.print("[yellow]已取消部署。[/yellow]")
        return

    req.dry_run = confirm_action == "dry_run"
    result = engine.deploy(req, on_progress=on_progress)
    console.print(render_deploy_result(result))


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
                ChoiceOption(title="🚀 部署新模型（选模型/镜像 → 设小时预算 → 选卡型 → 鉴权部署）", value="deploy"),
                ChoiceOption(title="📊 预算 & 卡型计算器（按小时预算查看可选 GPU 与月存储费）", value="presets"),
                ChoiceOption(title="⚡ 唤醒模型 (wake / wake --watch)", value="wake"),
                ChoiceOption(title="💤 立刻挂起停费 (sleep，保留镜像与 Keychain)", value="sleep"),
                ChoiceOption(title="📋 查看全部托管服务状态与消费 (status)", value="status"),
                ChoiceOption(title="🛡️ 启动小时账单看门狗 (guard)", value="guard"),
                ChoiceOption(title="🧪 端到端测试模型 (test：/health + 401 + 对话测速)", value="test"),
                ChoiceOption(title="📦 从 HuggingFace 构建 Zstd 镜像 (build)", value="build"),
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
                            ChoiceOption(title="🛡️ 唤醒后自动挂起小时账单看门狗 (wake --watch)", value="watch"),
                            ChoiceOption(title="↩️ 取消", value=_SENTINEL_BACK),
                        ],
                    )
                    if watch_mode in {"wake", "watch"}:
                        res = engine.wake(svc, timeout_seconds=180, on_progress=on_progress)
                        console.print(render_wake_result(res))
                        if watch_mode == "watch" and (res.ready or res.redeployed) and run_guard_fn is not None:
                            run_guard_fn(engine, name=svc, once=False, interval=30, json_output=False)
            elif action == "sleep":
                svc = pick_managed_service(engine, drv, prompt_title="选择要立刻休眠停费的模型：")
                if svc:
                    disable_ch = drv.confirm("同时在 local-new-api 禁用该渠道？", default=False)
                    if disable_ch is not None:
                        ok = drv.confirm(f"确认立即删除 {svc} Cloud Run 实例停计 GPU 费（保留镜像与密钥）？", default=True)
                        if ok:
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
                    console.print(render_config_summary(new_cfg, path))
        except CrGpuError as exc:
            if hasattr(exc, "estimated_hourly_usd") and hasattr(exc, "max_hourly_usd"):
                console.print(render_budget_exceeded(exc))  # type: ignore[arg-type]
            else:
                console.print(render_error("操作失败", str(exc)))
        except Exception as exc:
            console.print(render_error(f"未预期错误 ({type(exc).__name__})", str(exc)))
