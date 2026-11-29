"""Rich terminal presentation components for `crgpu`.

All renderers return Rich renderables so they work cleanly in standard TTYs,
no-color terminals (NO_COLOR / pipes), and Rich Live loops without leaking raw
secrets, triggering Rich MarkupError on untrusted strings, or injecting ANSI
codes into `--json` output.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence

from rich import box
from rich.console import Console, Group, RenderableType
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from crgpu.contracts import (
    AuthMode,
    BudgetExceededError,
    BuildResult,
    CostEstimate,
    DeployRequest,
    DeployResult,
    GlobalConfig,
    GpuPreset,
    GuardTickResult,
    RunnerType,
    RuntimeState,
    ServiceRecord,
    ServiceStatus,
    SleepResult,
    TestResult,
    WakeResult,
)

USD_TO_CNY = 7.2
VCPU_USD_PER_SEC = 0.000018
MEM_USD_PER_SEC = 0.000002
SIDECAR_EXTRA_CPU = 1.0
SIDECAR_EXTRA_MEM_GI = 0.5
SIDECAR_CPU_USD_PER_HOUR = SIDECAR_EXTRA_CPU * VCPU_USD_PER_SEC * 3600.0
SIDECAR_MEM_USD_PER_HOUR = SIDECAR_EXTRA_MEM_GI * MEM_USD_PER_SEC * 3600.0
SIDECAR_EXTRA_USD_PER_HOUR = SIDECAR_CPU_USD_PER_HOUR + SIDECAR_MEM_USD_PER_HOUR

_SAFE_REF_PREFIXES = (
    "keychain://",
    "iam://",
    "secret-manager://",
    "sm://",
    "gcp-sm://",
    "env://",
    "vault://",
)

_SENSITIVE_ENV_KEYWORDS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL")

_BUILD_OK_STATUSES = {"SUCCESS", "DRY_RUN"}

_AUTH_HEADER_RE = re.compile(
    r"((?:Authorization\s*:\s*)?(?:Bearer|Basic)\s+)[A-Za-z0-9._~+/=-]{8,}",
    re.IGNORECASE,
)

_PREFIXED_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{8,}|hf_[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{12,}|"
    r"gh[pousr]_[A-Za-z0-9_]{12,}|ya29\.[A-Za-z0-9_\-\.]{12,})\b"
)

_YAML_ENV_SECRET_RE = re.compile(
    r"(\bname:\s*['\"]?[A-Za-z0-9_.-]*(?:KEY|TOKEN|SECRET|PASS(?:WORD|WD)?|AUTH|CREDENTIAL)"
    r"[A-Za-z0-9_.-]*['\"]?\s*\n\s*value:\s*)(['\"]?)([^\n'\"]+)(['\"]?)",
    re.IGNORECASE,
)

_KV_SECRET_RE = re.compile(
    r"(?P<key>(?:[A-Za-z0-9_.-]*?(?:password|passwd|secret|token|api[_-]?key|apikey|"
    r"access[_-]?key|private[_-]?key|authorization|credential))|(?:\bkey))"
    r"(?P<sep>\s*(?:=|:)\s*)"
    r"(?P<quote>['\"]?)"
    r"(?P<val>[^'\"\s,;}{\n]+)"
    r"(?P=quote)",
    re.IGNORECASE,
)

_QUOTED_LONG_SECRET_RE = re.compile(
    r"(?P<quote>['\"])(?P<val>[A-Za-z0-9_+/=-]{28,})(?P=quote)"
)


def _is_safe_ref(value: str) -> bool:
    lower = value.strip().lower()
    return any(lower.startswith(prefix) for prefix in _SAFE_REF_PREFIXES)


def _looks_like_high_entropy_secret(val: str) -> bool:
    if _is_safe_ref(val) or val == "[REDACTED]":
        return False
    # Exclude UUIDs / GCP project IDs (e.g. project-00000000-0000-0000-000)
    if re.fullmatch(r"(?:[a-z]+-)?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{3,12}", val, re.IGNORECASE):
        return False
    has_upper = any(c.isupper() for c in val)
    has_lower = any(c.islower() for c in val)
    has_digit = any(c.isdigit() for c in val)
    return has_upper and has_lower and has_digit


def get_console(*, stderr: bool = False) -> Console:
    """Create a Console bound to the current sys.stdout/sys.stderr."""
    stream = sys.stderr if stderr else sys.stdout
    is_tty = bool(getattr(stream, "isatty", lambda: False)())
    width = None if (is_tty or "COLUMNS" in os.environ) else 140
    return Console(file=stream, highlight=False, width=width)


def mask_secret_ref(secret_ref: str) -> str:
    """Display only a safe credential location reference; never expose plaintext."""
    raw = (secret_ref or "").strip()
    if not raw:
        return "(无密钥 / IAM)"

    if _is_safe_ref(raw):
        return raw.split("?", 1)[0].split("#", 1)[0].strip()

    # Anything without an explicit safe reference scheme is treated as sensitive.
    return "[REDACTED]"


def redact_text(text: str) -> str:
    """Scrub bearer tokens, provider prefixes, kv secrets, YAML env secrets & quoted secrets."""
    if not text:
        return ""

    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", text)
    out = _PREFIXED_SECRET_RE.sub("[REDACTED]", out)

    def _replace_yaml_env(match: re.Match[str]) -> str:
        prefix, q1, val, q2 = match.groups()
        if _is_safe_ref(val) or val.strip() == "[REDACTED]":
            return match.group(0)
        return f"{prefix}{q1}[REDACTED]{q2}"

    out = _YAML_ENV_SECRET_RE.sub(_replace_yaml_env, out)

    def _replace_kv(match: re.Match[str]) -> str:
        key = match.group("key")
        sep = match.group("sep")
        quote = match.group("quote")
        val = match.group("val")
        key_lower = key.lower()
        if val == "[REDACTED]":
            return match.group(0)
        if _is_safe_ref(val):
            return match.group(0)
        # Do not scrub harmless metadata fields like secret_ref when already safe,
        # or non-secret keys like token_count / max_tokens / key_name.
        if key_lower.endswith(("_count", "_len", "_length", "_name", "_type", "_mode", "tokens")):
            return match.group(0)
        return f"{key}{sep}{quote}[REDACTED]{quote}"

    out = _KV_SECRET_RE.sub(_replace_kv, out)

    def _replace_quoted_long(match: re.Match[str]) -> str:
        quote = match.group("quote")
        val = match.group("val")
        if _looks_like_high_entropy_secret(val):
            return f"{quote}[REDACTED]{quote}"
        return match.group(0)

    out = _QUOTED_LONG_SECRET_RE.sub(_replace_quoted_long, out)
    return out


def safe_markup(text: str) -> str:
    """Redact potential secrets AND escape Rich markup brackets to prevent MarkupError."""
    return escape_markup(redact_text(text))


def ceil_cents(usd: float) -> float:
    """Round USD amount UP to two decimal places (e.g. 1.594 -> 1.60)."""
    if not math.isfinite(usd) or usd <= 0:
        return 0.0
    return math.ceil(usd * 100.0 - 1e-12) / 100.0


def apply_sidecar_overhead(estimate: CostEstimate) -> CostEstimate:
    """Add Sidecar proxy overhead (+1 vCPU / +512 MiB per instance) to a CostEstimate."""
    cpu_hr = round(estimate.cpu_usd_per_hour + SIDECAR_CPU_USD_PER_HOUR, 4)
    mem_hr = round(estimate.memory_usd_per_hour + SIDECAR_MEM_USD_PER_HOUR, 4)
    per_inst_hr = round(estimate.per_instance_usd_per_hour + SIDECAR_EXTRA_USD_PER_HOUR, 4)
    max_total_hr = round(per_inst_hr * estimate.max_instances, 4)
    per_inst_sec = round(per_inst_hr / 3600.0, 6)
    return CostEstimate(
        preset_id=estimate.preset_id,
        max_instances=estimate.max_instances,
        zonal_redundancy=estimate.zonal_redundancy,
        gpu_usd_per_hour=estimate.gpu_usd_per_hour,
        cpu_usd_per_hour=cpu_hr,
        memory_usd_per_hour=mem_hr,
        per_instance_usd_per_hour=per_inst_hr,
        max_total_usd_per_hour=max_total_hr,
        per_instance_usd_per_second=per_inst_sec,
        storage_gb=estimate.storage_gb,
        storage_usd_per_month=estimate.storage_usd_per_month,
    )


def format_duration(seconds: float) -> str:
    """Format seconds into a compact human-readable duration."""
    total = max(0, int(round(seconds)))
    if total == 0:
        return "0s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_cny(usd: float) -> str:
    """Approximate USD amount in CNY."""
    return f"≈¥{usd * USD_TO_CNY:.1f}"


def _budget_bar(ratio: float, *, width: int = 10, warn_ratio: float = 0.80) -> Text:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * width))
    bar = "█" * filled + "░" * (width - filled)
    pct = f"{ratio * 100:.0f}%"
    if ratio >= 1.0:
        style = "bold red"
    elif ratio >= warn_ratio:
        style = "bold yellow"
    else:
        style = "green"
    return Text(f"[{bar}] {pct}", style=style)


def _state_badge(state: RuntimeState) -> Text:
    mapping = {
        RuntimeState.RUNNING: ("● RUNNING", "bold green"),
        RuntimeState.IDLE_ZERO: ("◐ IDLE_ZERO", "bold cyan"),
        RuntimeState.SLEEPING: ("○ SLEEPING", "dim"),
        RuntimeState.UNKNOWN: ("? UNKNOWN", "bold yellow"),
    }
    label, style = mapping.get(state, (str(state), "white"))
    return Text(label, style=style)


def _action_badge(action: str) -> Text:
    mapping = {
        "ok": ("OK", "green"),
        "warn": ("WARN", "bold yellow"),
        "slept_budget": ("SLEPT_BUDGET", "bold red"),
        "slept_idle": ("SLEPT_IDLE", "bold magenta"),
        "sleep_failed": ("SLEEP_FAILED", "bold red"),
        "skipped": ("SKIPPED", "dim"),
    }
    label, style = mapping.get(action, (action.upper(), "white"))
    return Text(label, style=style)


def _index_estimates(
    presets: Sequence[GpuPreset],
    estimates: Sequence[CostEstimate] | Mapping[str, CostEstimate],
) -> dict[str, CostEstimate]:
    if isinstance(estimates, Mapping):
        return dict(estimates)
    indexed = {est.preset_id: est for est in estimates}
    if len(indexed) < len(presets) and len(estimates) == len(presets):
        for preset, est in zip(presets, estimates, strict=False):
            indexed.setdefault(preset.id, est)
    return indexed


def render_presets_table(
    presets: Sequence[GpuPreset],
    estimates: Sequence[CostEstimate] | Mapping[str, CostEstimate],
    *,
    max_hourly_usd: float | None = None,
    zonal: bool = False,
    max_instances: int = 1,
    sidecar: bool = False,
) -> Table:
    """Render GPU preset catalog with per-sec/per-hour/CNY pricing & zonal delta."""
    est_map = _index_estimates(presets, estimates)
    mode_desc = "区域冗余: 已开启" if zonal else "区域冗余: 已关闭 (默认省 ~36%)"
    title_parts = ["Cloud Run GPU 卡型与小时单价 (us-central1)", mode_desc]
    if max_instances > 1:
        title_parts.append(f"最大实例: {max_instances}")
    if sidecar:
        title_parts.append("含 Sidecar (+1 vCPU / +512 MiB)")
    if max_hourly_usd is not None:
        title_parts.append(f"小时上限: ${max_hourly_usd:.2f}/h")

    table = Table(
        title=escape_markup(" · ".join(title_parts)),
        show_header=True,
        header_style="bold cyan",
        expand=False,
    )
    table.add_column("卡型 ID", style="bold", no_wrap=True)
    table.add_column("GPU / VRAM")
    table.add_column("CPU / RAM", no_wrap=True)
    table.add_column("单价 ($/秒)", justify="right", no_wrap=True)
    price_col_title = (
        f"峰值时价 ({max_instances}x · 约合)" if max_instances > 1 else "小时价 ($/时 · 约合)"
    )
    table.add_column(price_col_title, justify="right", no_wrap=True)
    table.add_column("区域冗余对比", justify="right")
    table.add_column("适用模型规模")
    if max_hourly_usd is not None:
        table.add_column("预算状态", justify="center", no_wrap=True)

    for preset in presets:
        est = est_map.get(preset.id)
        if est is not None:
            per_sec = est.per_instance_usd_per_second
            per_hour = est.per_instance_usd_per_hour
            cpu_mem_hour = est.cpu_usd_per_hour + est.memory_usd_per_hour
            max_total_hour = est.max_total_usd_per_hour
            inst_count = est.max_instances
        else:
            gpu_rate_s = preset.gpu_zonal_usd_per_sec if zonal else preset.gpu_usd_per_sec
            extra_cm = SIDECAR_EXTRA_USD_PER_HOUR if sidecar else 0.0
            cpu_mem_hour = preset.cpu * 0.0648 + preset.memory_gi * 0.0072 + extra_cm
            per_hour = gpu_rate_s * 3600.0 + cpu_mem_hour
            per_sec = per_hour / 3600.0
            inst_count = max_instances
            max_total_hour = per_hour * inst_count

        non_zonal_hour = (preset.gpu_usd_per_sec * 3600.0 + cpu_mem_hour) * inst_count
        zonal_hour = (preset.gpu_zonal_usd_per_sec * 3600.0 + cpu_mem_hour) * inst_count
        zonal_diff = max(0.0, zonal_hour - non_zonal_hour)
        save_pct = (
            (1.0 - (preset.gpu_usd_per_sec / preset.gpu_zonal_usd_per_sec)) * 100.0
            if preset.gpu_zonal_usd_per_sec > 0
            else 0.0
        )

        if zonal:
            zonal_text = f"非冗余 ${non_zonal_hour:.2f}/h (可省 ${zonal_diff:.2f}/h)"
        else:
            zonal_text = f"冗余 ${zonal_hour:.2f}/h (关闭省 {save_pct:.0f}%)"

        stage_suffix = " [BETA]" if preset.launch_stage.upper() != "GA" else ""
        preset_id_cell = safe_markup(f"{preset.id}{stage_suffix}")
        gpu_cell = safe_markup(f"{preset.gpu_count}x {preset.accelerator} ({preset.vram_gb} GB)")
        if sidecar:
            cpu_ram_cell = f"{preset.cpu}+1 vCPU / {preset.memory_gi}+0.5 GiB"
        else:
            cpu_ram_cell = f"{preset.cpu} vCPU / {preset.memory_gi} GiB"
        sec_cell = f"${per_sec:.6f}/s"
        if inst_count > 1:
            hour_cell = (
                f"${max_total_hour:.2f}/h ({format_cny(max_total_hour)}/h)\n"
                f"单实例 ${per_hour:.2f}/h"
            )
        else:
            hour_cell = f"${per_hour:.2f}/h ({format_cny(per_hour)}/h)"

        row: list[RenderableType] = [
            preset_id_cell,
            gpu_cell,
            cpu_ram_cell,
            sec_cell,
            hour_cell,
            zonal_text,
            safe_markup(preset.recommended_for),
        ]

        if max_hourly_usd is not None:
            if max_total_hour <= max_hourly_usd + 1e-9:
                row.append(Text("✅ 预算内", style="bold green"))
            else:
                over = max_total_hour - max_hourly_usd
                row.append(Text(f"❌ 超预算 (+${over:.2f}/h)", style="bold red"))

        table.add_row(*row)

    table.caption = "AR 存储: $0.10/GB/月 (首 0.5 GB 免费) · Cloud Build E2_HIGHCPU_8: $0.0156/分钟"
    return table


def render_deploy_plan(
    req: DeployRequest,
    estimate: CostEstimate,
    preset: GpuPreset,
    *,
    secret_ref: str = "",
    auth_upgraded_from_bearer: bool = False,
) -> Panel:
    """Render pre-deployment configuration and hourly budget confirmation card."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column("项", style="bold cyan", no_wrap=True)
    grid.add_column("配置与费用详情")

    alias = req.model_alias or req.name
    grid.add_row("服务名称", safe_markup(f"{req.name}  (模型别名: {alias})"))
    grid.add_row("容器镜像", safe_markup(req.image))
    runner_info = (
        f"{req.runner.value} · 端口 {req.port} · ctx={req.ctx_size} · n_parallel={req.n_parallel}"
    )
    if req.reasoning_effort:
        runner_info += f" · reasoning={req.reasoning_effort}"
    grid.add_row("推理运行时", safe_markup(runner_info))

    is_sidecar = req.auth_mode == AuthMode.SIDECAR
    cpu_mem_desc = (
        f"{preset.cpu}+1 vCPU / {preset.memory_gi}+0.5 GiB (含 Sidecar)"
        if is_sidecar
        else f"{preset.cpu} vCPU / {preset.memory_gi} GiB"
    )
    grid.add_row(
        "GPU 卡型",
        safe_markup(
            f"{preset.id} ({preset.label}) · {preset.gpu_count}x {preset.accelerator} "
            f"{preset.vram_gb}GB VRAM · {cpu_mem_desc}"
        ),
    )

    if req.auth_mode == AuthMode.IAM:
        auth_desc = "iam · GCP Cloud Run 原生 IAM 鉴权 (invoker-iam-disabled=false)"
    else:
        resolved_ref = (
            mask_secret_ref(secret_ref)
            if secret_ref
            else f"keychain://resman/api/crgpu-{req.name}"
        )
        if req.auth_mode == AuthMode.BEARER:
            mode_note = "原生 API Key"
        elif auth_upgraded_from_bearer or req.runner in (RunnerType.OLLAMA, RunnerType.CUSTOM):
            mode_note = "多容器 Bearer Sidecar · 自动升级 (+1 vCPU / +512 MiB)"
        else:
            mode_note = "多容器 Bearer Sidecar (+1 vCPU / +512 MiB)"
        auth_desc = f"{req.auth_mode.value} ({mode_note}) · 凭据引用: {resolved_ref}"
    grid.add_row("鉴权方式", safe_markup(auth_desc))

    zonal_desc = "已开启" if estimate.zonal_redundancy else "已关闭 (默认省 ~36%)"
    grid.add_row("弹性与冗余", f"min=0, max={req.max_instances} · 区域冗余: {zonal_desc}")

    breakdown = (
        f"GPU ${estimate.gpu_usd_per_hour:.3f}/h + "
        f"CPU ${estimate.cpu_usd_per_hour:.3f}/h + "
        f"RAM ${estimate.memory_usd_per_hour:.3f}/h = "
        f"${estimate.per_instance_usd_per_hour:.2f}/h "
        f"({format_cny(estimate.per_instance_usd_per_hour)}/h)"
    )
    grid.add_row("单实例单价", breakdown)

    ratio = (
        estimate.max_total_usd_per_hour / req.budget.max_hourly_usd
        if req.budget.max_hourly_usd > 0
        else 1.0
    )
    budget_line = Text()
    peak_prefix = f"{req.max_instances} 实例峰值 " if req.max_instances > 1 else ""
    budget_line.append(
        f"{peak_prefix}${estimate.max_total_usd_per_hour:.2f}/h / 上限 ${req.budget.max_hourly_usd:.2f}/h ",
        style="bold",
    )
    budget_line.append_text(_budget_bar(ratio, warn_ratio=req.budget.warn_ratio))
    grid.add_row("峰值时价 / 上限", budget_line)

    auto_sleep_str = (
        f"{req.budget.auto_sleep_minutes} 分钟"
        if req.budget.auto_sleep_minutes > 0
        else "已关闭"
    )
    idle_sleep_str = (
        f"{req.budget.idle_sleep_minutes} 分钟 (策略元数据，缩容由 Cloud Run 接管)"
        if req.budget.idle_sleep_minutes > 0
        else "已关闭"
    )
    grid.add_row(
        "自动休眠与告警",
        f"唤醒最长 {auto_sleep_str} · 空闲 {idle_sleep_str} · 告警线 {int(req.budget.warn_ratio * 100)}%",
    )

    if estimate.storage_gb > 0:
        storage_desc = (
            f"{estimate.storage_gb:.1f} GB -> ${estimate.storage_usd_per_month:.2f}/月 "
            f"({format_cny(estimate.storage_usd_per_month)}/月)"
        )
    else:
        storage_desc = "按镜像体积 $0.10/GB/月 (首 0.5 GB 免费)"
    grid.add_row("预计 AR 月存储", storage_desc)

    if req.register_new_api or req.sync_resman:
        parts = []
        if req.register_new_api:
            parts.append("gateway: 自动注册")
        if req.sync_resman:
            parts.append("inventory: 自动同步")
        grid.add_row("可选集成", " · ".join(parts))
    else:
        grid.add_row("生命周期 Hook", "按 ~/.config/crgpu/config.toml 配置自动触发" if req.run_hooks else "已跳过")

    if req.extra_env:
        safe_pairs = []
        for k, v in sorted(req.extra_env.items()):
            upper_k = k.upper()
            if any(word in upper_k for word in _SENSITIVE_ENV_KEYWORDS):
                safe_pairs.append(f"{k}=[REDACTED]")
            else:
                safe_pairs.append(f"{k}={redact_text(v)}")
        grid.add_row("附加环境变量", safe_markup(", ".join(safe_pairs)))

    if req.dry_run:
        grid.add_row("运行模式", Text("DRY-RUN 预览（不会触发云端变更）", style="bold yellow"))

    raw_title = (
        f"部署预览 (DRY-RUN) · {req.name}"
        if req.dry_run
        else f"部署配置与小时账单确认 · {req.name}"
    )
    border = "yellow" if req.dry_run else "cyan"
    return Panel(grid, title=safe_markup(raw_title), border_style=border, expand=False)


def render_budget_exceeded(
    err: BudgetExceededError,
    *,
    service_name: str = "",
    image: str = "",
) -> Panel:
    """Render high-visibility hourly budget rejection card with actionable alternatives."""
    lines: list[RenderableType] = []

    summary = Table.grid(padding=(0, 2))
    summary.add_column("项", style="bold red", no_wrap=True)
    summary.add_column("详情")

    over = max(0.0, err.estimated_hourly_usd - err.max_hourly_usd)
    summary.add_row("拦截原因", safe_markup(str(err)))
    summary.add_row(
        "预计峰值时价",
        f"${err.estimated_hourly_usd:.2f}/h ({format_cny(err.estimated_hourly_usd)}/h)",
    )
    summary.add_row(
        "小时账单上限",
        f"${err.max_hourly_usd:.2f}/h ({format_cny(err.max_hourly_usd)}/h)",
    )
    summary.add_row("超出预算", f"+${over:.2f}/h")
    lines.append(summary)

    svc_placeholder = redact_text(service_name) or "<service-name>"
    img_placeholder = redact_text(image) or "<image-uri>"

    if err.suggested_presets:
        lines.append(Text("\n可用替代卡型建议：", style="bold yellow"))
        for preset_id in err.suggested_presets:
            cmd = (
                f"crgpu deploy --name {svc_placeholder} --image {img_placeholder} "
                f"--gpu {preset_id} --max-hourly {err.max_hourly_usd:.2f}"
            )
            lines.append(Text(f"  • {preset_id}: {cmd}", style="green"))
    else:
        lines.append(
            Text(
                "\n当前预算下没有可用 GPU 卡型。建议提高 --max-hourly 或检查卡型列表：",
                style="yellow",
            )
        )

    recommended_cap = ceil_cents(err.estimated_hourly_usd)
    lines.append(Text("\n其他可选操作：", style="bold"))
    lines.append(Text(f"  • 查看预算内卡型: crgpu presets --max-hourly {err.max_hourly_usd:.2f}"))
    lines.append(
        Text(
            f"  • 调整预算上限并保持单实例非冗余: --max-hourly {recommended_cap:.2f} --max-instances 1 --no-zonal"
        )
    )

    return Panel(
        Group(*lines),
        title="⛔ 小时账单限制已拦截部署 (BudgetExceededError)",
        border_style="red",
        expand=False,
    )


def render_status_table(statuses: list[ServiceStatus]) -> RenderableType:
    """Render managed services live status, session spend vs hourly cap, and endpoints."""
    if not statuses:
        return Panel(
            "当前暂无已纳管的 Cloud Run GPU 服务。\n"
            "使用 `crgpu deploy` 部署新服务，或使用 `crgpu adopt` 纳管已有服务。",
            title="crgpu 服务状态",
            border_style="dim",
            expand=False,
        )

    table = Table(
        title=f"Cloud Run GPU 服务状态 ({len(statuses)} 个服务)",
        show_header=True,
        header_style="bold cyan",
        expand=False,
    )
    table.add_column("服务名", style="bold", overflow="fold")
    table.add_column("状态", no_wrap=True)
    table.add_column("卡型 / 时价", no_wrap=True)
    table.add_column("会话时长 & 费用 / 上限", overflow="fold")
    table.add_column("AR 镜像 / 月费", justify="right", no_wrap=True)
    table.add_column("鉴权引用 & 端点地址", overflow="fold")

    all_warnings: list[str] = []

    for st in statuses:
        rec = st.record
        name_cell = rec.name
        if rec.model_alias and rec.model_alias != rec.name:
            name_cell = f"{rec.name}\n({rec.model_alias})"

        preset_cell = f"{rec.preset_id}\n${st.cost.per_instance_usd_per_hour:.2f}/h"

        if st.live_state == RuntimeState.SLEEPING and st.uptime_seconds <= 0:
            spend_cell: RenderableType = Text(
                f"已休眠 · 上限 ${rec.budget.max_hourly_usd:.2f}/h",
                style="dim",
            )
        else:
            spend_text = Text()
            spend_text.append(f"{format_duration(st.uptime_seconds)} · ")
            spend_text.append(
                f"${st.accrued_session_usd:.3f}/${rec.budget.max_hourly_usd:.2f}\n"
            )
            spend_text.append_text(
                _budget_bar(st.budget_ratio, width=8, warn_ratio=rec.budget.warn_ratio)
            )
            spend_cell = spend_text

        storage_gb = st.cost.storage_gb if st.cost.storage_gb > 0 else rec.storage_gb
        storage_cell = f"{storage_gb:.1f} GB\n${st.cost.storage_usd_per_month:.2f}/月"

        endpoint = st.live_url or rec.url or "-"
        auth_endpoint_cell = f"{rec.auth_mode.value} · {mask_secret_ref(rec.secret_ref)}\n{endpoint}"

        table.add_row(
            safe_markup(name_cell),
            _state_badge(st.live_state),
            safe_markup(preset_cell),
            spend_cell,
            storage_cell,
            safe_markup(auth_endpoint_cell),
        )

        for w in st.warnings:
            all_warnings.append(f"[{rec.name}] {redact_text(w)}")

    if all_warnings:
        warn_panel = Panel(
            Text("\n".join(f"• {w}" for w in all_warnings)),
            title="⚠ 注意事项",
            border_style="yellow",
            expand=False,
        )
        return Group(table, warn_panel)

    return table


def render_guard_ticks(ticks: list[GuardTickResult]) -> RenderableType:
    """Render one round of budget/auto-sleep watchdog results."""
    if not ticks:
        return Panel(
            "当前没有需要看守的纳管服务。",
            title="crgpu 小时账单看门狗 (guard)",
            border_style="dim",
            expand=False,
        )

    table = Table(
        title="小时账单看门狗状态 (guard)",
        show_header=True,
        header_style="bold cyan",
        expand=False,
    )
    table.add_column("服务名", style="bold", overflow="fold")
    table.add_column("状态", no_wrap=True)
    table.add_column("运行时长", justify="right", no_wrap=True)
    table.add_column("累计费用 / 上限", overflow="fold")
    table.add_column("动作", justify="center", no_wrap=True)
    table.add_column("说明", overflow="fold")

    for tick in ticks:
        spend_cell = Text()
        spend_cell.append(f"${tick.accrued_usd:.4f} / ${tick.max_hourly_usd:.2f} ")
        spend_cell.append_text(_budget_bar(tick.ratio, width=8))
        table.add_row(
            safe_markup(tick.name),
            _state_badge(tick.state),
            format_duration(tick.uptime_seconds),
            spend_cell,
            _action_badge(tick.action),
            safe_markup(tick.message),
        )

    return table


_KEYCHAIN_REF_RE = re.compile(r"^keychain://([a-z][a-z0-9_-]{1,31})/api/([a-zA-Z0-9][a-zA-Z0-9_.@-]{0,127})$")


def build_usage_snippets(
    record: ServiceRecord,
    *,
    url: str = "",
    gateway_url: str = "",
) -> dict[str, str]:
    """Build copy-ready, zero-plaintext-secret CLI / curl / OpenAI client test snippets for a service."""
    base_url = (url or record.url or "").rstrip("/")
    model_alias = record.model_alias or record.name
    test_cmd = f'crgpu test {record.name} --prompt "用一句话介绍你自己" --max-tokens 256'
    sleep_cmd = f"crgpu sleep {record.name}"

    payload_json = json.dumps(
        {
            "model": model_alias,
            "messages": [{"role": "user", "content": "你好，用一句话介绍你自己"}],
            "max_tokens": 256,
        },
        ensure_ascii=False,
    )

    if record.auth_mode == AuthMode.IAM:
        key_cmd = 'TOKEN=$(gcloud auth print-identity-token)'
        auth_header = 'Authorization: Bearer ${TOKEN}'
        auth_note = "IAM 身份令牌（gcloud auth print-identity-token）"
    else:
        match = _KEYCHAIN_REF_RE.fullmatch(record.secret_ref or "")
        if match:
            ns, acct = match[1], match[2]
            key_cmd = f'API_KEY=$(security find-generic-password -s "{ns}.api" -a "{acct}" -w)'
        else:
            key_cmd = 'API_KEY="<your-api-key-from-keychain>"'
        auth_header = 'Authorization: Bearer ${API_KEY}'
        auth_note = f"Keychain ({mask_secret_ref(record.secret_ref)})"

    endpoint = f"{base_url}/v1/chat/completions" if base_url else "<service-url>/v1/chat/completions"
    curl_multiline = (
        f"{key_cmd}\n"
        f"curl -sS {endpoint} \\\n"
        f'  -H "{auth_header}" \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f"  -d '{payload_json}'"
    )
    curl_oneline = (
        f'{key_cmd} && curl -sS {endpoint} -H "{auth_header}" '
        f'-H "Content-Type: application/json" -d \'{payload_json}\''
    )

    gw_base = ""
    gw_test_cmd = ""
    if record.new_api_channel_id is not None and gateway_url.strip():
        gw_base = f"{gateway_url.strip().rstrip('/')}/v1"
        gw_test_cmd = f'crgpu test {record.name} --via-newapi --prompt "你好" --max-tokens 256'

    return {
        "base_url": f"{base_url}/v1" if base_url else "",
        "model": model_alias,
        "auth_note": auth_note,
        "test_cmd": test_cmd,
        "sleep_cmd": sleep_cmd,
        "curl_multiline": curl_multiline,
        "curl_oneline": curl_oneline,
        "gateway_base_url": gw_base,
        "gateway_test_cmd": gw_test_cmd,
    }


def render_usage_examples(
    record: ServiceRecord,
    *,
    url: str = "",
    gateway_url: str = "",
) -> Panel:
    """Render a copy-ready call & test examples card (never printing plaintext secrets)."""
    sn = build_usage_snippets(record, url=url, gateway_url=gateway_url)
    lines: list[RenderableType] = []

    grid = Table.grid(padding=(0, 2))
    grid.add_column("方式", style="bold cyan", no_wrap=True)
    grid.add_column("内容")

    grid.add_row("1. CLI 一键测速", safe_markup(sn["test_cmd"]))
    if sn["base_url"]:
        grid.add_row(
            "2. OpenAI 客户端",
            safe_markup(f"Base URL: {sn['base_url']}  ·  Model: {sn['model']}  ·  凭据: {sn['auth_note']}"),
        )
    if sn["gateway_base_url"]:
        grid.add_row(
            "   本地网关接入",
            safe_markup(
                f"Base URL: {sn['gateway_base_url']}  ·  Model: {sn['model']} "
                f"(渠道 #{record.new_api_channel_id} · 验证: {sn['gateway_test_cmd']})"
            ),
        )
    grid.add_row("3. 用完停机停表", safe_markup(f"{sn['sleep_cmd']}  (立即停止 GPU 计费，镜像保留)"))
    lines.append(grid)

    lines.append(Text("\n4. curl 直连调用样例（动态读取 Keychain，不暴露明文密钥）：", style="bold cyan"))
    lines.append(Syntax(sn["curl_multiline"], "bash", word_wrap=True))

    return Panel(
        Group(*lines),
        title=safe_markup(f"🚀 快速调用与测试样例 · {record.name}"),
        border_style="cyan",
        expand=False,
    )


def render_test_result(
    res: TestResult,
    *,
    auth_mode: AuthMode | None = None,
    record: ServiceRecord | None = None,
    gateway_url: str = "",
) -> RenderableType:
    """Render end-to-end health, 401 auth guard, models, and chat latency summary card."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column("检查项", style="bold cyan", no_wrap=True)
    grid.add_column("结果")

    def _check_text(ok: bool, detail: str) -> Text:
        if ok:
            return Text(f"✅ PASS · {detail}", style="green")
        return Text(f"❌ FAIL · {detail}", style="bold red")

    grid.add_row("目标端点", safe_markup(res.url or "-"))
    grid.add_row("1. /health 健康检查", _check_text(res.health_ok, f"{res.health_ms:.0f} ms"))

    is_iam = auth_mode == AuthMode.IAM
    if is_iam:
        grid.add_row("2. 未鉴权 401 防护", Text("— N/A (IAM 边缘鉴权)", style="cyan"))
    else:
        grid.add_row(
            "2. 未鉴权 401 防护",
            _check_text(
                res.unauth_rejected_401,
                "无 Token 请求已被 401 拦截" if res.unauth_rejected_401 else "未按预期返回 401",
            ),
        )

    grid.add_row(
        "3. /v1/models 列表",
        _check_text(res.models_ok, "模型列表可访问" if res.models_ok else "模型列表请求失败"),
    )

    speed_parts = [f"延迟 {res.chat_latency_ms:.0f} ms"]
    if res.tokens_per_sec is not None:
        speed_parts.append(f"吞吐 {res.tokens_per_sec:.1f} tok/s")
    grid.add_row("4. 对话推理测速", _check_text(res.chat_ok, " · ".join(speed_parts)))

    if res.reply_preview:
        preview = redact_text(res.reply_preview.strip())
        if len(preview) > 120:
            preview = preview[:117] + "..."
        grid.add_row("回复预览", safe_markup(preview))

    if res.error:
        grid.add_row("错误详情", Text(redact_text(res.error), style="bold red"))

    auth_check_ok = True if is_iam else res.unauth_rejected_401
    all_ok = (
        res.health_ok
        and auth_check_ok
        and res.models_ok
        and res.chat_ok
        and not res.error
    )
    raw_title = f"{'✅' if all_ok else '❌'} 端到端验证报告 · {res.name}"
    panel = Panel(
        grid,
        title=safe_markup(raw_title),
        border_style="green" if all_ok else "red",
        expand=False,
    )
    if all_ok and record is not None and (res.url or record.url):
        return Group(panel, render_usage_examples(record, url=res.url, gateway_url=gateway_url))
    return panel


def render_build_result(res: BuildResult) -> RenderableType:
    """Render Cloud Build result or dry-run YAML preview."""
    status_upper = (res.status or "UNKNOWN").strip().upper()
    is_dry_run = status_upper == "DRY_RUN"
    is_success = status_upper == "SUCCESS"
    is_ok = status_upper in _BUILD_OK_STATUSES

    grid = Table.grid(padding=(0, 2))
    grid.add_column("项", style="bold cyan", no_wrap=True)
    grid.add_column("详情")

    grid.add_row("构建 ID", safe_markup(res.build_id or "(dry-run)"))
    grid.add_row("目标镜像", safe_markup(res.image_uri))
    status_style = "bold yellow" if is_dry_run else ("bold green" if is_success else "bold red")
    grid.add_row("构建状态", Text(redact_text(res.status or "UNKNOWN"), style=status_style))
    grid.add_row("耗时", format_duration(res.duration_seconds))
    grid.add_row(
        "预估构建费用",
        f"${res.estimated_build_usd:.4f} ({format_cny(res.estimated_build_usd)})",
    )
    grid.add_row("清理暂存 GCS", "已清理" if res.cleaned_gcs else "保留暂存文件")
    if res.log_url:
        grid.add_row("构建日志", safe_markup(res.log_url))

    if is_dry_run:
        title = "Zstd 镜像构建预览 (DRY-RUN)"
        border = "yellow"
    elif is_success:
        title = "✅ Zstd 镜像构建完成"
        border = "green"
    else:
        title = f"❌ Zstd 镜像构建失败 ({res.status or 'UNKNOWN'})"
        border = "red"

    panel = Panel(
        grid,
        title=safe_markup(title),
        border_style=border,
        expand=False,
    )

    if res.dry_run_yaml and is_ok:
        yaml_panel = Panel(
            Syntax(redact_text(res.dry_run_yaml), "yaml", word_wrap=True),
            title="Cloud Build YAML",
            border_style="cyan",
            expand=False,
        )
        return Group(panel, yaml_panel)

    return panel


def render_deploy_result(res: DeployResult, *, gateway_url: str = "") -> RenderableType:
    """Render deploy completion summary (or dry-run YAML)."""
    rec = res.record
    grid = Table.grid(padding=(0, 2))
    grid.add_column("项", style="bold cyan", no_wrap=True)
    grid.add_column("详情")

    grid.add_row("服务名称", safe_markup(f"{rec.name} (模型别名: {rec.model_alias or rec.name})"))
    grid.add_row("部署状态", "已上线" if res.deployed else "DRY-RUN 未部署")
    grid.add_row("服务端点", safe_markup(rec.url or "-"))
    grid.add_row("GPU 卡型", safe_markup(f"{rec.preset_id} (${res.cost.per_instance_usd_per_hour:.2f}/h)"))
    grid.add_row(
        "小时账单上限",
        f"${rec.budget.max_hourly_usd:.2f}/h · 自动休眠 {rec.budget.auto_sleep_minutes}m",
    )
    grid.add_row("鉴权与引用", safe_markup(f"{rec.auth_mode.value} · {mask_secret_ref(rec.secret_ref)}"))
    grid.add_row(
        "生态集成",
        f"local-new-api: {'已注册' if res.new_api_registered else '未注册'} · "
        f"resman: {'已同步' if res.resman_synced else '未同步'}",
    )

    for w in res.warnings:
        grid.add_row("⚠ 提示", Text(redact_text(w), style="yellow"))

    raw_title = f"{'✅ 部署成功' if res.deployed else '📝 部署 DRY-RUN 预览'} · {rec.name}"
    panel = Panel(
        grid,
        title=safe_markup(raw_title),
        border_style="green" if res.deployed else "yellow",
        expand=False,
    )

    if res.dry_run_yaml:
        yaml_panel = Panel(
            Syntax(redact_text(res.dry_run_yaml), "yaml", word_wrap=True),
            title="Cloud Run Service YAML",
            border_style="cyan",
            expand=False,
        )
        return Group(panel, yaml_panel)

    if res.deployed and rec.url:
        return Group(panel, render_usage_examples(rec, gateway_url=gateway_url))

    return panel


def render_adopt_result(
    record: ServiceRecord,
    cost: CostEstimate | None = None,
) -> Panel:
    """Render adopted service confirmation card."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column("项", style="bold cyan", no_wrap=True)
    grid.add_column("详情")

    grid.add_row("服务名称", safe_markup(f"{record.name} (模型别名: {record.model_alias or record.name})"))
    grid.add_row("当前状态", _state_badge(record.state))
    preset_desc = record.preset_id
    if cost is not None:
        preset_desc += f" (${cost.per_instance_usd_per_hour:.2f}/h)"
    grid.add_row("绑定卡型", safe_markup(preset_desc))
    grid.add_row("小时账单上限", f"${record.budget.max_hourly_usd:.2f}/h")
    grid.add_row("鉴权模式", safe_markup(record.auth_mode.value))
    grid.add_row("凭据引用", safe_markup(mask_secret_ref(record.secret_ref)))
    if record.url:
        grid.add_row("端点地址", safe_markup(record.url))
    if record.new_api_channel_id is not None:
        grid.add_row("new-api 渠道 ID", str(record.new_api_channel_id))

    return Panel(
        grid,
        title=safe_markup(f"✅ 已纳管服务 · {record.name}"),
        border_style="green",
        expand=False,
    )


def render_wake_result(
    res: WakeResult,
    *,
    record: ServiceRecord | None = None,
    gateway_url: str = "",
) -> RenderableType:
    """Render wake completion summary card."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column("项", style="bold cyan", no_wrap=True)
    grid.add_column("详情")

    mode = "从 SLEEPING 重建实例" if res.redeployed else "热/冷启动已有服务"
    grid.add_row("唤醒方式", mode)
    grid.add_row("端点地址", safe_markup(res.url or "-"))
    grid.add_row("就绪状态", f"{'✅ READY' if res.ready else '❌ NOT READY'} (HTTP {res.health_status_code})")
    grid.add_row("启动耗时", f"{res.elapsed_seconds:.1f}s")
    grid.add_row(
        "实时费率 / 上限",
        f"${res.hourly_rate_usd:.2f}/h ({format_cny(res.hourly_rate_usd)}/h) / "
        f"上限 ${res.max_hourly_usd:.2f}/h",
    )
    for w in res.warnings:
        grid.add_row("⚠ 提示", Text(redact_text(w), style="yellow"))

    raw_title = f"{'⚡ 服务已就绪' if res.ready else '❌ 服务唤醒超时'} · {res.name}"
    panel = Panel(
        grid,
        title=safe_markup(raw_title),
        border_style="green" if res.ready else "red",
        expand=False,
    )
    if res.ready and record is not None and (res.url or record.url):
        return Group(panel, render_usage_examples(record, url=res.url, gateway_url=gateway_url))
    return panel


def render_sleep_result(res: SleepResult) -> Panel:
    """Render sleep confirmation card highlighting saved idle billing."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column("项", style="bold cyan", no_wrap=True)
    grid.add_column("详情")

    grid.add_row("原运行状态", "运行中/待命" if res.was_active else "本已休眠")
    grid.add_row("Cloud Run 实例", "已删除并立即停计 GPU/CPU/RAM 费" if res.service_deleted else "无需删除")
    grid.add_row("保留的 AR 镜像", safe_markup(res.image_retained or "-"))
    grid.add_row(
        "预估省下空闲尾费",
        f"${res.estimated_saved_idle_usd:.3f} ({format_cny(res.estimated_saved_idle_usd)})",
    )
    grid.add_row(
        "local-new-api 渠道",
        "已同步禁用" if res.new_api_channel_disabled else "保持不变",
    )

    return Panel(
        grid,
        title=safe_markup(f"💤 服务已休眠 · {res.name}"),
        border_style="cyan",
        expand=False,
    )


def render_config_summary(cfg: GlobalConfig, *, saved_path: str = "") -> Panel:
    """Render initialized/updated global configuration summary."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column("配置项", style="bold cyan", no_wrap=True)
    grid.add_column("值")

    if saved_path:
        grid.add_row("配置文件", safe_markup(saved_path))
    grid.add_row("GCP Project", safe_markup(f"{cfg.project_id} ({cfg.region})"))
    grid.add_row("gcloud 路径", safe_markup(cfg.gcloud_bin or "(自动探测)"))
    grid.add_row("代理地址", safe_markup(cfg.proxy_url or "(未设置)"))
    grid.add_row(
        "默认小时账单上限",
        f"${cfg.default_max_hourly_usd:.2f}/h ({format_cny(cfg.default_max_hourly_usd)}/h)",
    )
    grid.add_row("区域内存配额", f"{cfg.regional_memory_quota_gi} GiB")
    if cfg.hf_token_secret_name:
        hf_user = f"@{cfg.hf_username} · " if cfg.hf_username else ""
        grid.add_row("HuggingFace 授权", safe_markup(f"{hf_user}Secret Manager ({cfg.hf_token_secret_name})"))
    if cfg.post_deploy_hook or cfg.post_sleep_hook or cfg.post_wake_hook:
        hooks = [
            f"{k}={v}"
            for k, v in (
                ("deploy", cfg.post_deploy_hook),
                ("wake", cfg.post_wake_hook),
                ("sleep", cfg.post_sleep_hook),
            )
            if v
        ]
        grid.add_row("生命周期 Hook", safe_markup(" · ".join(hooks)))
    if cfg.gateway_type != "none" or cfg.new_api_url:
        grid.add_row("可选网关插件", safe_markup(f"{cfg.gateway_type} ({cfg.new_api_url or '未设地址'})"))
    if cfg.resman_project_dir:
        grid.add_row("可选台账同步", safe_markup(cfg.resman_project_dir))

    return Panel(grid, title="✅ crgpu 全局配置已保存", border_style="green", expand=False)


def render_error(
    title: str,
    message: str,
    *,
    details: str = "",
    hint: str = "",
) -> Panel:
    """Render a concise, friendly error panel without raw tracebacks."""
    parts: list[RenderableType] = [Text(redact_text(message), style="bold")]
    if details:
        parts.append(Text(f"\n详情: {redact_text(details.strip())}", style="dim"))
    if hint:
        parts.append(Text(f"\n建议: {redact_text(hint)}", style="yellow"))
    return Panel(Group(*parts), title=safe_markup(f"❌ {title}"), border_style="red", expand=False)


def render_step_banner(step: int, total: int, title: str, guide: str = "") -> Panel:
    """Render a clear guided-wizard progress step header."""
    bar = " ".join(
        f"[bold cyan]● {i}[/bold cyan]" if i == step else (f"[green]✓ {i}[/green]" if i < step else f"[dim]○ {i}[/dim]")
        for i in range(1, total + 1)
    )
    lines: list[RenderableType] = [Text.from_markup(f"{bar}   [bold]{safe_markup(title)}[/bold]")]
    if guide:
        lines.append(Text(guide, style="dim"))
    return Panel(Group(*lines), border_style="cyan", expand=False)


def render_catalog_table(
    models: list[Any],
    *,
    title: str = "开源 GGUF 模型目录",
    fetched_live: bool = False,
) -> Table:
    """Render categorized or search-result HuggingFace GGUF models as a crisp Rich table."""
    from crgpu.hf_catalog import CATEGORY_META, ModelCategory, format_count

    source_badge = "实时 HuggingFace Hub + 精选" if fetched_live else "内置精选预设（离线）"
    table = Table(
        title=safe_markup(f"{title} · [{source_badge}]"),
        box=box.HEAVY_HEAD,
        header_style="bold cyan",
        show_lines=False,
    )
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("模型仓库 (HuggingFace)", style="bold", max_width=42, overflow="ellipsis")
    table.add_column("类型", no_wrap=True)
    table.add_column("热度", justify="right", no_wrap=True)
    table.add_column("推荐卡型", justify="center", no_wrap=True)
    table.add_column("简介", max_width=36, overflow="ellipsis")

    for idx, m in enumerate(models, start=1):
        cat_label = CATEGORY_META.get(m.category, (str(m.category), "", ""))[0] if isinstance(m.category, ModelCategory) else str(m.category)
        if m.downloads or m.likes:
            heat = f"↓{format_count(m.downloads)} ❤{format_count(m.likes)}"
        else:
            heat = "⭐ 精选"
        gpu_style = "green" if m.recommended_gpu == "l4-24g" else ("cyan" if m.recommended_gpu == "rtx6000-48g" else "yellow")
        is_gated = bool(getattr(m, "is_gated", False))
        repo_cell: RenderableType = (
            Text.assemble(("🔒 ", "yellow"), (m.repo_id, "bold"))
            if is_gated
            else safe_markup(m.repo_id)
        )
        table.add_row(
            str(idx),
            repo_cell,
            safe_markup(cat_label),
            heat,
            Text(m.recommended_gpu, style=gpu_style),
            safe_markup(m.description),
        )
    return table


def render_gguf_files_table(
    repo_id: str,
    weights: list[Any],
    mmprojs: list[Any],
    *,
    limit: int = 12,
) -> Table:
    """Render inspected `.gguf` quantization files with VRAM and recommended GPU."""
    shown = weights[:limit]
    caption = (
        f"共发现 {len(weights)} 个单文件量化（展示前 {len(shown)} 个推荐档位）"
        + (f" · 检测到多模态视觉文件 {mmprojs[0].path} ({mmprojs[0].size_gb * 1000:.0f} MB)" if mmprojs else "")
    )
    table = Table(
        title=safe_markup(f"量化文件与显存匹配 · {repo_id}"),
        caption=safe_markup(caption),
        box=box.HEAVY_HEAD,
        header_style="bold cyan",
    )
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("量化档位", style="bold", no_wrap=True)
    table.add_column("文件体积", justify="right", no_wrap=True)
    table.add_column("预估显存", justify="right", no_wrap=True)
    table.add_column("推荐卡型", justify="center", no_wrap=True)
    table.add_column("AR 存储月费", justify="right", no_wrap=True)
    table.add_column("文件名")

    for idx, f in enumerate(shown, start=1):
        gpu_style = "green" if f.recommended_gpu == "l4-24g" else ("cyan" if f.recommended_gpu == "rtx6000-48g" else "yellow")
        table.add_row(
            str(idx),
            safe_markup(f.quant_label),
            f"{f.size_gb:.2f} GB" if f.size_gb > 0 else "-",
            f"~{f.estimated_vram_gb:.1f} GB",
            Text(f.recommended_gpu, style=gpu_style),
            f"${f.storage_usd_per_month:.2f}/月",
            safe_markup(f.path),
        )
    return table


def render_performance_table(
    predictions: list[Any],
    estimates: dict[str, CostEstimate],
    *,
    max_hourly_usd: float | None = None,
    model_label: str = "",
) -> Table:
    """Render calibrated GPU deployment performance, VRAM fit, and cost comparison."""
    first = predictions[0] if predictions else None
    subtitle = (
        f"{model_label + ' · ' if model_label else ''}"
        f"权重 {first.weight_gb:.2f} GB"
        + (f" + mmproj {first.mmproj_gb:.2f} GB" if first and first.mmproj_gb > 0 else "")
        + (f" · ctx={first.ctx_size}" if first else "")
    )
    table = Table(
        title=safe_markup(f"部署性能与显存预测 ({subtitle})"),
        caption="基于官方显存带宽 (L4 300 GB/s · 0.5x RTX Pro 6000 ~799 GB/s · 1x 1,597 GB/s) 与实机基准校准，误差约 ±15%",
        box=box.HEAVY_HEAD,
        header_style="bold cyan",
    )
    table.add_column("GPU 卡型", style="bold", no_wrap=True)
    table.add_column("小时价", justify="right", overflow="fold")
    if max_hourly_usd is not None:
        table.add_column("预算", justify="center", no_wrap=True)
    table.add_column("显存占用预测", overflow="fold")
    table.add_column("预测生成", justify="right", style="bold green", no_wrap=True)
    table.add_column("预测 Prefill", justify="right", overflow="fold")
    table.add_column("冷启 / 唤醒", justify="right", overflow="fold")

    for pred in predictions:
        est = estimates[pred.preset_id]
        fit_style = "green" if pred.vram_fit == "comfortable" else ("yellow" if pred.vram_fit == "tight" else "bold red")
        fit_label = "充裕" if pred.vram_fit == "comfortable" else ("偏紧" if pred.vram_fit == "tight" else "OOM!")
        vram_cell = Text(
            f"{pred.vram_total_gib:.1f}/{pred.vram_capacity_gib:.0f}G ({pred.vram_ratio:.0%} {fit_label})",
            style=fit_style,
        )
        row: list[Any] = [
            pred.preset_id,
            f"${est.max_total_usd_per_hour:.2f}/h ({format_cny(est.max_total_usd_per_hour)})",
        ]
        if max_hourly_usd is not None:
            ok = est.max_total_usd_per_hour <= max_hourly_usd + 1e-9
            row.append(Text("✅ 内", style="green") if ok else Text(f"❌ +${est.max_total_usd_per_hour - max_hourly_usd:.2f}", style="red"))
        row.extend(
            [
                vram_cell,
                f"{pred.decode_tok_s_low:.0f}–{pred.decode_tok_s_high:.0f} tok/s",
                f"{pred.prefill_tok_s_low:.0f}–{pred.prefill_tok_s_high:.0f}/s",
                f"~{pred.cold_load_sec:.0f}s / ~{pred.auto_wake_sec_low:.0f}–{pred.auto_wake_sec_high:.0f}s",
            ]
        )
        table.add_row(*row)
    return table


def render_doctor_report(report: Any) -> Table:
    """Render GCP + HuggingFace environment readiness checklist."""
    status_badge = "✅ 就绪" if report.ok else "⚠ 需完成配置"
    table = Table(
        title=safe_markup(f"crgpu 云端环境与鉴权体检 · [{status_badge}]"),
        caption="运行 `crgpu gcp-login` 一键完成 Google 登录、选项目与初始化 API/AR；运行 `crgpu hf-login` 解锁 🔒 Gated 模型",
        box=box.HEAVY_HEAD,
        header_style="bold cyan",
    )
    table.add_column("检查项", style="bold", no_wrap=True)
    table.add_column("状态", justify="center", no_wrap=True)
    table.add_column("当前状态", overflow="fold")
    table.add_column("下一步引导", overflow="fold")

    for chk in report.checks:
        if chk.status == "ok":
            badge = Text("✅ OK", style="bold green")
        elif chk.status == "warn":
            badge = Text("⚠ 提示", style="bold yellow")
        else:
            badge = Text("❌ 缺失", style="bold red")
        table.add_row(
            safe_markup(chk.label),
            badge,
            safe_markup(chk.detail),
            safe_markup(chk.hint or "-"),
        )
    return table
