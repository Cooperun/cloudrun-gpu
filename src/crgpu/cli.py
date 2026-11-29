"""Pure-CLI Typer entrypoint for `cloudrun-gpu` (`crgpu`)."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Annotated, Any

import typer
from rich.panel import Panel
from rich.text import Text

from crgpu import __version__
from crgpu.contracts import (
    AuthError,
    AuthMode,
    BudgetExceededError,
    BuildRequest,
    CrGpuEngineProtocol,
    CrGpuError,
    DeployRequest,
    GcloudError,
    GlobalConfig,
    HourlyBudgetPolicy,
    QuotaExceededError,
    RunnerType,
    RuntimeState,
    ServiceNotFoundError,
)
from crgpu.hf_catalog import CATEGORY_META, ModelCategory
from crgpu.perf import predict_performance
from crgpu.tui import CrGpuApp, get_hf_catalog
from crgpu.ui import (
    USD_TO_CNY,
    apply_sidecar_overhead,
    get_console,
    mask_secret_ref,
    redact_text,
    render_adopt_result,
    render_budget_exceeded,
    render_build_result,
    render_catalog_table,
    render_config_summary,
    render_deploy_plan,
    render_deploy_result,
    render_doctor_report,
    render_error,
    render_guard_ticks,
    render_performance_table,
    render_presets_table,
    render_sleep_result,
    render_status_table,
    render_test_result,
    render_wake_result,
    safe_markup,
)


def is_interactive_tty() -> bool:
    """Return True only when both stdin and stdout are attached to an interactive TTY."""
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False

# ---------------------------------------------------------------------------
# Lazy Engine Factory (supports FakeEngine injection in tests)
# ---------------------------------------------------------------------------

_ENGINE_FACTORY: Callable[[], CrGpuEngineProtocol] | None = None


def set_engine_factory(factory: Callable[[], CrGpuEngineProtocol] | None) -> None:
    """Override the engine factory (used by tests to inject a FakeEngine)."""
    global _ENGINE_FACTORY
    _ENGINE_FACTORY = factory


def get_engine() -> CrGpuEngineProtocol:
    """Return an engine instance via injected factory or lazy real CrGpuEngine import."""
    if _ENGINE_FACTORY is not None:
        return _ENGINE_FACTORY()
    from crgpu.engine import CrGpuEngine

    return CrGpuEngine()


# ---------------------------------------------------------------------------
# Exit Codes, Validation & JSON Serialization Helpers
# ---------------------------------------------------------------------------

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_BUDGET_EXCEEDED = 2
EXIT_QUOTA_EXCEEDED = 3
EXIT_NOT_FOUND = 4
EXIT_AUTH_ERROR = 5
EXIT_SLEEP_FAILED = 5
EXIT_GCLOUD_ERROR = 6

_VALID_REASONING_EFFORTS = {"", "none", "low", "medium", "high"}
_BUILD_OK_STATUSES = {"SUCCESS", "DRY_RUN"}
_SENSITIVE_ENV_KEYWORDS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL")
_SIDECAR_ONLY_RUNNERS = (RunnerType.OLLAMA, RunnerType.CUSTOM)


def _require_positive_float(flag: str, value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{flag} 必须是大于 0 的有限数值（当前值: {value}）。")
    return value


def _require_non_negative_float(flag: str, value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{flag} 必须是大于等于 0 的有限数值（当前值: {value}）。")
    return value


def _require_positive_int(flag: str, value: int) -> int:
    if value < 1:
        raise ValueError(f"{flag} 必须是大于等于 1 的整数（当前值: {value}）。")
    return value


def _resolve_effective_auth(runner: RunnerType, auth: AuthMode) -> tuple[AuthMode, bool]:
    """Mirror core engine auth upgrade: ollama/custom runners upgrade bearer -> sidecar."""
    if auth == AuthMode.BEARER and runner in _SIDECAR_ONLY_RUNNERS:
        return AuthMode.SIDECAR, True
    return auth, False


def _sanitize_value(obj: Any, *, key_name: str = "") -> Any:
    """Recursively convert dataclasses/enums and redact any secrets or credential refs."""
    if is_dataclass(obj) and not isinstance(obj, type):
        obj = asdict(obj)

    if isinstance(obj, Enum):
        return obj.value

    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if key_str == "secret_ref" and isinstance(v, str):
                sanitized[key_str] = mask_secret_ref(v)
            elif key_str == "extra_env" and isinstance(v, dict):
                sanitized[key_str] = {
                    ek: (
                        "[REDACTED]"
                        if any(word in str(ek).upper() for word in _SENSITIVE_ENV_KEYWORDS)
                        else redact_text(str(ev))
                    )
                    for ek, ev in v.items()
                }
            else:
                sanitized[key_str] = _sanitize_value(v, key_name=key_str)
        return sanitized

    if isinstance(obj, list):
        return [_sanitize_value(item) for item in obj]

    if isinstance(obj, tuple):
        return [_sanitize_value(item) for item in obj]

    if isinstance(obj, str):
        if key_name == "secret_ref":
            return mask_secret_ref(obj)
        return redact_text(obj)

    return obj


def _emit_json(payload: Any) -> None:
    """Write a single strict, ANSI-free JSON document to stdout."""
    clean = _sanitize_value(payload)
    typer.echo(json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False))


def _emit_jsonl(payload: Any) -> None:
    """Write a single compact JSONL line (strict RFC 8259, no ANSI) to stdout."""
    clean = _sanitize_value(payload)
    typer.echo(
        json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


def _fail_with_error(
    exc: Exception,
    *,
    json_output: bool = False,
    jsonl_output: bool = False,
    service_name: str = "",
    image: str = "",
) -> None:
    """Render a friendly, redacted error (or JSON error object) and exit non-zero."""
    emit = _emit_jsonl if jsonl_output else _emit_json

    if isinstance(exc, BudgetExceededError):
        if json_output:
            emit(
                {
                    "ok": False,
                    "error_type": "BudgetExceededError",
                    "message": redact_text(str(exc)),
                    "estimated_hourly_usd": exc.estimated_hourly_usd,
                    "max_hourly_usd": exc.max_hourly_usd,
                    "suggested_presets": exc.suggested_presets,
                }
            )
        else:
            get_console().print(
                render_budget_exceeded(exc, service_name=service_name, image=image)
            )
        raise typer.Exit(code=EXIT_BUDGET_EXCEEDED)

    if isinstance(exc, QuotaExceededError):
        if json_output:
            emit(
                {
                    "ok": False,
                    "error_type": "QuotaExceededError",
                    "message": redact_text(str(exc)),
                }
            )
        else:
            get_console().print(
                render_error(
                    "区域配额超限 (QuotaExceededError)",
                    str(exc),
                    hint="可更换更小内存的卡型（如 l4-24g / rtx6000-48g），或在 `crgpu init` 中核对区域内存配额。",
                )
            )
        raise typer.Exit(code=EXIT_QUOTA_EXCEEDED)

    if isinstance(exc, ServiceNotFoundError):
        if json_output:
            emit(
                {
                    "ok": False,
                    "error_type": "ServiceNotFoundError",
                    "message": redact_text(str(exc)),
                }
            )
        else:
            get_console().print(
                render_error(
                    "未找到托管服务 (ServiceNotFoundError)",
                    str(exc),
                    hint="运行 `crgpu status` 查看当前已纳管服务，或使用 `crgpu adopt` 纳管线上已有服务。",
                )
            )
        raise typer.Exit(code=EXIT_NOT_FOUND)

    if isinstance(exc, AuthError):
        if json_output:
            emit(
                {
                    "ok": False,
                    "error_type": "AuthError",
                    "message": redact_text(str(exc)),
                }
            )
        else:
            get_console().print(
                render_error(
                    "鉴权 / Keychain 失败 (AuthError)",
                    str(exc),
                    hint="请检查 macOS Keychain 解锁状态或凭据引用路径（keychain://...）。",
                )
            )
        raise typer.Exit(code=EXIT_AUTH_ERROR)

    if isinstance(exc, GcloudError):
        if json_output:
            emit(
                {
                    "ok": False,
                    "error_type": "GcloudError",
                    "message": redact_text(str(exc)),
                    "returncode": exc.returncode,
                    "stderr": redact_text(exc.stderr),
                }
            )
        else:
            get_console().print(
                render_error(
                    "gcloud 命令执行失败 (GcloudError)",
                    str(exc),
                    details=exc.stderr,
                    hint="请确认 gcloud 已登录、代理配置正确且目标区域支持该 GPU 卡型。",
                )
            )
        raise typer.Exit(code=EXIT_GCLOUD_ERROR)

    if isinstance(exc, (CrGpuError, ValueError, KeyError)):
        if json_output:
            emit(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "message": redact_text(str(exc)),
                }
            )
        else:
            get_console().print(render_error("操作失败", str(exc)))
        raise typer.Exit(code=EXIT_ERROR)

    # Catch-all boundary: never leak raw Python tracebacks or local secrets to terminal.
    err_type = type(exc).__name__
    safe_msg = redact_text(str(exc)) or err_type
    if json_output:
        emit({"ok": False, "error_type": err_type, "message": safe_msg})
    else:
        get_console().print(
            render_error(
                f"未预期错误 ({err_type})",
                safe_msg,
                hint="请检查配置与运行环境，如持续复现请运行 `crgpu status` 核对服务状态。",
            )
        )
    raise typer.Exit(code=EXIT_ERROR)


def _make_progress_printer(*, json_output: bool) -> Callable[[str], None] | None:
    if json_output:
        return None
    console = get_console()

    def _on_progress(message: str) -> None:
        console.print(f"[dim]▸ {safe_markup(message)}[/dim]")

    return _on_progress


# ---------------------------------------------------------------------------
# Typer Application
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="crgpu",
    help=(
        "GCP Cloud Run GPU 无服务器模型生命周期管理工具。\n\n"
        "首次使用只需运行一次 `crgpu setup` 完成一键引导，之后直接运行 `crgpu` 进入全屏分栏控制台"
        "（Services 批量休眠 / Deploy Studio 实时选模限预算 / 显存与吞吐预测）；"
        "也支持完整非交互子命令、生命周期 Hook 与 `--json` 自动化。"
    ),
    no_args_is_help=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"crgpu {__version__}")
        raise typer.Exit(code=EXIT_OK)


def _launch_tui(*, initial_tab: str = "tab-services") -> None:
    engine = get_engine()
    CrGpuApp(engine, initial_tab=initial_tab).run()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="显示 crgpu 版本号并退出。",
        ),
    ] = False,
) -> None:
    """crgpu 命令行主入口（交互终端下无参数运行直接进入全屏 Textual 控制台）。"""
    if ctx.invoked_subcommand is not None:
        return
    if is_interactive_tty():
        try:
            _launch_tui(initial_tab="tab-services")
        except typer.Exit:
            raise
        except Exception as exc:
            _fail_with_error(exc, json_output=False)
        return
    typer.echo(ctx.get_help())


@app.command("ui")
def ui_cmd(
    tab: Annotated[
        str,
        typer.Option(
            "--tab",
            help="初始打开的面板：services / deploy / matrix。",
        ),
    ] = "services",
) -> None:
    """启动全屏分栏 Textual TUI（Services / Deploy Studio / Budget & Perf）。"""
    tab_map = {
        "services": "tab-services",
        "deploy": "tab-deploy",
        "matrix": "tab-matrix",
    }
    try:
        if tab not in tab_map:
            raise ValueError(f"无效的 --tab 值 '{tab}'，可选: services / deploy / matrix。")
        _launch_tui(initial_tab=tab_map[tab])
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=False)


@app.command("menu")
def menu_cmd() -> None:
    """`crgpu ui` 别名：启动全屏分栏交互控制台。"""
    try:
        _launch_tui(initial_tab="tab-services")
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=False)


@app.command("predict")
def predict_cmd(
    size_gb: Annotated[
        float,
        typer.Option("--size-gb", "-s", help="模型权重文件体积（GB，如 Q6_K 27B 约 24.8）。"),
    ],
    mmproj_gb: Annotated[
        float,
        typer.Option("--mmproj-gb", help="可选多模态 mmproj 文件体积（GB，如 0.93）。"),
    ] = 0.0,
    gpu: Annotated[
        str | None,
        typer.Option("--gpu", "--preset", help="指定单个 GPU 卡型（留空自动对比全部卡型）。"),
    ] = None,
    ctx_size: Annotated[
        int,
        typer.Option("--ctx-size", help="上下文长度（默认 32768）。"),
    ] = 32768,
    n_parallel: Annotated[
        int,
        typer.Option("--n-parallel", help="并行推理槽位数（默认 2）。"),
    ] = 2,
    model: Annotated[
        str,
        typer.Option("--model", help="可选模型名提示（如 Qwen3-Coder-30B-A3B，用于自动识别 MoE 活跃参数）。"),
    ] = "",
    max_hourly: Annotated[
        float | None,
        typer.Option("--max-hourly", help="按小时账单上限（USD/h）标注卡型是否超预算。"),
    ] = None,
    zonal: Annotated[
        bool,
        typer.Option("--zonal/--no-zonal", help="按开启区域冗余计价（默认关闭省 ~36%）。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """预测不同 GPU 卡型下的显存占用、吐字速度 (tok/s)、Prefill 与 Zstd 冷启动耗时。"""
    try:
        _require_positive_float("--size-gb", size_gb)
        _require_non_negative_float("--mmproj-gb", mmproj_gb)
        _require_positive_int("--ctx-size", ctx_size)
        _require_positive_int("--n-parallel", n_parallel)
        if max_hourly is not None:
            _require_positive_float("--max-hourly", max_hourly)

        engine = get_engine()
        if gpu:
            presets = [engine.get_preset(gpu)]
        else:
            presets = engine.list_presets()

        estimates = {
            p.id: engine.estimate_cost(p.id, max_instances=1, zonal_redundancy=zonal)
            for p in presets
        }
        predictions = [
            predict_performance(
                p.id,
                weight_gb=size_gb,
                mmproj_gb=mmproj_gb,
                ctx_size=ctx_size,
                n_parallel=n_parallel,
                model_hint=model,
            )
            for p in presets
        ]

        if json_output:
            items: list[dict[str, Any]] = []
            for pred in predictions:
                est = estimates[pred.preset_id]
                entry: dict[str, Any] = {
                    "preset_id": pred.preset_id,
                    "estimate": asdict(est),
                    "prediction": asdict(pred),
                }
                if max_hourly is not None:
                    entry["within_budget"] = est.max_total_usd_per_hour <= max_hourly + 1e-9
                items.append(entry)
            _emit_json(
                {
                    "model": model,
                    "weight_gb": size_gb,
                    "mmproj_gb": mmproj_gb,
                    "ctx_size": ctx_size,
                    "n_parallel": n_parallel,
                    "max_hourly_usd": max_hourly,
                    "zonal_redundancy": zonal,
                    "predictions": items,
                }
            )
            return

        get_console().print(
            render_performance_table(
                predictions,
                estimates,
                max_hourly_usd=max_hourly,
                model_label=model,
            )
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


@app.command("catalog")
def catalog_cmd(
    category: Annotated[
        ModelCategory,
        typer.Option(
            "--category",
            "-c",
            help="模型分类：trending / general / coding / vision / abliterated / lightweight。",
        ),
    ] = ModelCategory.TRENDING,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="仅显示内置精选预设，不联网拉取 HuggingFace 热门榜。"),
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="最多展示的模型条数。"),
    ] = 10,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """按类型浏览热门开源 GGUF 模型（实时 HuggingFace 热门 + 精选预设）。"""
    try:
        _require_positive_int("--limit", limit)
        engine = get_engine()
        cfg = engine.load_config()
        hf_tok = engine.get_hf_token() if hasattr(engine, "get_hf_token") else None
        catalog = get_hf_catalog(cfg, hf_token=hf_tok)
        models, fetched_live = catalog.list_by_category(category, limit=limit, live=not offline)

        if json_output:
            _emit_json({"category": category.value, "fetched_live": fetched_live, "models": models})
            return

        label, _, _ = CATEGORY_META[category]
        get_console().print(render_catalog_table(models, title=label, fetched_live=fetched_live))
        if is_interactive_tty() and models:
            get_console().print(
                "[dim]💡 提示：运行 `crgpu ui --tab deploy` 可在全屏 Deploy Studio 中直接选行解析量化、看实时显存/速度预测并部署。[/dim]"
            )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


@app.command("search")
def search_cmd(
    query: Annotated[str, typer.Argument(help="HuggingFace GGUF 搜索关键词（如 qwen3 / deepseek / coder / vl）。")],
    sort: Annotated[
        str,
        typer.Option("--sort", help="排序方式：trendingScore（热门趋势）/ downloads（月下载）/ likes（点赞）。"),
    ] = "trendingScore",
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="最多返回的结果条数。"),
    ] = 12,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """实时搜索 HuggingFace 开源 GGUF 模型并查看推荐卡型。"""
    try:
        if sort not in {"trendingScore", "downloads", "likes"}:
            raise ValueError(f"无效的 --sort 值 '{sort}'，可选: trendingScore / downloads / likes。")
        _require_positive_int("--limit", limit)
        engine = get_engine()
        cfg = engine.load_config()
        hf_tok = engine.get_hf_token() if hasattr(engine, "get_hf_token") else None
        catalog = get_hf_catalog(cfg, hf_token=hf_tok)
        models = catalog.search_models(query, sort=sort, limit=limit)

        if json_output:
            _emit_json({"query": query, "sort": sort, "models": models})
            return

        if not models:
            get_console().print(f"[yellow]未在 HuggingFace 找到包含 '{safe_markup(query)}' 的 GGUF 模型。[/yellow]")
            return

        get_console().print(
            render_catalog_table(models, title=f"HuggingFace 实时搜索: {query}", fetched_live=True)
        )
        if is_interactive_tty():
            get_console().print(
                "[dim]💡 提示：运行 `crgpu ui --tab deploy` 按 `/` 可在全屏 TUI 中实时搜索并直接选量化部署。[/dim]"
            )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


@app.command("hf-login")
def hf_login_cmd(
    status: Annotated[
        bool,
        typer.Option("--status", help="仅查看当前 HuggingFace 登录授权状态（不输出明文 Token）。"),
    ] = False,
    logout: Annotated[
        bool,
        typer.Option("--logout", help="清除本地 Keychain 中的 HF Token 与配置引用。"),
    ] = False,
    token_stdin: Annotated[
        bool,
        typer.Option("--token-stdin", help="从标准输入读取 HF Token（避免明文进入 Shell 历史）。"),
    ] = False,
    secret_name: Annotated[
        str,
        typer.Option("--secret-name", help="GCP Secret Manager 密钥名称（默认 crgpu-hf-token）。"),
    ] = "crgpu-hf-token",
    sync_gcp: Annotated[
        bool,
        typer.Option("--sync-gcp/--no-sync-gcp", help="同步至 GCP Secret Manager 并授予 Cloud Build 读取权限（用于构建需授权的 Gated 模型）。"),
    ] = True,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """配置 HuggingFace Read Token（存入 macOS Keychain + GCP Secret Manager，用于拉取需登录的 Gated GGUF 模型）。"""
    try:
        engine = get_engine()
        if status:
            info = engine.hf_auth_status()
            if json_output:
                _emit_json(info)
                return
            console = get_console()
            if info["configured"]:
                console.print(
                    Panel(
                        f"状态: [bold green]✓ 已配置云端与本地授权[/bold green]\n"
                        f"账号: [bold cyan]{safe_markup(info['username'] or '(已验证)')}[/bold cyan]\n"
                        f"本地 Keychain: [dim]{safe_markup(info['keychain_ref'])}[/dim]\n"
                        f"GCP Secret Manager: [bold]{safe_markup(info['secret_name'])}[/bold]",
                        title="HuggingFace 授权状态",
                        border_style="green",
                        expand=False,
                    )
                )
            else:
                console.print(
                    Panel(
                        "状态: [yellow]未配置 HuggingFace Token（仅可免密构建公开模型）[/yellow]\n"
                        "运行 [bold cyan]crgpu hf-login[/bold cyan] 可安全绑定 Read Token 以拉取带 🔒 标记的 Gated 模型。",
                        title="HuggingFace 授权状态",
                        border_style="yellow",
                        expand=False,
                    )
                )
            return

        if logout:
            engine.clear_hf_auth()
            if json_output:
                _emit_json({"ok": True, "logged_out": True})
            else:
                get_console().print("[green]✓ 已清除本地 HuggingFace Token 与配置引用。[/green]")
            return

        if token_stdin:
            raw_token = sys.stdin.read().strip()
        else:
            if not json_output:
                get_console().print(
                    "[dim]提示：请前往 https://huggingface.co/settings/tokens 创建 Read 权限 Token；"
                    "若要构建 Gated 模型，还需先在对应模型网页点击 Agree 同意许可协议。[/dim]"
                )
            raw_token = typer.prompt("请粘贴 HuggingFace Read Token (输入已隐藏)", hide_input=True).strip()

        res = engine.configure_hf_auth(
            raw_token,
            secret_name=secret_name,
            sync_gcp=sync_gcp,
            on_progress=_make_progress_printer(json_output=json_output),
        )
        if json_output:
            _emit_json(res)
            return
        get_console().print(
            Panel(
                f"账号: [bold cyan]{safe_markup(res['username'])}[/bold cyan]\n"
                f"本地 Keychain: [dim]{safe_markup(res['keychain_ref'])}[/dim]\n"
                f"GCP Secret Manager: [bold green]{safe_markup(res['secret_name'] or '(未同步)')}[/bold green]\n"
                "[dim]Cloud Build 将通过 availableSecrets.secretManager 注入 HF_TOKEN，YAML 与日志均零明文。[/dim]",
                title="✅ HuggingFace 授权配置完成",
                border_style="green",
                expand=False,
            )
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


@app.command("doctor")
def doctor_cmd(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """一键检查 Google Cloud 鉴权、项目结算、必需 API、AR 仓库与 HuggingFace 授权状态。"""
    try:
        engine = get_engine()
        report = engine.gcp_doctor()
        if json_output:
            _emit_json(report)
            return
        get_console().print(render_doctor_report(report))
        if not report.ok:
            raise typer.Exit(code=EXIT_ERROR)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


@app.command("gcp-login")
def gcp_login_cmd(
    project: Annotated[
        str | None,
        typer.Option("--project", help="指定要绑定的 GCP Project ID（留空时交互列出你的项目供选择）。"),
    ] = None,
    region: Annotated[
        str | None,
        typer.Option("--region", help="GCP 区域（默认 us-central1，RTX Pro 6000 / L4 支持最全）。"),
    ] = None,
    bootstrap: Annotated[
        bool,
        typer.Option("--bootstrap/--no-bootstrap", help="自动开启 Cloud Run / Cloud Build / AR / Secret Manager API 并创建缺失仓库。"),
    ] = True,
    reauth: Annotated[
        bool,
        typer.Option("--reauth", help="即使已登录，也强制重新打开 Google 浏览器登录切换账号。"),
    ] = False,
    no_browser: Annotated[
        bool,
        typer.Option("--no-browser", help="远程 SSH / 无浏览器环境使用 --no-launch-browser 粘贴授权码登录。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """引导完成 Google Cloud 账号登录、选择 GCP Project，并一键初始化所需 API 与 Artifact Registry。"""
    try:
        engine = get_engine()
        cfg = engine.load_config()
        console = get_console()

        # 1. Check gcloud CLI & active account
        report = engine.gcp_doctor()
        if not report.gcloud_path:
            raise GcloudError(
                "未检测到 gcloud CLI。请先安装：\n"
                "  macOS: brew install --cask google-cloud-sdk\n"
                "  官方安装文档: https://cloud.google.com/sdk/docs/install"
            )

        if reauth or not report.active_account:
            if json_output:
                raise AuthError("尚未登录 Google Cloud 账号，请在交互终端运行 `crgpu gcp-login` 或 `gcloud auth login`。")
            console.print("[cyan]▸ 正在启动 Google Cloud 官方 OAuth 登录（将在浏览器打开授权页）...[/cyan]")
            rc = engine.gcp_interactive_login(no_browser=no_browser)
            if rc != 0:
                raise AuthError(f"gcloud auth login 未成功完成（退出码 {rc}）。")

        # 2. Pick or validate GCP project
        chosen_project = (project or "").strip()
        if not chosen_project:
            if cfg.project_id and cfg.project_id != "my-gcp-project" and json_output:
                chosen_project = cfg.project_id
            else:
                projects = engine.list_gcp_projects(limit=20)
                if not projects:
                    raise CrGpuError(
                        "当前 Google 账号下未发现可用 GCP 项目。请先前往 https://console.cloud.google.com/projectcreate 创建项目并绑定结算账号。"
                    )
                if json_output or len(projects) == 1:
                    chosen_project = projects[0]["project_id"]
                else:
                    console.print("\n[bold cyan]可用 GCP 项目列表：[/bold cyan]")
                    default_idx = 1
                    for idx, item in enumerate(projects, start=1):
                        mark = " (当前)" if item["project_id"] == cfg.project_id else ""
                        if mark:
                            default_idx = idx
                        console.print(
                            f"  [bold]{idx}.[/bold] {safe_markup(item['project_id'])} "
                            f"[dim]({safe_markup(item['name'])} · #{safe_markup(item['project_number'])}){mark}[/dim]"
                        )
                    choice = typer.prompt("请输入项目编号或 Project ID", default=str(default_idx)).strip()
                    if choice.isdigit() and 1 <= int(choice) <= len(projects):
                        chosen_project = projects[int(choice) - 1]["project_id"]
                    else:
                        chosen_project = choice

        chosen_region = (region or cfg.region or "us-central1").strip()
        boot_info: dict[str, Any] = {}
        if bootstrap:
            boot_info = engine.bootstrap_gcp(
                project_id=chosen_project,
                region=chosen_region,
                on_progress=_make_progress_printer(json_output=json_output),
            )
        else:
            cfg.project_id = chosen_project
            cfg.region = chosen_region
            engine.save_config(cfg)

        final_report = engine.gcp_doctor()
        if json_output:
            _emit_json({"ok": final_report.ok, "bootstrap": boot_info, "doctor": final_report})
            return
        console.print(render_doctor_report(final_report))
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


@app.command("setup")
def setup_cmd(
    project: Annotated[
        str | None,
        typer.Option("--project", help="可选：直接指定 GCP Project ID（留空时自动探测或列出供选）。"),
    ] = None,
    region: Annotated[
        str | None,
        typer.Option("--region", help="GCP 区域（默认 us-central1）。"),
    ] = None,
    max_hourly: Annotated[
        float | None,
        typer.Option("--max-hourly", help="默认小时账单硬上限（USD/h，默认 2.0）。"),
    ] = None,
    no_browser: Annotated[
        bool,
        typer.Option("--no-browser", help="远程 SSH / 无浏览器环境使用授权码完成 Google 登录。"),
    ] = False,
    skip_hf: Annotated[
        bool,
        typer.Option("--skip-hf", help="跳过可选的 HuggingFace 授权步骤（公开开源模型无需登录）。"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="尽量复用本机已探测到的账号/项目与默认参数，减少确认交互。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """首次使用一站式引导（只需运行这一条命令）：自动复用本机登录态 -> 绑定 GCP 项目并初始化 API/AR -> 可选跳过 HF 登录。"""
    import os

    try:
        if max_hourly is not None:
            _require_positive_float("--max-hourly", max_hourly)

        engine = get_engine()
        cfg = engine.load_config()
        console = get_console()

        if not json_output:
            console.print(
                Panel(
                    "只需 [bold cyan]1 个必选登录（Google Cloud）[/bold cyan] 即可部署全部公开开源 GGUF 模型。\n"
                    "[dim]• 不需要配 gcloud application-default (ADC)\n"
                    "• 公开模型无需配置 HuggingFace Token（仅带 🔒 的 Gated 仓库需要）\n"
                    "• 本向导会自动复用你本机已有的登录态、代理与默认项目[/dim]",
                    title="🚀 crgpu 3 分钟零门槛一键引导",
                    border_style="cyan",
                    expand=False,
                )
            )

        # Auto-detect proxy from environment if not configured yet
        if not cfg.proxy_url:
            env_proxy = (
                os.environ.get("HTTPS_PROXY")
                or os.environ.get("https_proxy")
                or os.environ.get("HTTP_PROXY")
                or os.environ.get("http_proxy")
                or ""
            ).strip()
            if env_proxy and "@" not in env_proxy:
                cfg.proxy_url = env_proxy
                engine.save_config(cfg)
                if not json_output:
                    console.print(f"[dim]▸ 已自动识别本机代理: {safe_markup(env_proxy)}[/dim]")

        # ---------------- Step 1/3: Google Cloud CLI & OAuth ----------------
        if not json_output:
            console.print("\n[bold cyan][1/3] 检查 Google Cloud CLI 与账号登录[/bold cyan]")
        report = engine.gcp_doctor()
        if not report.gcloud_path:
            raise GcloudError(
                "未检测到 gcloud CLI。请先安装 Google Cloud CLI：\n"
                "  macOS: brew install --cask google-cloud-sdk\n"
                "  官方文档: https://cloud.google.com/sdk/docs/install\n"
                "安装完成后重新运行 `crgpu setup` 即可。"
            )
        if not cfg.gcloud_bin and report.gcloud_path:
            cfg.gcloud_bin = report.gcloud_path
            engine.save_config(cfg)

        if report.active_account:
            if not json_output:
                console.print(f"[green]✓ 已自动复用 Google 账号: {safe_markup(report.active_account)}（无需重复登录）[/green]")
        else:
            if json_output:
                raise AuthError("尚未登录 Google Cloud，请在交互终端运行 `crgpu setup`。")
            console.print("[cyan]▸ 即将打开浏览器完成 Google 官方登录（仅需这一次）...[/cyan]")
            rc = engine.gcp_interactive_login(no_browser=no_browser)
            if rc != 0:
                raise AuthError(f"Google Cloud 登录未完成（退出码 {rc}）。")

        # ---------------- Step 2/3: Project + Hourly Cap + Auto Bootstrap ----------------
        if not json_output:
            console.print("\n[bold cyan][2/3] 绑定 GCP 项目并自动初始化 API / 镜像仓[/bold cyan]")
        default_gcloud_proj = engine.configured_default_gcp_project() if hasattr(engine, "configured_default_gcp_project") else ""
        chosen_project = (project or "").strip()
        if not chosen_project:
            existing_valid = cfg.project_id if (cfg.project_id and cfg.project_id != "my-gcp-project") else default_gcloud_proj
            projects = engine.list_gcp_projects(limit=20)
            if not projects and not existing_valid:
                raise CrGpuError(
                    "当前账号下未找到可用 GCP 项目。请先前往 https://console.cloud.google.com/projectcreate 创建一个项目并关联结算账号。"
                )
            if yes or json_output:
                chosen_project = existing_valid or projects[0]["project_id"]
            elif len(projects) == 1:
                chosen_project = projects[0]["project_id"]
                console.print(f"[green]✓ 自动选中唯一项目: {safe_markup(chosen_project)}[/green]")
            else:
                default_idx = 1
                for idx, item in enumerate(projects, start=1):
                    mark = " (推荐)" if item["project_id"] == existing_valid else ""
                    if mark:
                        default_idx = idx
                    console.print(
                        f"  [bold]{idx}.[/bold] {safe_markup(item['project_id'])} "
                        f"[dim]({safe_markup(item['name'])} · #{safe_markup(item['project_number'])}){mark}[/dim]"
                    )
                raw_choice = typer.prompt("选择项目编号或直接回车使用推荐项目", default=str(default_idx)).strip()
                if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(projects):
                    chosen_project = projects[int(raw_choice) - 1]["project_id"]
                else:
                    chosen_project = raw_choice

        chosen_region = (region or cfg.region or "us-central1").strip()
        chosen_cap = max_hourly if max_hourly is not None else cfg.default_max_hourly_usd
        if not yes and not json_output:
            if max_hourly is None:
                chosen_cap = typer.prompt("默认小时账单硬上限 (USD/h，回车默认 2.0 覆盖 L4 与 48G RTX6000)", default=chosen_cap, type=float)
                _require_positive_float("--max-hourly", chosen_cap)
        cfg.default_max_hourly_usd = chosen_cap
        engine.save_config(cfg)

        boot_info = engine.bootstrap_gcp(
            project_id=chosen_project,
            region=chosen_region,
            on_progress=_make_progress_printer(json_output=json_output),
        )

        # ---------------- Step 3/3: Optional HuggingFace Auth ----------------
        hf_info: dict[str, Any] = {"skipped": True}
        if not json_output:
            console.print("\n[bold cyan][3/3] HuggingFace 授权（可选 —— 公开模型无需配置，直接回车即可跳过）[/bold cyan]")
        if cfg.hf_token_secret_name:
            hf_info = {"skipped": False, "already_configured": True, "username": cfg.hf_username}
            if not json_output:
                console.print(f"[green]✓ 已复用 HuggingFace 授权 (@{safe_markup(cfg.hf_username or cfg.hf_token_secret_name)})[/green]")
        elif not skip_hf and not yes and not json_output:
            local_tok, tok_source = engine.detect_local_hf_token() if hasattr(engine, "detect_local_hf_token") else ("", "")
            if local_tok:
                reuse = typer.confirm(
                    f"检测到本机已有 HuggingFace Token ({tok_source})，要一键同步给云端构建（解锁 🔒 模型）吗？",
                    default=True,
                )
                if reuse:
                    hf_info = engine.configure_hf_auth(local_tok, on_progress=_make_progress_printer(json_output=False))
                    console.print(f"[green]✓ 已自动复用并同步 HF 授权 (@{safe_markup(hf_info['username'])})[/green]")
            else:
                console.print("[dim]90%+ 开源 GGUF 无需登录即可直接部署；以后遇到带 🔒 的模型也可在 TUI 按 h 随时补配。[/dim]")
                raw_hf = typer.prompt("粘贴 HuggingFace Read Token（或直接回车跳过）", default="", hide_input=True, show_default=False).strip()
                if raw_hf:
                    hf_info = engine.configure_hf_auth(raw_hf, on_progress=_make_progress_printer(json_output=False))
                    console.print(f"[green]✓ HF 授权已配置 (@{safe_markup(hf_info['username'])})[/green]")
                else:
                    console.print("[dim]▸ 已跳过 HuggingFace 授权（所有公开开源模型已可直接部署）。[/dim]")

        final_report = engine.gcp_doctor()
        if json_output:
            _emit_json({"ok": final_report.ok, "bootstrap": boot_info, "hf": hf_info, "doctor": final_report})
            return

        console.print("")
        console.print(render_doctor_report(final_report))
        if final_report.ok:
            console.print(
                "\n[bold green]🎉 全部就绪！现在直接运行 `crgpu` 即可进入全屏控制台挑选并部署开源模型。[/bold green]"
            )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


# ---------------------------------------------------------------------------
# 1. crgpu init
# ---------------------------------------------------------------------------


@app.command("init")
def init_cmd(
    project: Annotated[str | None, typer.Option("--project", help="GCP Project ID。")] = None,
    region: Annotated[str | None, typer.Option("--region", help="GCP 区域（如 us-central1）。")] = None,
    gcloud_bin: Annotated[
        str | None,
        typer.Option("--gcloud-bin", help="gcloud 可执行文件路径（留空自动探测）。"),
    ] = None,
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="可选代理地址（如 http://127.0.0.1:7890）。"),
    ] = None,
    default_max_hourly: Annotated[
        float | None,
        typer.Option("--default-max-hourly", help="默认小时账单上限（USD/h）。"),
    ] = None,
    memory_quota: Annotated[
        int | None,
        typer.Option("--memory-quota", help="区域内存配额（GiB，us-central1 默认 40）。"),
    ] = None,
    post_deploy_hook: Annotated[
        str | None,
        typer.Option("--post-deploy-hook", help="通用部署后生命周期 Hook 命令/脚本路径（接收 CRGPU_* 安全环境变量）。"),
    ] = None,
    post_wake_hook: Annotated[
        str | None,
        typer.Option("--post-wake-hook", help="通用唤醒后生命周期 Hook 命令/脚本路径。"),
    ] = None,
    post_sleep_hook: Annotated[
        str | None,
        typer.Option("--post-sleep-hook", help="通用休眠后生命周期 Hook 命令/脚本路径。"),
    ] = None,
    gateway_type: Annotated[
        str | None,
        typer.Option("--gateway-type", help="可选网关适配器类型：none（默认）/ new-api。"),
    ] = None,
    new_api_url: Annotated[
        str | None,
        typer.Option("--new-api-url", help="可选：外部 New API 网关服务地址。"),
    ] = None,
    new_api_creds: Annotated[
        str | None,
        typer.Option("--new-api-creds", help="可选：外部 New API 网关凭据文件路径。"),
    ] = None,
    new_api_env: Annotated[
        str | None,
        typer.Option("--new-api-env", help="可选：外部 New API gateway.env 路径。"),
    ] = None,
    resman_dir: Annotated[
        str | None,
        typer.Option("--resman-dir", help="可选：外部资产台账项目目录。"),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="非交互模式，直接使用传参或默认值保存配置。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """初始化或更新 ~/.config/crgpu/config.toml 全局配置。"""
    try:
        if default_max_hourly is not None:
            _require_positive_float("--default-max-hourly", default_max_hourly)
        if memory_quota is not None:
            _require_positive_int("--memory-quota", memory_quota)
        if gateway_type is not None and gateway_type not in {"none", "new-api"}:
            raise ValueError(f"无效的 --gateway-type 值 '{gateway_type}'，可选: none / new-api。")

        engine = get_engine()
        try:
            cfg = engine.load_config()
        except Exception:
            cfg = GlobalConfig()

        if project is not None:
            cfg.project_id = project
        if region is not None:
            cfg.region = region
        if gcloud_bin is not None:
            cfg.gcloud_bin = gcloud_bin
        if proxy is not None:
            cfg.proxy_url = proxy
        if default_max_hourly is not None:
            cfg.default_max_hourly_usd = default_max_hourly
        if memory_quota is not None:
            cfg.regional_memory_quota_gi = memory_quota
        if post_deploy_hook is not None:
            cfg.post_deploy_hook = post_deploy_hook
        if post_wake_hook is not None:
            cfg.post_wake_hook = post_wake_hook
        if post_sleep_hook is not None:
            cfg.post_sleep_hook = post_sleep_hook
        if gateway_type is not None:
            cfg.gateway_type = gateway_type
        if new_api_url is not None:
            cfg.new_api_url = new_api_url
        if new_api_creds is not None:
            cfg.new_api_creds_file = new_api_creds
        if new_api_env is not None:
            cfg.new_api_gateway_env = new_api_env
        if resman_dir is not None:
            cfg.resman_project_dir = resman_dir

        if not yes and not json_output:
            if project is None:
                cfg.project_id = typer.prompt("GCP Project ID", default=cfg.project_id)
            if region is None:
                cfg.region = typer.prompt("GCP Region", default=cfg.region)
            if gcloud_bin is None:
                cfg.gcloud_bin = typer.prompt(
                    "gcloud 路径（留空自动探测）",
                    default=cfg.gcloud_bin,
                )
            if proxy is None:
                cfg.proxy_url = typer.prompt(
                    "代理地址（可选，留空跳过）",
                    default=cfg.proxy_url,
                )
            if default_max_hourly is None:
                cfg.default_max_hourly_usd = typer.prompt(
                    "默认小时账单上限 (USD/h)",
                    default=cfg.default_max_hourly_usd,
                    type=float,
                )
            if memory_quota is None:
                cfg.regional_memory_quota_gi = typer.prompt(
                    "区域内存配额 (GiB)",
                    default=cfg.regional_memory_quota_gi,
                    type=int,
                )
            if post_deploy_hook is None:
                cfg.post_deploy_hook = typer.prompt(
                    "部署后 Hook 命令/脚本（可选，留空跳过，示例见 examples/hooks/）",
                    default=cfg.post_deploy_hook,
                )

        _require_positive_float("--default-max-hourly", cfg.default_max_hourly_usd)
        _require_positive_int("--memory-quota", cfg.regional_memory_quota_gi)

        saved_path = engine.save_config(cfg)
        if json_output:
            _emit_json({"ok": True, "config_path": saved_path, "config": cfg})
        else:
            get_console().print(render_config_summary(cfg, saved_path=saved_path))
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


# ---------------------------------------------------------------------------
# 2. crgpu presets
# ---------------------------------------------------------------------------


@app.command("presets")
def presets_cmd(
    max_hourly: Annotated[
        float | None,
        typer.Option("--max-hourly", help="按小时账单上限（USD/h）标记卡型是否在预算内。"),
    ] = None,
    zonal: Annotated[
        bool,
        typer.Option("--zonal/--no-zonal", help="按开启 GPU 区域冗余计价（默认关闭可省 ~36%）。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """查看全部 GPU 卡型规格、实时小时价与小时预算匹配结果。"""
    try:
        if max_hourly is not None:
            _require_positive_float("--max-hourly", max_hourly)

        engine = get_engine()
        presets = engine.list_presets()
        estimates = {
            preset.id: engine.estimate_cost(preset.id, max_instances=1, zonal_redundancy=zonal)
            for preset in presets
        }

        if json_output:
            items: list[dict[str, Any]] = []
            for preset in presets:
                est = estimates[preset.id]
                entry: dict[str, Any] = {
                    "preset": asdict(preset),
                    "estimate": asdict(est),
                    "estimated_cny_per_hour": round(est.per_instance_usd_per_hour * USD_TO_CNY, 2),
                }
                if max_hourly is not None:
                    entry["within_budget"] = est.max_total_usd_per_hour <= max_hourly + 1e-9
                items.append(entry)
            _emit_json(
                {
                    "zonal_redundancy": zonal,
                    "max_hourly_usd": max_hourly,
                    "presets": items,
                }
            )
            return

        get_console().print(
            render_presets_table(
                presets,
                estimates,
                max_hourly_usd=max_hourly,
                zonal=zonal,
            )
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


# ---------------------------------------------------------------------------
# 3. crgpu build
# ---------------------------------------------------------------------------


@app.command("build")
def build_cmd(
    name: Annotated[str, typer.Option("--name", help="产物与镜像短名称。")],
    hf: Annotated[str, typer.Option("--hf", help="HuggingFace 仓库（如 owner/model-GGUF）。")],
    gguf: Annotated[str, typer.Option("--gguf", help="目标 GGUF 模型文件名。")],
    mmproj: Annotated[
        str | None,
        typer.Option("--mmproj", help="可选多模态投影器 mmproj GGUF 文件名。"),
    ] = None,
    tag: Annotated[str, typer.Option("--tag", help="Artifact Registry 镜像标签。")] = "latest",
    base_image: Annotated[
        str,
        typer.Option("--base-image", help="自定义基础镜像（留空使用默认 CUDA llama.cpp）。"),
    ] = "",
    keep_gcs: Annotated[
        bool,
        typer.Option("--keep-gcs", help="构建完成后保留 GCS 暂存 GGUF 文件（默认自动清理）。"),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="仅生成并高亮输出 Cloud Build YAML，不提交云端构建。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """从 HuggingFace GGUF 通过 Cloud Build 构建 Zstd 流式加载镜像。"""
    try:
        engine = get_engine()
        if not dry_run and not json_output and is_interactive_tty() and hasattr(engine, "check_hf_file_access"):
            probe = engine.check_hf_file_access(hf, gguf)
            if probe.get("state") == "need_agree":
                import webbrowser

                repo_url = str(probe.get("repo_url") or f"https://huggingface.co/{hf}")
                console = get_console()
                console.print(
                    Panel(
                        f"{safe_markup(str(probe.get('message') or ''))}\n\n"
                        f"[bold cyan]协议链接: {safe_markup(repo_url)}[/bold cyan]",
                        title="🔒 需在 HuggingFace 网页同意模型协议",
                        border_style="yellow",
                        expand=False,
                    )
                )
                if typer.confirm("要现在用浏览器打开协议页，并在点击 Agree 后直接继续构建吗？", default=True):
                    webbrowser.open(repo_url)
                    typer.prompt("在浏览器点击 Agree / Submit 后，按回车重新校验权限", default="", show_default=False)
        req = BuildRequest(
            name=name,
            hf_repo=hf,
            gguf_file=gguf,
            mmproj_file=mmproj,
            base_image=base_image,
            tag=tag,
            cleanup_gcs=not keep_gcs,
            dry_run=dry_run,
        )
        result = engine.build_image(
            req,
            on_progress=_make_progress_printer(json_output=json_output),
        )
        status_upper = (result.status or "UNKNOWN").strip().upper()
        if json_output:
            _emit_json(result)
        else:
            get_console().print(render_build_result(result))

        if status_upper not in _BUILD_OK_STATUSES:
            raise typer.Exit(code=EXIT_ERROR)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


# ---------------------------------------------------------------------------
# 4. crgpu deploy
# ---------------------------------------------------------------------------


def _prompt_select_preset(
    engine: CrGpuEngineProtocol,
    *,
    max_hourly_usd: float | None,
    zonal: bool,
    max_instances: int = 1,
    sidecar: bool = False,
) -> str:
    """Render presets table (matching instance count & sidecar overhead) and prompt user."""
    presets = engine.list_presets()
    if not presets:
        raise ValueError("引擎未提供任何可用 GPU 卡型。")

    estimates = {}
    for p in presets:
        est = engine.estimate_cost(p.id, max_instances=max_instances, zonal_redundancy=zonal)
        estimates[p.id] = apply_sidecar_overhead(est) if sidecar else est

    console = get_console()
    console.print(
        render_presets_table(
            presets,
            estimates,
            max_hourly_usd=max_hourly_usd,
            zonal=zonal,
            max_instances=max_instances,
            sidecar=sidecar,
        )
    )

    valid_ids = [p.id for p in presets]
    default_id = valid_ids[0]
    if max_hourly_usd is not None:
        affordable = [
            p.id
            for p in presets
            if estimates[p.id].max_total_usd_per_hour <= max_hourly_usd + 1e-9
        ]
        if affordable:
            default_id = affordable[-1]

    while True:
        choice = typer.prompt(
            f"请选择 GPU 卡型 ({'/'.join(valid_ids)})",
            default=default_id,
        ).strip()
        if choice in valid_ids:
            return choice
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(valid_ids):
                return valid_ids[idx]
        console.print(f"[red]无效卡型 '{safe_markup(choice)}'，可选值: {', '.join(valid_ids)}[/red]")


@app.command("deploy")
def deploy_cmd(
    name: Annotated[
        str | None,
        typer.Option(
            "--name",
            help="Cloud Run 服务名称（小写字母、数字与连字符）。",
            rich_help_panel="核心部署参数",
        ),
    ] = None,
    image: Annotated[
        str | None,
        typer.Option(
            "--image",
            help="镜像地址（完整 AR URI、短名或外部镜像）。",
            rich_help_panel="核心部署参数",
        ),
    ] = None,
    gpu: Annotated[
        str | None,
        typer.Option(
            "--gpu",
            "--preset",
            help="GPU 卡型 ID（l4-24g / rtx6000-48g / rtx6000-96g；缺省时交互选择）。",
            rich_help_panel="核心部署参数",
        ),
    ] = None,
    max_hourly: Annotated[
        float | None,
        typer.Option(
            "--max-hourly",
            help="小时账单硬上限（USD/h，缺省读取全局默认值）。",
            rich_help_panel="小时账单与休眠策略",
        ),
    ] = None,
    auto_sleep: Annotated[
        int,
        typer.Option(
            "--auto-sleep",
            help="唤醒后自动休眠时长（分钟，0 表示关闭；由 `crgpu guard` 强制执行）。",
            rich_help_panel="小时账单与休眠策略",
        ),
    ] = 30,
    idle_sleep: Annotated[
        int,
        typer.Option(
            "--idle-sleep",
            help="空闲休眠策略阈值（分钟，0=关闭；当前作为策略元数据记录，实际无请求自动缩容由 Cloud Run 平台接管）。",
            rich_help_panel="小时账单与休眠策略",
        ),
    ] = 10,
    max_instances: Annotated[
        int,
        typer.Option(
            "--max-instances",
            help="最大弹性实例数（默认 1，严格控制峰值小时账单）。",
            rich_help_panel="小时账单与休眠策略",
        ),
    ] = 1,
    zonal: Annotated[
        bool,
        typer.Option(
            "--zonal/--no-zonal",
            help="是否开启 GPU 区域冗余（默认 --no-zonal 省 ~36%）。",
            rich_help_panel="小时账单与休眠策略",
        ),
    ] = False,
    auth: Annotated[
        AuthMode,
        typer.Option(
            "--auth",
            help="鉴权模式：bearer（原生 Key）/ sidecar（代理，ollama/custom 自动升级）/ iam。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = AuthMode.BEARER,
    runner: Annotated[
        RunnerType,
        typer.Option(
            "--runner",
            help="推理运行时：llama.cpp / vllm / sglang / ollama / custom。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = RunnerType.LLAMA_CPP,
    model_alias: Annotated[
        str,
        typer.Option(
            "--model-alias",
            help="对外暴露的 OpenAI 模型名（默认同服务名）。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = "",
    model_path: Annotated[
        str,
        typer.Option(
            "--model-path",
            help="容器内模型路径（如 /models/model.gguf）。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = "",
    mmproj_path: Annotated[
        str,
        typer.Option(
            "--mmproj-path",
            help="容器内可选 mmproj 路径。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = "",
    ctx_size: Annotated[
        int,
        typer.Option(
            "--ctx-size",
            help="上下文长度（默认 65536）。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = 65536,
    n_parallel: Annotated[
        int,
        typer.Option(
            "--n-parallel",
            help="并行推理槽位数（默认 2）。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = 2,
    reasoning_effort: Annotated[
        str,
        typer.Option(
            "--reasoning-effort",
            help="推理强度覆盖：留空 / none / low / medium / high。",
            rich_help_panel="推理与鉴权参数",
        ),
    ] = "",
    run_hooks: Annotated[
        bool,
        typer.Option(
            "--run-hooks/--no-run-hooks",
            help="部署后自动执行 config.toml 中配置的 post_deploy_hook 生命周期脚本（仅传安全环境变量，不含明文密钥）。",
            rich_help_panel="生态集成与输出",
        ),
    ] = True,
    register_newapi: Annotated[
        bool | None,
        typer.Option(
            "--register-newapi/--no-register-newapi",
            help="可选适配器：部署后自动注册/更新外部 New API 网关渠道（缺省跟随 config.toml 的 gateway_type 设置）。",
            rich_help_panel="生态集成与输出",
        ),
    ] = None,
    sync_resman: Annotated[
        bool,
        typer.Option(
            "--sync-resman/--no-sync-resman",
            help="可选适配器：部署后自动同步外部资产台账（需先配置 resman_project_dir）。",
            rich_help_panel="生态集成与输出",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="仅校验预算与输出部署计划/YAML，不实际触发云端部署。",
            rich_help_panel="生态集成与输出",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="跳过交互式确认卡片，直接执行部署。",
            rich_help_panel="生态集成与输出",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出机器可读的纯 JSON（无 ANSI 转义字符）。",
            rich_help_panel="生态集成与输出",
        ),
    ] = False,
) -> None:
    """部署 Cloud Run GPU 服务，并在部署前强制执行小时账单上限校验。"""
    resolved_name = name or ""
    resolved_image = image or ""
    try:
        if reasoning_effort not in _VALID_REASONING_EFFORTS:
            raise ValueError(
                f"无效的 --reasoning-effort 值 '{reasoning_effort}'，可选值: '' / none / low / medium / high。"
            )
        _require_positive_int("--max-instances", max_instances)
        _require_positive_int("--ctx-size", ctx_size)
        _require_positive_int("--n-parallel", n_parallel)
        if auto_sleep < 0 or idle_sleep < 0:
            raise ValueError("--auto-sleep 与 --idle-sleep 不能为负数。")
        if max_hourly is not None:
            _require_positive_float("--max-hourly", max_hourly)

        effective_auth, auth_upgraded = _resolve_effective_auth(runner, auth)
        is_sidecar = effective_auth == AuthMode.SIDECAR

        engine = get_engine()
        cfg = engine.load_config()
        interactive = not yes and not json_output

        # When invoked as bare `crgpu deploy` in a real TTY, open Deploy Studio directly.
        if (
            interactive
            and is_interactive_tty()
            and not resolved_name
            and not resolved_image
            and not gpu
            and max_hourly is None
            and not dry_run
        ):
            _launch_tui(initial_tab="tab-deploy")
            return

        if not resolved_name:
            if interactive:
                resolved_name = typer.prompt("Cloud Run 服务名称 (如 my-model)").strip()
            else:
                raise ValueError("非交互模式下必须指定 --name。")

        if not resolved_image:
            if interactive:
                resolved_image = typer.prompt("容器镜像地址 (AR URI 或外部镜像)").strip()
            else:
                raise ValueError("非交互模式下必须指定 --image。")

        resolved_max_hourly = max_hourly
        if resolved_max_hourly is None:
            default_cap = cfg.default_max_hourly_usd
            if interactive and not dry_run:
                resolved_max_hourly = typer.prompt(
                    "小时账单硬上限 (USD/h)",
                    default=default_cap,
                    type=float,
                )
            else:
                resolved_max_hourly = default_cap

        _require_positive_float("--max-hourly", resolved_max_hourly)

        resolved_preset = gpu
        if not resolved_preset:
            if interactive:
                resolved_preset = _prompt_select_preset(
                    engine,
                    max_hourly_usd=resolved_max_hourly,
                    zonal=zonal,
                    max_instances=max_instances,
                    sidecar=is_sidecar,
                )
            else:
                raise ValueError("非交互模式下必须指定 --gpu / --preset。")

        budget = HourlyBudgetPolicy(
            max_hourly_usd=resolved_max_hourly,
            auto_sleep_minutes=auto_sleep,
            idle_sleep_minutes=idle_sleep,
            enforce_single_instance=(max_instances <= 1),
            disable_zonal_redundancy=not zonal,
        )

        # Mandatory static hourly budget gate BEFORE confirmation or deployment.
        estimate = engine.validate_hourly_budget(
            resolved_preset,
            budget,
            max_instances=max_instances,
        )
        display_estimate = apply_sidecar_overhead(estimate) if is_sidecar else estimate

        if is_sidecar and display_estimate.max_total_usd_per_hour > budget.max_hourly_usd + 1e-9:
            suggested = [
                p.id
                for p in engine.list_presets()
                if apply_sidecar_overhead(
                    engine.estimate_cost(p.id, max_instances=1, zonal_redundancy=False)
                ).max_total_usd_per_hour
                <= budget.max_hourly_usd + 1e-9
            ]
            raise BudgetExceededError(
                f"卡型 {resolved_preset} 叠加 Sidecar (+1 vCPU / +512 MiB) 后预计峰值 "
                f"${display_estimate.max_total_usd_per_hour:.2f}/h 超出小时账单上限 "
                f"${budget.max_hourly_usd:.2f}/h",
                estimated_hourly_usd=display_estimate.max_total_usd_per_hour,
                max_hourly_usd=budget.max_hourly_usd,
                suggested_presets=suggested,
            )

        preset = engine.get_preset(resolved_preset)

        effective_register_newapi = (
            (cfg.gateway_type == "new-api" and bool(cfg.new_api_url))
            if register_newapi is None
            else bool(register_newapi)
        )
        req = DeployRequest(
            name=resolved_name,
            image=resolved_image,
            preset_id=resolved_preset,
            budget=budget,
            runner=runner,
            auth_mode=effective_auth,
            model_alias=model_alias,
            model_path=model_path,
            mmproj_path=mmproj_path,
            ctx_size=ctx_size,
            n_parallel=n_parallel,
            reasoning_effort=reasoning_effort,
            max_instances=max_instances,
            run_hooks=run_hooks,
            register_new_api=effective_register_newapi,
            sync_resman=sync_resman,
            dry_run=dry_run,
        )

        if not json_output:
            get_console().print(
                render_deploy_plan(
                    req,
                    display_estimate,
                    preset,
                    auth_upgraded_from_bearer=auth_upgraded,
                )
            )

        if not yes and not dry_run and not json_output:
            confirmed = typer.confirm("确认按以上配置与小时账单上限执行部署？", default=False)
            if not confirmed:
                get_console().print("[yellow]已取消部署。[/yellow]")
                raise typer.Exit(code=EXIT_ERROR)

        result = engine.deploy(
            req,
            on_progress=_make_progress_printer(json_output=json_output),
        )

        if json_output:
            _emit_json(result)
            return

        get_console().print(render_deploy_result(result, gateway_url=cfg.new_api_url))
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(
            exc,
            json_output=json_output,
            service_name=resolved_name,
            image=resolved_image,
        )


# ---------------------------------------------------------------------------
# 5. crgpu adopt
# ---------------------------------------------------------------------------


@app.command("adopt")
def adopt_cmd(
    name: Annotated[str, typer.Argument(help="已在线上运行的 Cloud Run 服务名。")],
    gpu: Annotated[
        str,
        typer.Option("--gpu", "--preset", help="绑定的 GPU 卡型 ID（如 rtx6000-48g）。"),
    ],
    max_hourly: Annotated[
        float,
        typer.Option("--max-hourly", help="绑定的小时账单硬上限（USD/h）。"),
    ],
    secret_ref: Annotated[
        str,
        typer.Option(
            "--secret-ref",
            help="凭据位置引用（如 keychain://crgpu/api/crgpu-xxx；兼容 keychain://resman/api/...；严禁填写明文密钥）。",
        ),
    ],
    model_alias: Annotated[
        str,
        typer.Option("--model-alias", help="对外暴露的模型别名。"),
    ] = "",
    channel_id: Annotated[
        int | None,
        typer.Option("--channel-id", help="可选：关联的外部 OpenAI 网关渠道 ID。"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """将已线上运行的 Cloud Run GPU 服务纳管到 crgpu 并绑定小时账单上限。"""
    try:
        _require_positive_float("--max-hourly", max_hourly)

        engine = get_engine()
        record = engine.adopt(
            name,
            preset_id=gpu,
            max_hourly_usd=max_hourly,
            secret_ref=secret_ref,
            model_alias=model_alias,
            new_api_channel_id=channel_id,
        )

        cost = None
        try:
            base_cost = engine.estimate_cost(
                record.preset_id,
                max_instances=record.max_instances,
                zonal_redundancy=not record.budget.disable_zonal_redundancy,
                storage_gb=record.storage_gb,
            )
            cost = (
                apply_sidecar_overhead(base_cost)
                if record.auth_mode == AuthMode.SIDECAR
                else base_cost
            )
        except Exception:
            cost = None

        if json_output:
            _emit_json({"ok": True, "record": record, "cost": cost})
            return

        get_console().print(render_adopt_result(record, cost))
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output, service_name=name)


# ---------------------------------------------------------------------------
# Shared Guard Loop Helper
# ---------------------------------------------------------------------------


def _run_guard_loop(
    engine: CrGpuEngineProtocol,
    *,
    name: str | None,
    once: bool,
    interval: int,
    json_output: bool,
    jsonl_per_tick: bool = False,
) -> None:
    _require_positive_int("--interval", interval)

    if once:
        ticks = engine.guard_once(
            name=name,
            on_progress=_make_progress_printer(json_output=json_output),
        )
        if json_output:
            _emit_json(ticks)
        else:
            get_console().print(render_guard_ticks(ticks))

        if any(t.action == "sleep_failed" for t in ticks):
            raise typer.Exit(code=EXIT_SLEEP_FAILED)
        return

    console = get_console()
    if not json_output:
        target = safe_markup(name or "全部纳管服务")
        console.print(
            f"[cyan]开始小时账单看门狗循环 ({target}，每 {interval}s 检查一次，按 Ctrl+C 退出)...[/cyan]"
        )

    try:
        while True:
            ticks = engine.guard_once(
                name=name,
                on_progress=_make_progress_printer(json_output=json_output),
            )
            if json_output:
                if jsonl_per_tick:
                    for tick in ticks:
                        _emit_jsonl(tick)
                else:
                    _emit_jsonl(ticks)
            else:
                console.print(render_guard_ticks(ticks))

            if not ticks:
                break

            # Only stop automatically when EVERY target service is explicitly confirmed
            # SLEEPING and none failed to sleep. UNKNOWN or sleep_failed MUST keep retrying.
            all_confirmed_sleeping = all(
                t.state == RuntimeState.SLEEPING and t.action != "sleep_failed"
                for t in ticks
            )
            if all_confirmed_sleeping:
                if not json_output:
                    console.print("[green]所有目标服务均已确认休眠，看门狗自动退出。[/green]")
                break

            if not json_output and any(
                t.state == RuntimeState.UNKNOWN or t.action == "sleep_failed"
                for t in ticks
            ):
                console.print(
                    "[yellow]⚠ 检测到服务处于 UNKNOWN 或 sleep_failed 状态，将继续重试看守以确保停费。[/yellow]"
                )

            time.sleep(interval)
    except KeyboardInterrupt:
        if not json_output:
            console.print("\n[yellow]已收到中断信号，停止小时账单看门狗。[/yellow]")


# ---------------------------------------------------------------------------
# 6. crgpu wake
# ---------------------------------------------------------------------------


@app.command("wake")
def wake_cmd(
    name: Annotated[
        str | None,
        typer.Argument(help="需要拉起的托管服务名称（也可直接运行 `crgpu` 在全屏 TUI 中选行按 w 唤醒）。"),
    ] = None,
    timeout: Annotated[
        int,
        typer.Option("--timeout", help="等待 /health 就绪的超时时间（秒）。"),
    ] = 180,
    watch: Annotated[
        bool,
        typer.Option(
            "--watch",
            help="拉起后进入 guard 小时账单看门狗循环（配合 --json 时按 JSONL 逐行输出）。",
        ),
    ] = False,
    interval: Annotated[
        int,
        typer.Option("--interval", help="配合 --watch 使用的看门狗轮询间隔（秒）。"),
    ] = 30,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出机器可读的纯 JSON（配合 --watch 时以 JSONL 逐行输出）。",
        ),
    ] = False,
) -> None:
    """快速拉起服务（若已休眠则自动用保留的 AR Zstd 镜像重建）。"""
    resolved_name = name or ""
    try:
        # Validate ALL numeric parameters BEFORE invoking any cloud wake/redeploy action.
        _require_positive_int("--timeout", timeout)
        _require_positive_int("--interval", interval)

        engine = get_engine()
        if not resolved_name:
            raise ValueError("请指定服务名称（如 `crgpu wake <name>`），或直接运行 `crgpu` 在全屏 TUI 中选行唤醒。")
        name = resolved_name
        started = time.monotonic()

        if not json_output:
            console = get_console()
            safe_name = safe_markup(name)
            with console.status(f"[cyan]正在拉起服务 {safe_name}（等待 /health 就绪）...[/cyan]") as status_ui:

                def _wake_progress(msg: str) -> None:
                    elapsed = time.monotonic() - started
                    escaped_msg = safe_markup(msg)
                    status_ui.update(f"[cyan]{escaped_msg} ({elapsed:.1f}s)[/cyan]")
                    console.print(f"[dim]▸ [{elapsed:5.1f}s] {escaped_msg}[/dim]")

                result = engine.wake(
                    name,
                    timeout_seconds=timeout,
                    on_progress=_wake_progress,
                )
        else:
            result = engine.wake(name, timeout_seconds=timeout, on_progress=None)

        redeployed_but_not_ready = result.redeployed and not result.ready
        billing_warning = (
            f"实例已重建但 /health 在超时前未就绪，服务可能仍在云端运行并持续计费！"
            f"{'即将进入 guard 继续看守小时账单，' if watch else ''}"
            f"如需立即停费请执行 `crgpu sleep {name}`。"
        )
        if redeployed_but_not_ready and billing_warning not in result.warnings:
            result.warnings = [*result.warnings, billing_warning]

        if json_output:
            if watch:
                _emit_jsonl(result)
            else:
                _emit_json(result)
        else:
            console = get_console()
            wake_rec = None
            gw_url = ""
            if result.ready:
                try:
                    wake_rec = engine.get_service(name)
                    gw_url = engine.load_config().new_api_url
                except Exception:
                    wake_rec = None
            console.print(render_wake_result(result, record=wake_rec, gateway_url=gw_url))
            if redeployed_but_not_ready:
                console.print(
                    Panel(
                        Text(billing_warning, style="bold yellow"),
                        title="⚠ 计费风险告警",
                        border_style="red",
                        expand=False,
                    )
                )
            elif not result.ready:
                console.print(
                    f"[yellow]提示：如服务仍在运行且需立即止损停费，可执行 `crgpu sleep {safe_markup(name)}`。[/yellow]"
                )

        if watch and (result.ready or redeployed_but_not_ready):
            _run_guard_loop(
                engine,
                name=name,
                once=False,
                interval=interval,
                json_output=json_output,
                jsonl_per_tick=json_output,
            )

        if not result.ready:
            raise typer.Exit(code=EXIT_ERROR)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(
            exc,
            json_output=json_output,
            jsonl_output=json_output and watch,
            service_name=name,
        )


# ---------------------------------------------------------------------------
# 7. crgpu sleep
# ---------------------------------------------------------------------------


@app.command("sleep")
def sleep_cmd(
    name: Annotated[
        str | None,
        typer.Argument(help="需要立即休眠停费的服务名称（也可直接运行 `crgpu` 勾选多台按 s 批量休眠）。"),
    ] = None,
    disable_channel: Annotated[
        bool,
        typer.Option("--disable-channel", help="可选：同时禁用外部 New API 网关中关联的渠道。"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="跳过确认直接休眠。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """立刻删除 Cloud Run 实例停计 GPU 费（保留 AR 镜像与 Keychain 密钥）。"""
    resolved_name = name or ""
    try:
        engine = get_engine()
        if not resolved_name:
            raise ValueError("请指定服务名称（如 `crgpu sleep <name>`），或直接运行 `crgpu` 在全屏 TUI 中勾选批量休眠。")
        name = resolved_name

        if not yes and not json_output:
            confirmed = typer.confirm(
                f"确认立即休眠 '{name}'（删除 Cloud Run 实例停计 GPU 费，保留 AR 镜像与 Keychain 凭据）？",
                default=True,
            )
            if not confirmed:
                get_console().print("[yellow]已取消休眠。[/yellow]")
                raise typer.Exit(code=EXIT_ERROR)

        result = engine.sleep(
            name,
            disable_new_api_channel=disable_channel,
            on_progress=_make_progress_printer(json_output=json_output),
        )

        if json_output:
            _emit_json(result)
            return

        get_console().print(render_sleep_result(result))
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output, service_name=name)


# ---------------------------------------------------------------------------
# 8. crgpu guard
# ---------------------------------------------------------------------------


@app.command("guard")
def guard_cmd(
    name: Annotated[
        str | None,
        typer.Argument(help="可选服务名称；留空时看守全部已纳管服务。"),
    ] = None,
    once: Annotated[
        bool,
        typer.Option("--once", help="仅执行单次检查并退出（适合 cron / launchd；含 sleep_failed 时非零退出）。"),
    ] = False,
    interval: Annotated[
        int,
        typer.Option("--interval", help="循环模式下的检查间隔（秒，必须 >= 1）。"),
    ] = 30,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="输出纯 JSON（--once 为单文档 JSON；连续模式为每轮一行紧凑 JSONL）。",
        ),
    ] = False,
) -> None:
    """运行小时账单与自动休眠看门狗：基于会话时长 (auto_sleep_minutes) 与估算累计费用 (max_hourly_usd，受轮询间隔粒度影响) 触发自动休眠。"""
    try:
        _require_positive_int("--interval", interval)
        engine = get_engine()
        _run_guard_loop(
            engine,
            name=name,
            once=once,
            interval=interval,
            json_output=json_output,
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(
            exc,
            json_output=json_output,
            jsonl_output=json_output and not once,
            service_name=name or "",
        )


# ---------------------------------------------------------------------------
# 9. crgpu status
# ---------------------------------------------------------------------------


@app.command("status")
def status_cmd(
    name: Annotated[
        str | None,
        typer.Argument(help="可选服务名称；留空时展示全部已纳管服务。"),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="仅读取本地状态记录，不访问云端实时刷新。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """查看服务运行状态、会话已消费 vs 小时上限、AR 存储月费与端点。"""
    try:
        engine = get_engine()
        statuses = engine.status(name=name, refresh_live=not offline)

        if json_output:
            payload = engine.format_status_dict(statuses)
            _emit_json(payload)
            return

        get_console().print(render_status_table(statuses))
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output, service_name=name or "")


# ---------------------------------------------------------------------------
# 10. crgpu test
# ---------------------------------------------------------------------------


@app.command("test")
def test_cmd(
    name: Annotated[
        str | None,
        typer.Argument(help="待测试的托管服务名称（也可直接运行 `crgpu` 选行按 t 测速）。"),
    ] = None,
    prompt: Annotated[
        str,
        typer.Option("--prompt", help="端到端对话验证提示词。"),
    ] = "只回复 OK 两个字母。",
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", help="推理测试最大生成 token 数。"),
    ] = 64,
    via_newapi: Annotated[
        bool,
        typer.Option("--via-newapi", help="可选：通过外部 New API 网关链路执行测试。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """执行端到端 /health、未鉴权 401 防护（IAM 模式自动跳过）、/v1/models 与对话测速验证。"""
    resolved_name = name or ""
    try:
        _require_positive_int("--max-tokens", max_tokens)

        engine = get_engine()
        if not resolved_name:
            raise ValueError("请指定服务名称（如 `crgpu test <name>`），或直接运行 `crgpu` 在全屏 TUI 中选行按 t 测速。")
        name = resolved_name
        record = engine.get_service(name)
        result = engine.test_service(
            name,
            prompt=prompt,
            max_tokens=max_tokens,
            via_new_api=via_newapi,
        )

        is_iam = record.auth_mode == AuthMode.IAM
        auth_check_ok = True if is_iam else result.unauth_rejected_401
        all_ok = (
            result.health_ok
            and auth_check_ok
            and result.models_ok
            and result.chat_ok
            and not result.error
        )

        if json_output:
            payload = asdict(result)
            payload["auth_mode"] = record.auth_mode.value
            payload["unauth_check_applicable"] = not is_iam
            payload["passed"] = all_ok
            _emit_json(payload)
        else:
            gw_url = ""
            try:
                gw_url = engine.load_config().new_api_url
            except Exception:
                pass
            get_console().print(
                render_test_result(result, auth_mode=record.auth_mode, record=record, gateway_url=gw_url)
            )

        if not all_ok:
            raise typer.Exit(code=EXIT_ERROR)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output, service_name=name)


# ---------------------------------------------------------------------------
# 11. crgpu quota (list / request Cloud Run GPU & Memory quotas via GCP API)
# ---------------------------------------------------------------------------

quota_app = typer.Typer(
    name="quota",
    help=(
        "查看与直接向 GCP 申请 Cloud Run GPU / 区域内存配额（Cloud Quotas v1 API）。\n\n"
        "示例:\n"
        "  crgpu quota                         # 查看当前区域 GPU 与内存配额及审批进度\n"
        "  crgpu quota request l4-24g          # 申请 NVIDIA L4 非冗余配额（默认 3 张）\n"
        "  crgpu quota request memory --value 80  # 申请区域内存配额至 80 GiB"
    ),
    no_args_is_help=False,
)
app.add_typer(quota_app, name="quota")


def _render_quotas_table(data: dict[str, Any]) -> Any:
    from rich.table import Table

    tbl = Table(
        title=f"Cloud Run GPU & 内存配额 ({data.get('project_id')} · {data.get('region')})",
        show_header=True,
        header_style="bold cyan",
    )
    tbl.add_column("目标名", style="bold")
    tbl.add_column("配额项")
    tbl.add_column("当前配额", justify="right")
    tbl.add_column("API 提额", justify="center")
    tbl.add_column("申请/审批状态")

    for row in data.get("quotas") or []:
        target_cmd = f"{row['target']} --zonal" if row.get("zonal") else str(row["target"])
        cur_val = row.get("current_display", 0)
        unit = row.get("unit_label", "")
        cur_str = f"[bold green]{cur_val:g} {unit}[/bold green]" if cur_val and cur_val > 0 else f"[bold red]0 {unit}[/bold red]"
        elig_str = "[green]✓ 支持[/green]" if row.get("eligible") else f"[dim]✗ {row.get('ineligible_reason') or '不可'}[/dim]"
        pref = row.get("preference")
        if pref:
            pv = pref.get("preferred_display")
            gv = pref.get("granted_display")
            if pref.get("reconciling"):
                pref_str = f"[yellow]⏳ 审批中 → {pv:g} {unit}[/yellow]"
            elif gv is not None and gv >= (pv or 0):
                pref_str = f"[green]✓ 已批准 ({gv:g} {unit})[/green]"
            else:
                detail = pref.get("state_detail") or ""
                pref_str = f"[cyan]已提交 → {pv:g} {unit}[/cyan]" + (f" ({detail})" if detail else "")
        else:
            pref_str = "[dim]-[/dim]"
        tbl.add_row(target_cmd, str(row.get("label") or row.get("quota_id")), cur_str, elig_str, pref_str)
    return tbl


@quota_app.callback(invoke_without_command=True)
def quota_callback(
    ctx: typer.Context,
    region: Annotated[
        str | None,
        typer.Option("--region", help="指定查询的 GCP 区域（缺省读取 config.toml）。"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """默认执行 `crgpu quota list` 查看当前区域 GPU 与内存配额。"""
    if ctx.invoked_subcommand is not None:
        return
    quota_list_cmd(region=region, json_output=json_output)


@quota_app.command("list")
def quota_list_cmd(
    region: Annotated[
        str | None,
        typer.Option("--region", help="指定查询的 GCP 区域（缺省读取 config.toml）。"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """查看当前 GCP 项目在指定区域的 Cloud Run GPU / 内存配额与提额审批状态。"""
    try:
        engine = get_engine()
        data = engine.list_cloud_quotas(region=region)
        if json_output:
            _emit_json(data)
            return
        console = get_console()
        console.print(_render_quotas_table(data))
        console.print(
            "[dim]直接命令行申请示例: "
            "[bold cyan]crgpu quota request l4-24g --value 3[/bold cyan]  ·  "
            "[bold cyan]crgpu quota request memory --value 80[/bold cyan][/dim]"
        )
        console.print(f"[dim]GCP 网页控制台: {data.get('console_url')}[/dim]")
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)


@quota_app.command("request")
def quota_request_cmd(
    target: Annotated[
        str | None,
        typer.Argument(help="申请目标：l4-24g / rtx6000-48g / rtx6000-96g / memory（留空时交互选择）。"),
    ] = None,
    value: Annotated[
        float | None,
        typer.Option("--value", "-v", help="期望申请的目标配额值（GPU 张数或内存 GiB，留空用推荐默认值）。"),
    ] = None,
    zonal: Annotated[
        bool,
        typer.Option("--zonal/--no-zonal", help="申请区域冗余 GPU 配额（默认 --no-zonal 非冗余，更易批且省 ~36%）。"),
    ] = False,
    region: Annotated[
        str | None,
        typer.Option("--region", help="目标 GCP 区域（缺省读取 config.toml）。"),
    ] = None,
    email: Annotated[
        str,
        typer.Option("--email", help="接收 Google Cloud 审批结果的联系邮箱（缺省自动取当前 gcloud 账号邮箱）。"),
    ] = "",
    justification: Annotated[
        str,
        typer.Option("--justification", "-j", help="提额理由说明（缺省自动填写标准英文业务说明）。"),
    ] = "",
    open_console: Annotated[
        bool,
        typer.Option("--open", help="在默认浏览器同时打开 GCP Cloud Quotas 网页控制台。"),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="仅预演并输出即将提交的 Cloud Quotas API 请求体，不实际提交。"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="跳过交互确认直接向 GCP 提交提额申请。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出机器可读的纯 JSON（无 ANSI 转义字符）。"),
    ] = False,
) -> None:
    """直接通过 Google Cloud Quotas v1 API 提交 Cloud Run GPU 或区域内存配额提额申请。"""
    try:
        engine = get_engine()
        interactive = is_interactive_tty() and not json_output
        chosen_target = (target or "").strip()
        chosen_zonal = zonal
        chosen_value = value

        if not chosen_target:
            if not interactive:
                raise ValueError("非交互模式下请指定配额目标，例如：`crgpu quota request l4-24g --value 3 --yes`")
            console = get_console()
            console.print("\n[bold cyan]请选择要向 GCP 申请提额的项目：[/bold cyan]")
            choices = [
                ("1", "l4-24g", False, 3.0, "NVIDIA L4 GPU (非冗余 · $1.05/h，适合 8B–14B 轻量模型)"),
                ("2", "memory", False, 80.0, "Cloud Run 区域总内存 (40 GiB → 80 GiB，消除切卡 5 分钟冷却并支持 96GB 卡)"),
                ("3", "rtx6000-48g", False, 2.0, "NVIDIA RTX Pro 6000 GPU (非冗余 · 整卡数，1 整卡 = 2 台 48GB)"),
                ("4", "l4-24g", True, 3.0, "NVIDIA L4 GPU (区域冗余)"),
                ("5", "rtx6000-48g", True, 2.0, "NVIDIA RTX Pro 6000 GPU (区域冗余)"),
            ]
            for num, _, _, _, desc in choices:
                console.print(f"  [bold]{num}[/bold]. {desc}")
            pick = typer.prompt("输入编号", default="1").strip()
            matched = next((c for c in choices if c[0] == pick), choices[0])
            _, chosen_target, chosen_zonal, def_val, _ = matched
            if chosen_value is None:
                chosen_value = float(typer.prompt("期望申请的目标配额数值", default=def_val))

        if open_console:
            import webbrowser

            url = engine.quota_console_url()
            webbrowser.open(url)
            if not json_output:
                get_console().print(f"[cyan]🌐 已在浏览器打开 GCP 配额页面: {url}[/cyan]")

        # Always run dry_run preview first to validate current quota, eligibility & exact unit conversion
        preview = engine.request_quota_increase(
            chosen_target,
            value=chosen_value,
            zonal=chosen_zonal,
            region=region,
            email=email,
            justification=justification,
            dry_run=True,
        )

        if dry_run:
            if json_output:
                _emit_json(preview)
            else:
                get_console().print(
                    Panel(
                        f"[bold]配额项[/bold]: {safe_markup(preview['label'])}\n"
                        f"[bold]项目/区域[/bold]: {safe_markup(preview['project_id'])} · {safe_markup(preview['region'])}\n"
                        f"[bold]配额变化[/bold]: {preview['current_display']:g} → [bold green]{preview['requested_display']:g} {preview['unit_label']}[/bold green] "
                        f"[dim](API 原始值: {preview['requested_raw']})[/dim]\n"
                        f"[bold]联系邮箱[/bold]: {safe_markup(preview['contact_email'])}\n"
                        f"[bold]申请理由[/bold]: {safe_markup(preview['justification'])}\n\n"
                        "[yellow]DRY-RUN 预演完成，未实际向 GCP 提交。去掉 `--dry-run` 即可正式提交。[/yellow]",
                        title="GCP Cloud Quotas 申请预演",
                        border_style="yellow",
                    )
                )
            return

        if not yes:
            if not interactive:
                raise ValueError("非交互模式提交真实配额申请请加 `--yes`（或用 `--dry-run` 预演）。")
            get_console().print(
                Panel(
                    f"[bold]配额项[/bold]: {safe_markup(preview['label'])}\n"
                    f"[bold]项目/区域[/bold]: {safe_markup(preview['project_id'])} · {safe_markup(preview['region'])}\n"
                    f"[bold]配额变化[/bold]: {preview['current_display']:g} → [bold green]{preview['requested_display']:g} {preview['unit_label']}[/bold green] "
                    f"[dim](API 原始值: {preview['requested_raw']})[/dim]\n"
                    f"[bold]联系邮箱[/bold]: {safe_markup(preview['contact_email'])}\n"
                    f"[bold]申请理由[/bold]: {safe_markup(preview['justification'])}",
                    title="确认提交 GCP 配额提额申请",
                    border_style="cyan",
                )
            )
            if not typer.confirm("确认立即通过 Google Cloud Quotas API 提交申请？", default=True):
                get_console().print("[dim]已取消本次配额申请。[/dim]")
                return

        result = engine.request_quota_increase(
            chosen_target,
            value=chosen_value,
            zonal=chosen_zonal,
            region=region,
            email=email,
            justification=justification,
            dry_run=False,
        )
        if json_output:
            _emit_json(result)
            return

        status_line = (
            f"[bold green]✓ GCP 已即时自动批准！（当前可用: {result.get('granted_display'):g} {result['unit_label']}）[/bold green]"
            if result.get("immediately_granted")
            else "[bold yellow]⏳ 已成功提交至 Google Cloud 配额审核队列（自动审批通常数分钟内生效，人工复核约数小时至 1 工作日，结果会发到联系邮箱）[/bold yellow]"
        )
        get_console().print(
            Panel(
                f"{status_line}\n\n"
                f"[bold]申请单 ID[/bold]: {safe_markup(result.get('preference_id', ''))}\n"
                f"[bold]配额变更[/bold]: {result['current_display']:g} → {result['requested_display']:g} {result['unit_label']} ({result['region']})\n"
                f"[bold]进度查询[/bold]: 运行 [bold cyan]crgpu quota list[/bold cyan]\n"
                f"[bold]网页跟踪[/bold]: {safe_markup(result.get('console_url', ''))}",
                title="✅ GCP 配额申请已受理",
                border_style="green",
            )
        )
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_with_error(exc, json_output=json_output)
