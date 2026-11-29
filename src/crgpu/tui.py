"""Full-screen reactive Textual TUI for `crgpu` (k9s / posting style).

Features:
- Tab 1 (Services): Master-detail table with inline Space-bar multi-select, live right inspector,
  single-key wake/sleep/test/guard/refresh, and non-blocking bottom activity log.
- Tab 2 (Deploy Studio): Single-screen two-column workspace with category pills, live HuggingFace
  search (`/`), real-time GGUF quantization inspector, GPU + hourly cap selector, and live
  bandwidth-calibrated performance & VRAM prediction card.
- Tab 3 (Budget & Perf): Interactive cross-GPU budget, VRAM fit, decode/prefill tok/s, and
  cold-start comparison matrix.
"""

from __future__ import annotations

import math
import re
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable

from rich.markup import escape as escape_markup
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RadioButton,
    RadioSet,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from crgpu import __version__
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
    ServiceStatus,
)
from crgpu.hf_catalog import (
    CATEGORY_META,
    CatalogModel,
    GgufFileInfo,
    HuggingFaceCatalog,
    ModelCategory,
    format_count,
)
from crgpu.perf import PerformancePrediction, predict_performance
from crgpu.ui import USD_TO_CNY, apply_sidecar_overhead, build_usage_snippets, mask_secret_ref, redact_text

_CATALOG_FACTORY: Callable[[GlobalConfig], HuggingFaceCatalog] | None = None

_MATRIX_SCENARIOS: list[tuple[str, tuple[float, float, int, str]]] = [
    ("4B 多模态 · Q6_K (3.2 GB + mmproj)", (3.19, 0.85, 32768, "Gemma-3-4B")),
    ("8B 轻量推理 · Q8_0 (8.7 GB)", (8.7, 0.0, 32768, "Qwen3-8B")),
    ("14B 均衡主力 · Q6_K (12.1 GB)", (12.1, 0.0, 32768, "Qwen3-14B")),
    ("27B 高精度多模态 · Q6_K_XL (24.8 GB)", (24.83, 0.93, 65536, "Qwen3.8-27B")),
    ("30B MoE 代码 · 30B-A3B (22.0 GB)", (22.0, 0.0, 65536, "Qwen3-Coder-30B-A3B")),
    ("70B 旗舰模型 · Q4_K_M (42.5 GB)", (42.5, 0.0, 32768, "Llama-3.3-70B")),
]


def set_catalog_factory(factory: Callable[[GlobalConfig], HuggingFaceCatalog] | None) -> None:
    """Override the HuggingFace catalog factory (used by tests)."""
    global _CATALOG_FACTORY
    _CATALOG_FACTORY = factory


def get_hf_catalog(config: GlobalConfig, *, hf_token: str | None = None) -> HuggingFaceCatalog:
    if _CATALOG_FACTORY is not None:
        return _CATALOG_FACTORY(config)
    return HuggingFaceCatalog(proxy_url=config.proxy_url, hf_token=hf_token)


def _sanitize_name(seed: str) -> str:
    clean = re.sub(r"[^a-z0-9-]+", "-", seed.lower()).strip("-")
    if not clean or not clean[0].isalpha():
        clean = f"m-{clean}" if clean else "gpu-model"
    return clean[:49].rstrip("-")


def _parse_pos_float(raw: str, fallback: float) -> float:
    try:
        v = float(raw.strip())
        return v if math.isfinite(v) and v > 0 else fallback
    except ValueError:
        return fallback


def _vram_bar(ratio: float, width: int = 12) -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * width))
    return "█" * filled + "░" * (width - filled)


class ConfirmDeployScreen(ModalScreen[bool]):
    """Confirmation dialog before triggering a real Cloud Build / Cloud Run deployment."""

    BINDINGS = [
        Binding("escape", "cancel", "取消"),
    ]

    def __init__(self, summary_markup: str) -> None:
        super().__init__()
        self._summary = summary_markup

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog") as dlg:
            dlg.border_title = "确认提交云端构建与部署"
            yield Static(self._summary, id="confirm-body")
            with Horizontal(id="confirm-actions"):
                yield Button("取消", id="btn-confirm-cancel", compact=True)
                yield Button("确认构建并部署", id="btn-confirm-ok", variant="success", compact=True)

    def on_mount(self) -> None:
        self.query_one("#btn-confirm-ok", Button).focus()

    def action_cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-confirm-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-confirm-ok")
    def _on_ok(self) -> None:
        self.dismiss(True)


class HfLoginScreen(ModalScreen[str | None]):
    """Password-masked modal to configure HuggingFace Read Token (Keychain + Secret Manager)."""

    BINDINGS = [
        Binding("escape", "cancel", "取消"),
    ]

    def __init__(self, *, repo_hint: str = "", current_user: str = "") -> None:
        super().__init__()
        self._repo_hint = repo_hint
        self._current_user = current_user

    def compose(self) -> ComposeResult:
        with Vertical(id="hf-login-dialog") as dlg:
            dlg.border_title = "配置 HuggingFace 登录权限 (用于 🔒 Gated 模型)"
            status_line = (
                f"当前已登录账号: [bold green]@{escape_markup(self._current_user)}[/bold green]（可粘贴新 Token 覆盖）\n"
                if self._current_user
                else "当前状态: [yellow]未登录（带 🔒 标记的 Gated 模型需要 Read Token 才能下载）[/yellow]\n"
            )
            repo_line = (
                f"2. 在目标模型页面点击 Agree 同意协议:\n   [bold cyan]https://huggingface.co/{escape_markup(self._repo_hint)}[/bold cyan]\n"
                if self._repo_hint
                else "2. 对任意带 🔒 的 Gated 模型，需先在其 HuggingFace 网页点击 Agree 同意协议\n"
            )
            yield Static(
                status_line
                + "\n1. 前往创建 Read 权限 Token:\n   [bold cyan]https://huggingface.co/settings/tokens[/bold cyan]\n"
                + repo_line
                + "\n[dim]Token 将写入本机 macOS Keychain 并通过标准输入同步至 GCP Secret Manager，绝不落盘明文。[/dim]",
                id="hf-login-body",
            )
            yield Input(placeholder="粘贴 hf_... Read Token（输入已自动隐藏）", password=True, id="hf-token-input")
            with Horizontal(id="hf-login-actions"):
                yield Button("取消", id="btn-hf-cancel", compact=True)
                yield Button("验证并保存", id="btn-hf-save", variant="success", compact=True)

    def on_mount(self) -> None:
        self.query_one("#hf-token-input", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-hf-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-hf-save")
    def _on_save(self) -> None:
        val = self.query_one("#hf-token-input", Input).value.strip()
        self.dismiss(val if val else None)

    @on(Input.Submitted, "#hf-token-input")
    def _on_submit(self, event: Input.Submitted) -> None:
        val = event.value.strip()
        self.dismiss(val if val else None)


class GatedAgreeScreen(ModalScreen[str | None]):
    """Guided dialog for gated HuggingFace repos returning 403 until license agreement is accepted."""

    BINDINGS = [
        Binding("escape", "cancel", "取消"),
    ]

    def __init__(self, *, repo_id: str, username: str = "") -> None:
        super().__init__()
        self._repo_id = repo_id
        self._repo_url = f"https://huggingface.co/{repo_id}"
        self._username = username

    def compose(self) -> ComposeResult:
        who = f"@{escape_markup(self._username)}" if self._username else "当前 HuggingFace 账号"
        with Vertical(id="gated-agree-dialog") as dlg:
            dlg.border_title = "受限模型协议确认 (HTTP 403 GatedRepo)"
            yield Static(
                f"账号 [bold cyan]{who}[/bold cyan] 已配置 Token，但尚未获得该仓库的下载授权：\n"
                f"  [bold cyan]{escape_markup(self._repo_url)}[/bold cyan]\n\n"
                "请完成以下两步即可立即解锁构建：\n"
                "  1. 点下方 [bold]「打开协议网页」[/bold]，登录同一账号并点击页面上的 [bold green]Agree / Submit[/bold green]\n"
                "     [dim]（若你用的是 Fine-grained Token，也请确保勾选了 public gated repos 读取权限，或改用 Classic Read Token）[/dim]\n"
                "  2. 同意后回到这里点 [bold green]「我已同意，立即验证」[/bold green]，验证通过后自动解锁部署！",
                id="gated-agree-body",
            )
            with Horizontal(id="gated-agree-actions"):
                yield Button("打开协议网页", id="btn-agree-open", variant="primary", compact=True)
                yield Button("更换 HF Token", id="btn-agree-relogin", compact=True)
                yield Button("我已同意，立即验证", id="btn-agree-verify", variant="success", compact=True)
                yield Button("取消", id="btn-agree-cancel", compact=True)

    def on_mount(self) -> None:
        self.query_one("#btn-agree-open", Button).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-agree-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-agree-open")
    def _on_open_browser(self) -> None:
        try:
            webbrowser.open(self._repo_url)
            self.app.notify(f"已在浏览器打开 {self._repo_id} 协议页，点完 Agree 后回来点验证。", timeout=5)
        except Exception:
            self.app.notify(f"请手动打开: {self._repo_url}", severity="warning", timeout=6)

    @on(Button.Pressed, "#btn-agree-relogin")
    def _on_relogin(self) -> None:
        self.dismiss("relogin")

    @on(Button.Pressed, "#btn-agree-verify")
    def _on_verify(self) -> None:
        self.dismiss("verify")


class GcpSetupScreen(ModalScreen[tuple[str, str, str] | None]):
    """Interactive GCP authentication, project binding, and API/AR bootstrap guide modal."""

    BINDINGS = [
        Binding("escape", "close", "关闭"),
    ]

    def __init__(self, engine: CrGpuEngineProtocol) -> None:
        super().__init__()
        self._engine = engine

    def compose(self) -> ComposeResult:
        cfg = self._engine.load_config()
        with Vertical(id="gcp-setup-dialog") as dlg:
            dlg.border_title = "Google Cloud 鉴权与环境初始化引导"
            yield Static("[dim]正在检查 gcloud / Google 登录 / GCP Project / 结算 / API / AR 状态...[/dim]", id="gcp-doctor-body")
            with Horizontal(id="gcp-project-row"):
                yield Input(
                    value="" if cfg.project_id == "my-gcp-project" else cfg.project_id,
                    placeholder="GCP Project ID（留空可登录后自动探测）",
                    id="gcp-project-input",
                )
                yield Input(value=cfg.region or "us-central1", placeholder="区域 (us-central1)", id="gcp-region-input")
            with Horizontal(id="gcp-setup-actions"):
                yield Button("Google 浏览器登录", id="btn-gcp-login", variant="primary", compact=True)
                yield Button("一键初始化 API/AR", id="btn-gcp-bootstrap", variant="success", compact=True)
                yield Button("刷新检查", id="btn-gcp-recheck", compact=True)
                yield Button("关闭", id="btn-gcp-close", compact=True)

    def on_mount(self) -> None:
        self._run_doctor()

    def action_close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-gcp-close")
    def _on_close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-gcp-recheck")
    def _on_recheck(self) -> None:
        self.query_one("#gcp-doctor-body", Static).update("[dim]正在重新检查 GCP 鉴权与环境...[/dim]")
        self._run_doctor()

    @on(Button.Pressed, "#btn-gcp-login")
    def _on_login(self) -> None:
        proj = self.query_one("#gcp-project-input", Input).value.strip()
        reg = self.query_one("#gcp-region-input", Input).value.strip() or "us-central1"
        self.dismiss(("login", proj, reg))

    @on(Button.Pressed, "#btn-gcp-bootstrap")
    def _on_bootstrap(self) -> None:
        proj = self.query_one("#gcp-project-input", Input).value.strip()
        reg = self.query_one("#gcp-region-input", Input).value.strip() or "us-central1"
        self.dismiss(("bootstrap", proj, reg))

    @work(thread=True, exclusive=True)
    def _run_doctor(self) -> None:
        fn = getattr(self._engine, "gcp_doctor", None)
        if not callable(fn):
            self.app.call_from_thread(
                self.query_one("#gcp-doctor-body", Static).update,
                "[yellow]当前引擎未实现在线 GCP 诊断，请运行 crgpu gcp-login 或 crgpu doctor。[/yellow]",
            )
            return
        try:
            report = fn()
            suggested_project = ""
            if report.active_account and (not report.project_id or report.project_id == "my-gcp-project"):
                list_fn = getattr(self._engine, "list_gcp_projects", None)
                if callable(list_fn):
                    try:
                        projs = list_fn(limit=5)
                        if projs:
                            suggested_project = projs[0]["project_id"]
                    except Exception:
                        pass
            self.app.call_from_thread(self._render_report, report, suggested_project)
        except Exception as exc:
            self.app.call_from_thread(
                self.query_one("#gcp-doctor-body", Static).update,
                f"[red]检查失败: {escape_markup(redact_text(str(exc)))}[/red]",
            )

    def _render_report(self, report: Any, suggested_project: str) -> None:
        lines: list[str] = []
        for chk in report.checks:
            if chk.status == "ok":
                icon = "[bold green]✓[/bold green]"
            elif chk.status == "warn":
                icon = "[bold yellow]![/bold yellow]"
            else:
                icon = "[bold red]✕[/bold red]"
            line = f"{icon} [bold]{escape_markup(chk.label)}[/bold]: {escape_markup(chk.detail)}"
            lines.append(line)
            if chk.status != "ok" and chk.hint:
                lines.append(f"    [dim]↳ {escape_markup(chk.hint)}[/dim]")
        if report.ok:
            lines.append("\n[bold green]✓ Google Cloud 鉴权与基础设施已就绪，可直接构建部署 GPU 模型！[/bold green]")
        else:
            lines.append("\n[yellow]引导：先点「Google 浏览器登录」完成 OAuth，再填 Project ID 点「一键初始化 API/AR」。[/yellow]")
        self.query_one("#gcp-doctor-body", Static).update("\n".join(lines))
        proj_input = self.query_one("#gcp-project-input", Input)
        if not proj_input.value.strip() and suggested_project:
            proj_input.value = suggested_project


class QuotaRequestScreen(ModalScreen[dict[str, Any] | None]):
    """Interactive GCP Cloud Quotas v1 request dialog right inside the TUI."""

    BINDINGS = [
        Binding("escape", "cancel", "取消"),
    ]

    def __init__(
        self,
        *,
        target: str,
        zonal: bool,
        project_id: str,
        region: str,
        console_url: str,
        recommended_preset: str = "",
        reason_banner: str = "",
    ) -> None:
        super().__init__()
        self._target = target
        self._zonal = zonal
        self._project_id = project_id
        self._region = region
        self._console_url = console_url
        self._recommended_preset = recommended_preset
        self._reason_banner = reason_banner

    def compose(self) -> ComposeResult:
        is_mem = self._target == "memory"
        default_val = "80" if is_mem else ("3" if "l4" in self._target else "2")
        unit_hint = "目标内存 (GiB)" if is_mem else "目标 GPU 张数"
        mode_zh = "区域冗余" if self._zonal else "非冗余"
        title_desc = (
            f"Cloud Run 区域内存配额 ({self._region})"
            if is_mem
            else f"{self._target} ({mode_zh}) GPU 配额 ({self._region})"
        )
        banner_line = f"[yellow]{escape_markup(self._reason_banner)}[/yellow]\n\n" if self._reason_banner else ""
        switch_tip = (
            f"• 也可以点下方 [bold cyan]「切到 {escape_markup(self._recommended_preset)}」[/bold cyan] 立即使用当前已有配额的显卡部署。\n"
            if self._recommended_preset
            else ""
        )
        with Vertical(id="quota-req-dialog") as dlg:
            dlg.border_title = f"GCP 配额申请 · {title_desc}"
            yield Static(
                banner_line
                + f"[bold]GCP 项目[/bold]: {escape_markup(self._project_id or '未配置')}  ·  [bold]区域[/bold]: {escape_markup(self._region)}\n"
                + f"[bold]申请项目[/bold]: {escape_markup(title_desc)}\n"
                + "• 点 [bold green]「提交 GCP 配额申请」[/bold green] 将直接调用 Google Cloud Quotas v1 API 提交提额单（联系邮箱自动取当前 gcloud 账号）。\n"
                + switch_tip
                + "[dim]命令行同样支持: crgpu quota list  /  crgpu quota request l4-24g --value 3  /  crgpu quota request memory --value 80[/dim]",
                id="quota-req-body",
            )
            with Horizontal(id="quota-req-inputs"):
                yield Input(value=default_val, placeholder=unit_hint, id="quota-value-input")
                yield Input(
                    value="",
                    placeholder="提额理由（留空自动填标准英文业务说明）",
                    id="quota-reason-input",
                )
            with Horizontal(id="quota-req-actions"):
                yield Button("取消", id="btn-quota-cancel", compact=True)
                yield Button("打开网页控制台", id="btn-quota-open", compact=True)
                if self._recommended_preset:
                    yield Button(f"切到 {self._recommended_preset}", id="btn-quota-switch", variant="primary", compact=True)
                yield Button("提交 GCP 配额申请", id="btn-quota-submit", variant="success", compact=True)

    def on_mount(self) -> None:
        self.query_one("#quota-value-input", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-quota-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-quota-open")
    def _on_open_console(self) -> None:
        try:
            webbrowser.open(self._console_url)
            self.app.notify("已在浏览器打开 GCP Cloud Quotas 页面。", timeout=4)
        except Exception:
            self.app.notify(f"请手动打开: {self._console_url}", severity="warning", timeout=6)

    @on(Button.Pressed, "#btn-quota-switch")
    def _on_switch(self) -> None:
        if self._recommended_preset:
            self.dismiss({"action": "switch", "preset": self._recommended_preset})

    @on(Button.Pressed, "#btn-quota-submit")
    def _on_submit(self) -> None:
        raw_val = self.query_one("#quota-value-input", Input).value.strip()
        try:
            val = float(raw_val)
            if val <= 0:
                raise ValueError
        except ValueError:
            self.app.notify("请输入大于 0 的目标配额数值。", severity="error")
            return
        reason = self.query_one("#quota-reason-input", Input).value.strip()
        self.dismiss(
            {
                "action": "submit",
                "target": self._target,
                "zonal": self._zonal,
                "value": val,
                "justification": reason,
            }
        )


class CrGpuApp(App[None]):
    """Full-screen keyboard-driven Textual TUI for Cloud Run GPU lifecycle & performance studio."""

    TITLE = f"crgpu v{__version__}"
    SUB_TITLE = "Cloud Run GPU · Serverless Control Plane"
    CSS_PATH = Path(__file__).with_name("tui.tcss")

    BINDINGS = [
        Binding("1", "switch_tab('tab-services')", "Services"),
        Binding("2", "switch_tab('tab-deploy')", "Deploy"),
        Binding("3", "switch_tab('tab-matrix')", "Budget&Perf"),
        Binding("space", "toggle_select_service", "勾选", show=True),
        Binding("w", "wake_selected", "Wake"),
        Binding("s", "sleep_selected", "Sleep"),
        Binding("t", "test_selected", "Test"),
        Binding("g", "guard_once", "Guard"),
        Binding("r", "refresh_services", "Refresh"),
        Binding("/", "focus_search", "Search"),
        Binding("c", "open_gcp_setup", "GCP Auth"),
        Binding("h", "open_hf_login", "HF Auth"),
        Binding("k", "open_quota_modal", "Quota"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, engine: CrGpuEngineProtocol, *, initial_tab: str = "tab-services") -> None:
        super().__init__()
        self.engine = engine
        self._initial_tab = initial_tab

        # Services tab state
        self._statuses: list[ServiceStatus] = []
        self._checked_services: set[str] = set()
        self._highlighted_service: str = ""

        # Deploy studio state
        self._active_category: str = "trending"
        self._studio_items: list[dict[str, Any]] = []
        self._selected_item: dict[str, Any] | None = None
        self._quants: list[GgufFileInfo] = []
        self._mmprojs: list[GgufFileInfo] = []
        self._selected_quant: GgufFileInfo | None = None
        self._selected_gpu: str = "rtx6000-48g"
        self._deploy_blocked_reason: str = ""
        self._deploy_in_progress: bool = False
        self._repo_access: dict[str, str] = {}  # repo_id -> "ok" | "need_login" | "need_agree" | "checking" | "unknown"
        self._gpu_quotas: dict[str, dict[str, int]] | None = None
        self._quants_loaded: bool = False
        self._quota_action_target: str = ""

    def compose(self) -> ComposeResult:
        cfg = self.engine.load_config()
        yield Header(show_clock=True)
        with TabbedContent(initial=self._initial_tab, id="main-tabs"):
            # ==================== TAB 1: SERVICES ====================
            with TabPane("1 · Services", id="tab-services"):
                yield Static("", id="kpi-bar")
                with Horizontal(id="services-split"):
                    with Vertical(id="services-left") as left:
                        left.border_title = "托管服务列表 (↑/↓ 浏览 · Space 勾选 · w 唤醒 · s 休眠 · t 测速)"
                        yield DataTable(id="services-table", cursor_type="row")
                    with Vertical(id="services-right") as right:
                        right.border_title = "实时详情与性能预测"
                        with VerticalScroll(id="service-detail-scroll"):
                            yield Static("选择左侧任意服务查看详情。", id="service-inspector")
                            with Collapsible(
                                title="🚀 调用与测试样例（点击展开）",
                                collapsed=True,
                                id="service-usage-collapsible",
                            ):
                                yield Static("选中服务后点击展开调用与测试样例。", id="service-usage-body")
                        with Horizontal(id="service-actions"):
                            yield Button("Wake", id="btn-wake", variant="success", compact=True)
                            yield Button("Sleep", id="btn-sleep", variant="warning", compact=True)
                            yield Button("Test", id="btn-test", variant="primary", compact=True)
                            yield Button("Guard", id="btn-guard", compact=True)
                            yield Button("Refresh", id="btn-refresh", compact=True)

            # ==================== TAB 2: DEPLOY STUDIO ====================
            with TabPane("2 · Deploy Studio", id="tab-deploy"):
                with Horizontal(id="deploy-split"):
                    with Vertical(id="deploy-left"):
                        with Horizontal(id="cat-bar"):
                            yield Button("热门", id="cat-trending", classes="active-cat", compact=True)
                            yield Button("推理", id="cat-general", compact=True)
                            yield Button("代码", id="cat-coding", compact=True)
                            yield Button("视觉", id="cat-vision", compact=True)
                            yield Button("创意", id="cat-abliterated", compact=True)
                            yield Button("L4轻模", id="cat-lightweight", compact=True)
                            yield Button("本地AR", id="cat-local", compact=True)
                        with Horizontal(id="search-row"):
                            yield Input(
                                placeholder="按 / 聚焦，搜 HuggingFace GGUF（如 qwen3 / deepseek / gemma）回车...",
                                id="search-input",
                            )
                            yield Button("搜索", id="btn-search", variant="primary", compact=True)
                            hf_btn_label = f"✓ HF:{cfg.hf_username[:8]}" if cfg.hf_token_secret_name and cfg.hf_username else ("✓ HF已授权" if cfg.hf_token_secret_name else "HF登录")
                            yield Button(
                                hf_btn_label,
                                id="btn-hf-login",
                                variant="success" if cfg.hf_token_secret_name else "default",
                                compact=True,
                            )
                        with Vertical(id="models-box") as mbox:
                            mbox.border_title = "1. 模型仓库 / 本地镜像（↑/↓ 选行）"
                            yield DataTable(id="models-table", cursor_type="row")
                        with Vertical(id="quants-box") as qbox:
                            qbox.border_title = "2. GGUF 量化档位（自动解析精确体积）"
                            yield DataTable(id="quants-table", cursor_type="row")

                    with VerticalScroll(id="deploy-right") as dright:
                        dright.border_title = "3. 选卡 · 限预算 · 实时性能预测"
                        yield Label("GPU 卡型预设：", classes="field-label")
                        with RadioSet(id="gpu-radio"):
                            yield RadioButton("l4-24g      · L4 24GB ($1.05/h)", id="gpu-l4-24g")
                            yield RadioButton("rtx6000-48g · RTX6000 48GB ($1.59/h)", id="gpu-rtx6000-48g", value=True)
                            yield RadioButton("rtx6000-96g · RTX6000 96GB ($3.19/h)", id="gpu-rtx6000-96g")

                        yield Label("小时上限 (USD/h) & 服务名：", classes="field-label")
                        with Horizontal(id="cap-row"):
                            yield Input(value=f"{cfg.default_max_hourly_usd:.2f}", placeholder="USD/h", id="cap-input")
                            yield Input(value="", placeholder="Cloud Run 服务名 (自动生成)", id="name-input")

                        yield Static("", id="telemetry-card")

                        yield Label("鉴权 & 推理思考：", classes="field-label")
                        with Horizontal(id="select-row"):
                            yield Select(
                                [
                                    ("Bearer Key", AuthMode.BEARER.value),
                                    ("Sidecar Proxy", AuthMode.SIDECAR.value),
                                    ("GCP IAM", AuthMode.IAM.value),
                                ],
                                value=AuthMode.BEARER.value,
                                allow_blank=False,
                                compact=True,
                                id="auth-select",
                            )
                            yield Select(
                                [
                                    ("思考: low", "low"),
                                    ("思考: none", "none"),
                                    ("思考: medium", "medium"),
                                    ("思考: 默认", ""),
                                ],
                                value="low",
                                allow_blank=False,
                                compact=True,
                                id="reason-select",
                            )

                        with Horizontal(id="check-row"):
                            yield Checkbox("mmproj", value=True, compact=True, id="chk-mmproj")
                            yield Checkbox("区域冗余", value=False, compact=True, id="chk-zonal")
                            yield Checkbox("清GCS", value=True, compact=True, id="chk-clean-gcs")

                        with Horizontal(id="deploy-btn-row"):
                            yield Button("Dry-Run YAML", id="btn-dry-run", compact=True)
                            yield Button("构建并部署", id="btn-deploy", variant="success", compact=True)
                            yield Button("配额申请", id="btn-quota", compact=True)

            # ==================== TAB 3: BUDGET & PERF MATRIX ====================
            with TabPane("3 · Budget & Perf", id="tab-matrix"):
                with Horizontal(id="matrix-controls"):
                    yield Select(
                        [(label, idx) for idx, (label, _) in enumerate(_MATRIX_SCENARIOS)],
                        value=3,
                        allow_blank=False,
                        compact=True,
                        id="matrix-model-select",
                    )
                    yield Input(value=f"{cfg.default_max_hourly_usd:.2f}", placeholder="预算 $/h", id="matrix-cap-input")
                    yield Checkbox("区域冗余 (+36%)", value=False, compact=True, id="matrix-zonal")
                yield DataTable(id="matrix-table", cursor_type="row")
                yield Static("", id="matrix-notes")
        log = RichLog(id="activity-log", highlight=True, markup=True)
        log.border_title = "实时任务与操作日志 (全局可见 · 异步执行)"
        yield log
        yield Footer()

    def on_mount(self) -> None:
        self._init_tables()
        self._reload_services_table(refresh_live=False)
        self._refresh_matrix()
        self._load_category("trending", live=False)  # Instant curated render; user clicks or searches for live HF
        self._bg_fetch_gpu_quotas()
        self._focus_tab_primary_widget(self._initial_tab)
        self._log("已进入 crgpu 全屏控制台。按 [bold cyan]1/2/3[/bold cyan] 切标签，按 [bold cyan]/[/bold cyan] 搜模型，[bold cyan]Space[/bold cyan] 勾选。")

    @work(thread=True)
    def _bg_fetch_gpu_quotas(self) -> None:
        fn = getattr(self.engine, "fetch_gpu_quotas", None)
        if not callable(fn):
            return
        try:
            q = fn()
        except Exception:
            q = None
        if q:
            self._gpu_quotas = q
            self.call_from_thread(self._update_gpu_radio_quota_labels)
            self.call_from_thread(self._refresh_deploy_telemetry)

    def _update_gpu_radio_quota_labels(self) -> None:
        if not self._gpu_quotas:
            return
        base_labels = {
            "l4-24g": ("nvidia-l4", "l4-24g      · L4 24GB ($1.05/h)"),
            "rtx6000-48g": ("nvidia-rtx-pro-6000", "rtx6000-48g · RTX6000 48GB ($1.59/h)"),
            "rtx6000-96g": ("nvidia-rtx-pro-6000", "rtx6000-96g · RTX6000 96GB ($3.19/h)"),
        }
        zonal = self.query_one("#chk-zonal", Checkbox).value
        mode = "zonal" if zonal else "non_zonal"
        for pid, (accel, base) in base_labels.items():
            lim = self._gpu_quotas.get(accel, {}).get(mode, 0)
            tag = " ✓有配额" if lim > 0 else " ✗无配额"
            try:
                self.query_one(f"#gpu-{pid}", RadioButton).label = f"{base}{tag}"
            except Exception:
                pass

    def _focus_tab_primary_widget(self, tab_id: str) -> None:
        target_map = {
            "tab-services": "#services-table",
            "tab-deploy": "#models-table",
            "tab-matrix": "#matrix-table",
        }
        selector = target_map.get(tab_id)
        if selector:
            try:
                self.query_one(selector).focus()
            except Exception:
                pass

    def _init_tables(self) -> None:
        stbl = self.query_one("#services-table", DataTable)
        stbl.add_columns("选", "服务名", "状态", "卡型", "时价 / 上限", "AR 存储")

        mtbl = self.query_one("#models-table", DataTable)
        mtbl.add_columns("#", "模型仓库 / 镜像", "热度/来源", "推荐卡型")

        qtbl = self.query_one("#quants-table", DataTable)
        qtbl.add_columns("量化", "体积", "预估显存", "AR 月费", "文件名")

        xtbl = self.query_one("#matrix-table", DataTable)
        xtbl.add_columns("GPU 卡型", "显存 / 配置", "小时价", "预算状态", "显存占用预测", "预测生成速度", "预测 Prefill", "Zstd 冷启加载")

    def _log(self, msg: str) -> None:
        self.query_one("#activity-log", RichLog).write(msg)

    # -----------------------------------------------------------------------
    # Actions & Keybindings
    # -----------------------------------------------------------------------

    def action_switch_tab(self, tab_id: str) -> None:
        self._switch_to_tab_safe(tab_id)

    def _switch_to_tab_safe(self, tab_id: str) -> None:
        """Switch tab cleanly even from inside a Button.Pressed click handler.

        Textual queues a `TabPane.Focused` message when a button inside a pane is clicked;
        re-asserting the active tab and shifting focus after refresh prevents bounce-back.
        """
        tabs = self.query_one("#main-tabs", TabbedContent)
        tabs.active = tab_id
        self._focus_tab_primary_widget(tab_id)

        def _finalize() -> None:
            tabs.active = tab_id
            self._focus_tab_primary_widget(tab_id)

        self.call_after_refresh(_finalize)

    def action_focus_search(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "tab-deploy"
        self.query_one("#search-input", Input).focus()

    def action_toggle_select_service(self) -> None:
        tabs = self.query_one("#main-tabs", TabbedContent)
        if tabs.active != "tab-services" or not self._highlighted_service:
            return
        name = self._highlighted_service
        if name in self._checked_services:
            self._checked_services.remove(name)
        else:
            self._checked_services.add(name)
        self._render_services_rows()

    def action_refresh_services(self) -> None:
        self._log("[cyan]▸ 正在刷新 Cloud Run 控制面状态（不唤醒 GPU）...[/cyan]")
        self._bg_refresh_services()

    def action_wake_selected(self) -> None:
        if not self._highlighted_service:
            self._log("[yellow]请先在 Services 表中选中一个服务。[/yellow]")
            return
        self._bg_wake(self._highlighted_service)

    def action_sleep_selected(self) -> None:
        targets = sorted(self._checked_services) if self._checked_services else ([self._highlighted_service] if self._highlighted_service else [])
        if not targets:
            self._log("[yellow]请先用 Space 勾选或高亮一个要休眠的服务。[/yellow]")
            return
        self._bg_sleep(targets)

    def action_test_selected(self) -> None:
        if not self._highlighted_service:
            self._log("[yellow]请先选中一个服务再执行端到端测速。[/yellow]")
            return
        self._bg_test(self._highlighted_service)

    def action_guard_once(self) -> None:
        self._bg_guard_once()

    # -----------------------------------------------------------------------
    # Tab 1: Services Master-Detail Rendering & Workers
    # -----------------------------------------------------------------------

    def _reload_services_table(self, *, refresh_live: bool) -> None:
        try:
            self._statuses = self.engine.status(refresh_live=refresh_live)
        except Exception as exc:
            self._log(f"[red]加载服务失败: {escape_markup(redact_text(str(exc)))}[/red]")
            self._statuses = []
        self._update_kpi_bar()
        self._render_services_rows()

    def _update_kpi_bar(self) -> None:
        cfg = self.engine.load_config()
        running = sum(1 for s in self._statuses if s.live_state == RuntimeState.RUNNING)
        sleeping = sum(1 for s in self._statuses if s.live_state == RuntimeState.SLEEPING)
        total_gb = sum(s.record.storage_gb for s in self._statuses)
        monthly = max(0.0, total_gb - 0.5) * 0.10 if total_gb > 0 else 0.0
        hooks_note = "Hooks: 已配置" if (cfg.post_deploy_hook or cfg.gateway_type != "none") else "Hooks: 纯净模式"
        proj_display = (
            "[bold yellow]⚠ 未绑定GCP项目(按c鉴权)[/bold yellow]"
            if (not cfg.project_id or cfg.project_id == "my-gcp-project")
            else f"[bold cyan]{escape_markup(cfg.project_id)}[/bold cyan] ({escape_markup(cfg.region)})"
        )
        self.query_one("#kpi-bar", Static).update(
            f"{proj_display}  │  "
            f"默认上限 [bold green]${cfg.default_max_hourly_usd:.2f}/h[/bold green]  │  "
            f"配额 [bold]{cfg.regional_memory_quota_gi} GiB[/bold]  │  "
            f"服务 [bold]{len(self._statuses)}[/bold] (在线 {running} / 休眠 {sleeping})  │  "
            f"AR {total_gb:.1f} GB (≈${monthly:.2f}/月)  │  [dim]{hooks_note}[/dim]"
        )

    def _render_services_rows(self) -> None:
        tbl = self.query_one("#services-table", DataTable)
        prev_row = tbl.cursor_row
        tbl.clear()
        for st in self._statuses:
            rec = st.record
            mark = "[✓]" if rec.name in self._checked_services else "[ ]"
            state_icon = {
                RuntimeState.RUNNING: "● RUNNING",
                RuntimeState.IDLE_ZERO: "◐ IDLE",
                RuntimeState.SLEEPING: "○ SLEEP",
                RuntimeState.UNKNOWN: "? UNKNOWN",
            }.get(st.live_state, "?")
            rate = f"${st.cost.max_total_usd_per_hour:.2f}/${rec.budget.max_hourly_usd:.2f}"
            ar_str = f"{rec.storage_gb:.1f}G (${st.cost.storage_usd_per_month:.2f})" if rec.storage_gb > 0 else "-"
            tbl.add_row(mark, rec.name, state_icon, rec.preset_id, rate, ar_str, key=rec.name)
        if self._statuses:
            target_row = min(prev_row, len(self._statuses) - 1) if prev_row >= 0 else 0
            tbl.move_cursor(row=target_row)
            self._highlighted_service = self._statuses[target_row].record.name
            self._update_service_inspector(self._statuses[target_row])
        else:
            self._highlighted_service = ""
            self.query_one("#service-inspector", Static).update(
                "[dim]暂无已纳管服务。按 [bold cyan]2[/bold cyan] 进入 Deploy Studio 快速部署一个开源模型。[/dim]"
            )
            self.query_one("#service-usage-collapsible", Collapsible).display = False

    def _update_service_inspector(self, st: ServiceStatus) -> None:
        rec = st.record
        est_weight = max(1.0, rec.storage_gb - 2.6) if rec.storage_gb > 3.0 else 12.0
        mm_gb = 0.9 if rec.mmproj_path else 0.0
        pred = predict_performance(
            rec.preset_id,
            weight_gb=est_weight,
            mmproj_gb=mm_gb,
            ctx_size=rec.ctx_size,
            n_parallel=rec.n_parallel,
            model_hint=rec.model_alias or rec.name,
        )
        vram_color = "green" if pred.vram_fit == "comfortable" else ("yellow" if pred.vram_fit == "tight" else "red")
        lines = [
            f"[bold cyan]{escape_markup(rec.name)}[/bold cyan]  [dim]({escape_markup(rec.model_alias)})[/dim]",
            f"状态: [bold]{st.live_state.value.upper()}[/bold]  ·  卡型: [bold]{rec.preset_id}[/bold]  ·  {rec.runner.value}",
            f"单价: [bold green]${st.cost.max_total_usd_per_hour:.2f}/h[/bold green] (≈¥{st.cost.max_total_usd_per_hour * USD_TO_CNY:.1f}/h)  ·  上限: [bold]${rec.budget.max_hourly_usd:.2f}/h[/bold]",
            f"会话: ${st.accrued_session_usd:.4f} ({st.budget_ratio:.0%})  ·  AR: {rec.storage_gb:.1f} GB (${st.cost.storage_usd_per_month:.2f}/月)",
            f"鉴权: {rec.auth_mode.value}  ·  [dim]{escape_markup(mask_secret_ref(rec.secret_ref))}[/dim]",
            f"端点: [dim]{escape_markup(st.live_url or '(已休眠)')}[/dim]",
            "",
            "[bold]▸ 性能估算 (校准模型)[/bold]",
            f"  吐字速度: [bold green]{pred.decode_tok_s_low:.0f}–{pred.decode_tok_s_high:.0f} tok/s[/bold green]  ·  Prefill ~{pred.prefill_tok_s_low:.0f}–{pred.prefill_tok_s_high:.0f}",
            f"  显存估算: [{vram_color}]{pred.vram_total_gib:.1f}/{pred.vram_capacity_gib:.0f} GiB [{_vram_bar(pred.vram_ratio)}] {pred.vram_ratio:.0%}[/{vram_color}]",
            f"  Zstd 冷启: ~{pred.cold_load_sec:.0f}s (自动唤醒 ~{pred.auto_wake_sec_low:.0f}–{pred.auto_wake_sec_high:.0f}s)",
        ]
        self.query_one("#service-inspector", Static).update("\n".join(lines))

        usage_body = self.query_one("#service-usage-body", Static)
        usage_box = self.query_one("#service-usage-collapsible", Collapsible)
        if st.live_url or rec.url:
            cfg = self.engine.load_config()
            sn = build_usage_snippets(rec, url=st.live_url or rec.url, gateway_url=cfg.new_api_url)
            u_lines = [
                f"CLI 测速: [cyan]{escape_markup(sn['test_cmd'])}[/cyan]",
                f"OpenAI : [dim]Base URL[/dim] {escape_markup(sn['base_url'])}  ·  [dim]Model[/dim] [bold]{escape_markup(sn['model'])}[/bold]",
            ]
            if sn["gateway_base_url"]:
                u_lines.append(
                    f"本地网关: {escape_markup(sn['gateway_base_url'])} (渠道 #{rec.new_api_channel_id})"
                )
            u_lines.extend([
                "curl 样例 [dim](动态取 Keychain，无明文密钥)[/dim]:",
                f"[dim]{escape_markup(sn['curl_multiline'])}[/dim]",
                f"停机停表: [yellow]{escape_markup(sn['sleep_cmd'])}[/yellow]",
            ])
            usage_body.update("\n".join(u_lines))
            usage_box.display = True
        else:
            usage_body.update("[dim]该服务当前无可用端点，唤醒后自动生成调用样例。[/dim]")
            usage_box.display = False

    def _log_usage_examples(self, record: Any, *, url: str = "") -> None:
        if record is None or not (url or getattr(record, "url", "")):
            return
        cfg = self.engine.load_config()
        sn = build_usage_snippets(record, url=url, gateway_url=cfg.new_api_url)
        self._log(f"[cyan]▸ 测试命令:[/cyan] {escape_markup(sn['test_cmd'])}")
        gw_part = f"  ·  本地网关: {escape_markup(sn['gateway_base_url'])}" if sn["gateway_base_url"] else ""
        self._log(
            f"[cyan]▸ OpenAI接入:[/cyan] Base URL={escape_markup(sn['base_url'])}  Model={escape_markup(sn['model'])}{gw_part}"
        )
        self._log(f"[cyan]▸ curl样例:[/cyan] [dim]{escape_markup(sn['curl_oneline'])}[/dim]")

    @on(DataTable.RowHighlighted, "#services-table")
    def _on_service_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None:
            return
        name = str(event.row_key.value)
        self._highlighted_service = name
        for st in self._statuses:
            if st.record.name == name:
                self._update_service_inspector(st)
                break

    @on(Button.Pressed, "#btn-wake")
    def _btn_wake(self) -> None:
        self.action_wake_selected()

    @on(Button.Pressed, "#btn-sleep")
    def _btn_sleep(self) -> None:
        self.action_sleep_selected()

    @on(Button.Pressed, "#btn-test")
    def _btn_test(self) -> None:
        self.action_test_selected()

    @on(Button.Pressed, "#btn-guard")
    def _btn_guard(self) -> None:
        self.action_guard_once()

    @on(Button.Pressed, "#btn-refresh")
    def _btn_refresh(self) -> None:
        self.action_refresh_services()

    @work(thread=True)
    def _bg_refresh_services(self) -> None:
        statuses = self.engine.status(refresh_live=True)
        self.call_from_thread(self._apply_statuses, statuses, "已刷新最新 Cloud Run 状态。")

    def _apply_statuses(self, statuses: list[ServiceStatus], note: str) -> None:
        self._statuses = statuses
        self._update_kpi_bar()
        self._render_services_rows()
        self._log(f"[green]✓ {escape_markup(note)}[/green]")

    @work(thread=True)
    def _bg_wake(self, name: str) -> None:
        self.call_from_thread(self._log, f"[cyan]⚡ 正在唤醒 {escape_markup(name)}...[/cyan]")
        try:
            res = self.engine.wake(name, timeout_seconds=180, on_progress=lambda m: self.call_from_thread(self._log, f"[dim]▸ {escape_markup(m)}[/dim]"))
            msg = f"✓ {name} 已就绪 ({res.elapsed_seconds:.1f}s) -> {res.url}" if res.ready else f"⚠ {name} 未就绪 (HTTP {res.health_status_code})"
            self.call_from_thread(self._log, f"[green]{escape_markup(msg)}[/green]" if res.ready else f"[yellow]{escape_markup(msg)}[/yellow]")
            if res.ready:
                try:
                    rec = self.engine.get_service(name)
                    self.call_from_thread(self._log_usage_examples, rec, url=res.url)
                except Exception:
                    pass
        except Exception as exc:
            self.call_from_thread(self._log, f"[red]✗ 唤醒失败: {escape_markup(redact_text(str(exc)))}[/red]")
        self.call_from_thread(self._reload_services_table, refresh_live=False)

    @work(thread=True)
    def _bg_sleep(self, names: list[str]) -> None:
        for name in names:
            self.call_from_thread(self._log, f"[yellow]💤 正在休眠 {escape_markup(name)}...[/yellow]")
            try:
                res = self.engine.sleep(name, disable_new_api_channel=False)
                self.call_from_thread(
                    self._log,
                    f"[green]✓ {escape_markup(name)} 已停机停表（预估省下尾费 ${res.estimated_saved_idle_usd:.3f}）[/green]",
                )
                self._checked_services.discard(name)
            except Exception as exc:
                self.call_from_thread(self._log, f"[red]✗ {escape_markup(name)} 休眠失败: {escape_markup(redact_text(str(exc)))}[/red]")
        self.call_from_thread(self._reload_services_table, refresh_live=False)

    @work(thread=True)
    def _bg_test(self, name: str) -> None:
        self.call_from_thread(self._log, f"[cyan]🧪 正在端到端验证 {escape_markup(name)} (/health + 401 + chat)...[/cyan]")
        try:
            res = self.engine.test_service(name)
            tps = f"{res.tokens_per_sec:.1f} tok/s" if res.tokens_per_sec else "-"
            ok = bool(res.health_ok and res.chat_ok and not res.error)
            status = "PASS" if ok else f"FAIL ({res.error})"
            preview = f" · 回复: {res.reply_preview[:60]}" if res.reply_preview else ""
            self.call_from_thread(
                self._log,
                f"[green]✓ test {escape_markup(name)}: {escape_markup(status)} · 延迟 {res.chat_latency_ms:.0f}ms · {tps}{escape_markup(preview)}[/green]",
            )
            if ok:
                try:
                    rec = self.engine.get_service(name)
                    self.call_from_thread(self._log_usage_examples, rec, url=res.url)
                except Exception:
                    pass
        except Exception as exc:
            self.call_from_thread(self._log, f"[red]✗ 测试失败: {escape_markup(redact_text(str(exc)))}[/red]")

    @work(thread=True)
    def _bg_guard_once(self) -> None:
        try:
            ticks = self.engine.guard_once()
            for t in ticks:
                self.call_from_thread(
                    self._log,
                    f"[cyan]🛡️ guard {escape_markup(t.name)}[/cyan]: {t.action} · ${t.accrued_usd:.4f}/${t.max_hourly_usd:.2f} ({t.ratio:.0%})",
                )
        except Exception as exc:
            self.call_from_thread(self._log, f"[red]✗ guard 失败: {escape_markup(redact_text(str(exc)))}[/red]")
        self.call_from_thread(self._reload_services_table, refresh_live=False)

    # -----------------------------------------------------------------------
    # Tab 2: Deploy Studio (Catalog / Search / Quantization / Live Telemetry)
    # -----------------------------------------------------------------------

    def _set_active_cat_button(self, cat_key: str) -> None:
        self._active_category = cat_key
        for btn in self.query("#cat-bar Button"):
            btn.set_class(btn.id == f"cat-{cat_key}", "active-cat")

    @on(Button.Pressed, "#cat-bar Button")
    def _on_cat_button(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        cat_key = btn_id.removeprefix("cat-")
        self._set_active_cat_button(cat_key)
        if cat_key == "local":
            self._load_local_images()
        else:
            self._load_category(cat_key, live=True)

    def _hf_token(self) -> str | None:
        fn = getattr(self.engine, "get_hf_token", None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                return None
        return None

    def action_open_gcp_setup(self) -> None:
        def _on_action(choice: tuple[str, str, str] | None) -> None:
            if not choice:
                return
            action, proj, reg = choice
            if action == "login":
                login_fn = getattr(self.engine, "gcp_interactive_login", None)
                if not callable(login_fn):
                    self.notify("请在终端运行 crgpu gcp-login 完成 Google 登录。", severity="warning")
                    return
                try:
                    with self.suspend():
                        rc = login_fn(no_browser=False)
                except Exception as exc:
                    self._log(f"[red]✗ 启动 gcloud auth login 失败: {escape_markup(redact_text(str(exc)))}[/red]")
                    return
                if rc == 0:
                    self._log("[green]✓ Google Cloud 浏览器登录成功！[/green]")
                    self.notify("Google Cloud 登录成功", timeout=4)
                else:
                    self._log(f"[yellow]⚠ gcloud auth login 退出码 {rc}。[/yellow]")
                # Re-open modal refreshed so user can pick project & bootstrap immediately
                self.call_after_refresh(self.action_open_gcp_setup)
            elif action == "bootstrap":
                self._bg_bootstrap_gcp(proj, reg)

        self.push_screen(GcpSetupScreen(self.engine), _on_action)

    @work(thread=True)
    def _bg_bootstrap_gcp(self, project_id: str, region: str) -> None:
        self.call_from_thread(self._log, f"[cyan]☁️ 正在初始化 GCP 项目 ({escape_markup(project_id or '当前配置')} · {escape_markup(region)})...[/cyan]")
        try:
            res = self.engine.bootstrap_gcp(
                project_id=project_id or None,
                region=region or None,
                on_progress=lambda m: self.call_from_thread(self._log, f"[dim]▸ {escape_markup(m)}[/dim]"),
            )
            created = ", ".join(res.get("created_ar_repos") or []) or "均已存在"
            self.call_from_thread(
                self._log,
                f"[bold green]✓ GCP 项目初始化完成: {escape_markup(res['project_id'])} ({escape_markup(res['region'])}) · AR 仓库: {escape_markup(created)}[/bold green]",
            )
            self.call_from_thread(self.notify, f"GCP 环境就绪: {res['project_id']}", timeout=5)
            self.call_from_thread(self._update_kpi_bar)
            self.call_from_thread(self._refresh_deploy_telemetry)
        except Exception as exc:
            err = redact_text(str(exc))
            self.call_from_thread(self._log, f"[red]✗ GCP 初始化失败: {escape_markup(err)}[/red]")
            self.call_from_thread(self.notify, f"GCP 初始化失败: {err[:70]}", severity="error", timeout=6)

    def action_open_hf_login(self) -> None:
        cfg = self.engine.load_config()
        repo_hint = ""
        if self._selected_item and self._selected_item.get("kind") == "hf":
            m: CatalogModel = self._selected_item["model"]
            if m.is_gated:
                repo_hint = m.repo_id

        def _on_token(token: str | None) -> None:
            if token:
                self._bg_configure_hf_auth(token)

        self.push_screen(HfLoginScreen(repo_hint=repo_hint, current_user=cfg.hf_username), _on_token)

    @on(Button.Pressed, "#btn-hf-login")
    def _on_hf_login_btn(self) -> None:
        self.action_open_hf_login()

    @work(thread=True)
    def _bg_configure_hf_auth(self, token: str) -> None:
        self.call_from_thread(self._log, "[cyan]🔑 正在验证 HuggingFace Token 并同步至 Keychain 与 GCP Secret Manager...[/cyan]")
        try:
            res = self.engine.configure_hf_auth(
                token,
                on_progress=lambda m: self.call_from_thread(self._log, f"[dim]▸ {escape_markup(m)}[/dim]"),
            )
            user = str(res.get("username") or "user")
            sec = str(res.get("secret_name") or "")
            self.call_from_thread(
                self._log,
                f"[bold green]✓ HuggingFace 已登录 (@{escape_markup(user)}) · Secret Manager: {escape_markup(sec)}[/bold green]",
            )
            self.call_from_thread(self.notify, f"HuggingFace 已授权 (@{user})", timeout=5)
            self.call_from_thread(self._refresh_hf_auth_ui)
        except Exception as exc:
            err = redact_text(str(exc))
            self.call_from_thread(self._log, f"[red]✗ HF 授权失败: {escape_markup(err)}[/red]")
            self.call_from_thread(self.notify, f"HF 授权失败: {err[:70]}", severity="error", timeout=6)

    def _refresh_hf_auth_ui(self) -> None:
        cfg = self.engine.load_config()
        btn = self.query_one("#btn-hf-login", Button)
        if cfg.hf_token_secret_name:
            btn.label = f"✓ HF:{cfg.hf_username[:8]}" if cfg.hf_username else "✓ HF已授权"
            btn.variant = "success"
        else:
            btn.label = "HF登录"
            btn.variant = "default"
        # Refresh gated badges in current table without losing selection
        self._repo_access.clear()
        if self._studio_items:
            tbl = self.query_one("#models-table", DataTable)
            cur = tbl.cursor_row
            self._render_studio_model_rows()
            if 0 <= cur < len(self._studio_items):
                tbl.move_cursor(row=cur)
        self._refresh_deploy_telemetry()

    def _open_gated_agree_modal(self, repo_id: str, file_path: str) -> None:
        cfg = self.engine.load_config()

        def _on_choice(choice: str | None) -> None:
            if choice == "relogin":
                self.action_open_hf_login()
            elif choice == "verify":
                self._bg_verify_gated_access(repo_id, file_path, announce=True)

        self.push_screen(GatedAgreeScreen(repo_id=repo_id, username=cfg.hf_username), _on_choice)

    @work(thread=True)
    def _bg_verify_gated_access(self, repo_id: str, file_path: str, *, announce: bool) -> None:
        probe_fn = getattr(self.engine, "check_hf_file_access", None)
        if not callable(probe_fn):
            return
        self._repo_access[repo_id] = "checking"
        self.call_from_thread(self._refresh_deploy_telemetry)
        res = probe_fn(repo_id, file_path)
        state = str(res.get("state") or "unknown")
        self._repo_access[repo_id] = state
        if announce:
            if state == "ok":
                self.call_from_thread(self._log, f"[bold green]✓ 已验证具备 {escape_markup(repo_id)} 下载权限，可直接点击「构建并部署」！[/bold green]")
                self.call_from_thread(self.notify, f"已获授权: {repo_id}", timeout=5)
            elif state == "need_agree":
                self.call_from_thread(self._log, f"[yellow]! 仍返回 HTTP 403 GatedRepo：请确认已在 https://huggingface.co/{escape_markup(repo_id)} 点击 Agree，且 Token 有权访问 public gated repos。[/yellow]")
                self.call_from_thread(self.notify, "仍为 403：请先在网页点 Agree 或换 Classic Read Token", severity="warning", timeout=6)
            elif state == "need_login":
                self.call_from_thread(self._log, f"[yellow]! 返回 HTTP 401：请重新配置有效 HF Read Token。[/yellow]")
        self.call_from_thread(self._refresh_deploy_telemetry)

    @on(Button.Pressed, "#btn-search")
    def _on_search_btn(self) -> None:
        q = self.query_one("#search-input", Input).value.strip()
        if q:
            self._bg_search_hf(q)

    @on(Input.Submitted, "#search-input")
    def _on_search_submit(self, event: Input.Submitted) -> None:
        q = event.value.strip()
        if q:
            self._bg_search_hf(q)

    def _load_local_images(self) -> None:
        list_fn = getattr(self.engine, "list_available_images", None)
        items: list[dict[str, Any]] = []
        if callable(list_fn):
            try:
                for img in list_fn(include_remote=False):
                    items.append({"kind": "image", **img})
            except Exception:
                pass
        self._apply_studio_models(items, title="本地 / AR 已有镜像")

    def _load_category(self, cat_key: str, *, live: bool) -> None:
        cat = ModelCategory(cat_key)
        cfg = self.engine.load_config()
        catalog = get_hf_catalog(cfg, hf_token=self._hf_token())
        if not live:
            models, _ = catalog.list_by_category(cat, limit=10, live=False)
            self._apply_studio_models(
                [{"kind": "hf", "model": m} for m in models],
                title=f"{CATEGORY_META[cat][0]} (精选)",
            )
        else:
            self._bg_fetch_category(cat)

    @work(thread=True)
    def _bg_fetch_category(self, cat: ModelCategory) -> None:
        catalog = get_hf_catalog(self.engine.load_config(), hf_token=self._hf_token())
        models, live = catalog.list_by_category(cat, limit=10, live=True)
        tag = "实时+精选" if live else "离线精选"
        self.call_from_thread(
            self._apply_studio_models,
            [{"kind": "hf", "model": m} for m in models],
            f"{CATEGORY_META[cat][0]} ({tag})",
        )

    @work(thread=True)
    def _bg_search_hf(self, query: str) -> None:
        catalog = get_hf_catalog(self.engine.load_config(), hf_token=self._hf_token())
        try:
            models = catalog.search_models(query, limit=12)
            self.call_from_thread(
                self._apply_studio_models,
                [{"kind": "hf", "model": m} for m in models],
                f"HF 实时搜索: {query}",
            )
        except Exception as exc:
            self.call_from_thread(self._log, f"[red]HF 搜索失败: {escape_markup(str(exc))}[/red]")

    def _render_studio_model_rows(self) -> None:
        cfg = self.engine.load_config()
        hf_ready = bool(cfg.hf_token_secret_name)
        tbl = self.query_one("#models-table", DataTable)
        tbl.clear()
        for idx, item in enumerate(self._studio_items):
            if item["kind"] == "hf":
                m: CatalogModel = item["model"]
                if m.is_gated:
                    repo_label = f"🔒 {m.repo_id}"
                    heat = "🔓已授权" if hf_ready else "🔒需登录"
                else:
                    repo_label = m.repo_id
                    heat = f"↓{format_count(m.downloads)}" if m.downloads else "⭐精选"
                tbl.add_row(str(idx + 1), repo_label, heat, m.recommended_gpu, key=str(idx))
            else:
                gb = float(item.get("size_gb") or 0.0)
                tbl.add_row(str(idx + 1), str(item.get("short_name", item["image"])), f"{gb:.1f} GB (AR)", "秒启", key=str(idx))

    def _apply_studio_models(self, items: list[dict[str, Any]], title: str) -> None:
        self._studio_items = items
        self.query_one("#models-box", Vertical).border_title = f"① {title} ({len(items)} 项)"
        self._render_studio_model_rows()
        tbl = self.query_one("#models-table", DataTable)
        if items:
            tbl.move_cursor(row=0)
            self._select_studio_item(0)
        else:
            self._selected_item = None
            self.query_one("#quants-table", DataTable).clear()
            self._refresh_deploy_telemetry()

    @on(DataTable.RowHighlighted, "#models-table")
    def _on_model_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None:
            return
        self._select_studio_item(int(str(event.row_key.value)))

    def _select_studio_item(self, idx: int) -> None:
        if not 0 <= idx < len(self._studio_items):
            return
        item = self._studio_items[idx]
        self._selected_item = item
        self._quants = []
        self._mmprojs = []
        self._selected_quant = None
        self._quants_loaded = False
        qtbl = self.query_one("#quants-table", DataTable)
        qtbl.clear()

        if item["kind"] == "image":
            self._quants_loaded = True
            name_seed = str(item.get("service_name") or str(item.get("short_name", "")).split(":")[0])
            self.query_one("#name-input", Input).value = _sanitize_name(name_seed)
            self.query_one("#quants-box", Vertical).border_title = "② 已有 Zstd 镜像（无需重新构建）"
            gb = float(item.get("size_gb") or 0.0)
            qtbl.add_row("baked", f"{gb:.2f} GB" if gb else "-", "-", f"${max(0.0, gb - 0.5) * 0.10:.2f}/月", str(item["image"]), key="0")
            self._refresh_deploy_telemetry()
            return

        m: CatalogModel = item["model"]
        name_seed = m.repo_id.split("/", 1)[1].removesuffix("-GGUF").removesuffix("-gguf")
        self.query_one("#name-input", Input).value = _sanitize_name(name_seed)
        self.query_one("#quants-box", Vertical).border_title = f"② 正在解析 {m.repo_id} 的 GGUF 文件..."
        if m.is_gated and self.engine.load_config().hf_token_secret_name and m.repo_id not in self._repo_access:
            self._repo_access[m.repo_id] = "checking"
        self._bg_inspect_ggufs(m.repo_id, m.default_gguf, m.is_gated)

    @work(thread=True, exclusive=True)
    def _bg_inspect_ggufs(self, repo_id: str, default_gguf: str, is_gated: bool = False) -> None:
        cfg = self.engine.load_config()
        catalog = get_hf_catalog(cfg, hf_token=self._hf_token())
        try:
            weights, mmprojs = catalog.inspect_repo_ggufs(repo_id)
            access_state = ""
            if is_gated and cfg.hf_token_secret_name and weights:
                probe_fn = getattr(self.engine, "check_hf_file_access", None)
                if callable(probe_fn):
                    access_state = str(probe_fn(repo_id, weights[0].path).get("state") or "unknown")
            self.call_from_thread(self._apply_quants, repo_id, weights[:12], mmprojs, default_gguf, access_state)
        except Exception as exc:
            self.call_from_thread(
                self._apply_quants_fallback,
                repo_id,
                default_gguf,
                str(exc),
            )

    def _apply_quants(
        self,
        repo_id: str,
        weights: list[GgufFileInfo],
        mmprojs: list[GgufFileInfo],
        default_gguf: str,
        access_state: str = "",
    ) -> None:
        if not self._selected_item or self._selected_item.get("kind") != "hf" or self._selected_item["model"].repo_id != repo_id:
            return
        if access_state:
            self._repo_access[repo_id] = access_state
        self._quants_loaded = True
        self._quants = weights
        self._mmprojs = mmprojs
        mm_note = f" · 检测到 {mmprojs[0].path}" if mmprojs else ""
        if not weights:
            self.query_one("#quants-box", Vertical).border_title = "② 无可单文件运行的标准 GGUF（仅含分片/草稿头/补丁/定制fork格式）"
        else:
            self.query_one("#quants-box", Vertical).border_title = f"② 量化档位 ({len(weights)} 个{mm_note})"
        self.query_one("#chk-mmproj", Checkbox).value = bool(mmprojs)

        qtbl = self.query_one("#quants-table", DataTable)
        qtbl.clear()
        default_idx = 0
        for idx, f in enumerate(weights):
            if default_gguf and f.path == default_gguf:
                default_idx = idx
            qtbl.add_row(
                f.quant_label,
                f"{f.size_gb:.2f} GB",
                f"~{f.estimated_vram_gb:.1f} GB",
                f"${f.storage_usd_per_month:.2f}",
                f.path,
                key=str(idx),
            )
        if weights:
            qtbl.move_cursor(row=default_idx)
            self._selected_quant = weights[default_idx]
        self._refresh_deploy_telemetry()

    def _apply_quants_fallback(self, repo_id: str, default_gguf: str, reason: str) -> None:
        if not self._selected_item or self._selected_item.get("kind") != "hf" or self._selected_item["model"].repo_id != repo_id:
            return
        self.query_one("#quants-box", Vertical).border_title = f"② 离线模式 ({default_gguf or '手动'})"
        if default_gguf:
            est = GgufFileInfo(default_gguf, 0, 16.0, "GGUF", False, False, 19.0, "rtx6000-48g", 1.55)
            self._quants = [est]
            self._selected_quant = est
            qtbl = self.query_one("#quants-table", DataTable)
            qtbl.clear()
            qtbl.add_row("预设", "待拉取", "~19 GB", "-", default_gguf, key="0")
        self._refresh_deploy_telemetry()

    @on(DataTable.RowHighlighted, "#quants-table")
    def _on_quant_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None or not self._quants:
            return
        idx = int(str(event.row_key.value))
        if 0 <= idx < len(self._quants):
            self._selected_quant = self._quants[idx]
            self._refresh_deploy_telemetry()

    @on(RadioSet.Changed, "#gpu-radio")
    def _on_gpu_changed(self, event: RadioSet.Changed) -> None:
        if event.pressed and event.pressed.id:
            self._selected_gpu = event.pressed.id.removeprefix("gpu-")
            self._refresh_deploy_telemetry()

    @on(Input.Changed, "#cap-input")
    def _on_cap_changed(self) -> None:
        self._refresh_deploy_telemetry()

    @on(Checkbox.Changed, "#check-row Checkbox")
    def _on_deploy_check_changed(self) -> None:
        self._update_gpu_radio_quota_labels()
        self._refresh_deploy_telemetry()

    def _recommended_available_preset(self, *, zonal: bool) -> str:
        if not self._gpu_quotas:
            return ""
        cfg = self.engine.load_config()
        mode = "zonal" if zonal else "non_zonal"
        for preset in self.engine.list_presets():
            if preset.id == self._selected_gpu:
                continue
            if self._gpu_quotas.get(preset.accelerator, {}).get(mode, 0) > 0 and preset.memory_gi <= cfg.regional_memory_quota_gi:
                return preset.id
        return ""

    def action_open_quota_modal(self, *, target: str | None = None, reason: str = "") -> None:
        cfg = self.engine.load_config()
        zonal = self.query_one("#chk-zonal", Checkbox).value
        chosen_target = target or self._quota_action_target or self._selected_gpu
        console_fn = getattr(self.engine, "quota_console_url", None)
        console_url = console_fn() if callable(console_fn) else "https://g.co/cloudrun/gpu-quota"
        rec_preset = "" if chosen_target == "memory" else self._recommended_available_preset(zonal=zonal)

        def _on_result(res: dict[str, Any] | None) -> None:
            if not res:
                return
            act = res.get("action")
            if act == "switch" and res.get("preset"):
                new_pid = str(res["preset"])
                self._selected_gpu = new_pid
                try:
                    self.query_one(f"#gpu-{new_pid}", RadioButton).value = True
                except Exception:
                    pass
                self._refresh_deploy_telemetry()
                self._log(f"[green]✓ 已切换至可用卡型 {escape_markup(new_pid)}。[/green]")
            elif act == "submit":
                self._bg_submit_quota_request(
                    target=str(res["target"]),
                    zonal=bool(res["zonal"]),
                    value=float(res["value"]),
                    justification=str(res.get("justification") or ""),
                )

        self.push_screen(
            QuotaRequestScreen(
                target=chosen_target,
                zonal=zonal if chosen_target != "memory" else False,
                project_id=cfg.project_id,
                region=cfg.region or "us-central1",
                console_url=console_url,
                recommended_preset=rec_preset,
                reason_banner=reason,
            ),
            _on_result,
        )

    @on(Button.Pressed, "#btn-quota")
    def _on_quota_btn(self) -> None:
        self.action_open_quota_modal()

    @work(thread=True)
    def _bg_submit_quota_request(self, *, target: str, zonal: bool, value: float, justification: str) -> None:
        fn = getattr(self.engine, "request_quota_increase", None)
        if not callable(fn):
            self.call_from_thread(self._log, "[yellow]请在命令行运行 crgpu quota request 提交配额申请。[/yellow]")
            return
        self.call_from_thread(
            self._log,
            f"[cyan]📨 正在向 Google Cloud Quotas API 提交配额申请 ({escape_markup(target)} → {value:g})...[/cyan]",
        )
        try:
            res = fn(target, value=value, zonal=zonal, justification=justification, dry_run=False)
            if res.get("immediately_granted"):
                self.call_from_thread(
                    self._log,
                    f"[bold green]✓ GCP 已即时批准配额: {escape_markup(res['label'])} → {res.get('granted_display'):g} {escape_markup(res['unit_label'])}！[/bold green]",
                )
                self.call_from_thread(self.notify, "GCP 配额已即时批准！", timeout=6)
                self._bg_fetch_gpu_quotas()
            else:
                self.call_from_thread(
                    self._log,
                    f"[bold yellow]⏳ 已提交 GCP 配额审核 ({escape_markup(res.get('preference_id', ''))}): "
                    f"{res['current_display']:g} → {res['requested_display']:g} {escape_markup(res['unit_label'])} · "
                    f"跟踪: {escape_markup(res.get('console_url', ''))}[/bold yellow]",
                )
                self.call_from_thread(self.notify, "已提交 GCP 配额审核，结果将发往你的 Google 邮箱", timeout=6)
        except Exception as exc:
            err = redact_text(str(exc))
            self.call_from_thread(self._log, f"[red]✗ 配额申请失败: {escape_markup(err)}[/red]")
            self.call_from_thread(self.notify, f"配额申请失败: {err[:70]}", severity="error", timeout=6)

    @on(Select.Changed, "#auth-select")
    def _on_auth_changed(self) -> None:
        self._refresh_deploy_telemetry()

    def _current_weight_and_mmproj(self) -> tuple[float, float, str]:
        if self._selected_quant is not None:
            mm = self._mmprojs[0].size_gb if (self._mmprojs and self.query_one("#chk-mmproj", Checkbox).value) else 0.0
            hint = self._selected_item["model"].repo_id if (self._selected_item and self._selected_item["kind"] == "hf") else ""
            return max(1.0, self._selected_quant.size_gb), mm, hint
        if self._selected_item and self._selected_item["kind"] == "image":
            gb = float(self._selected_item.get("size_gb") or 16.0)
            return max(1.0, gb - 2.6 if gb > 4.0 else gb), 0.0, str(self._selected_item.get("short_name", ""))
        return 16.0, 0.0, ""

    def _refresh_deploy_telemetry(self) -> None:
        if not self.is_mounted:
            return
        try:
            cap_input = self.query_one("#cap-input", Input)
        except Exception:
            return
        cfg = self.engine.load_config()
        cap = _parse_pos_float(cap_input.value, cfg.default_max_hourly_usd)
        zonal = self.query_one("#chk-zonal", Checkbox).value
        auth_val = str(self.query_one("#auth-select", Select).value)
        is_sidecar = auth_val == AuthMode.SIDECAR.value

        preset = self.engine.get_preset(self._selected_gpu)
        est = self.engine.estimate_cost(self._selected_gpu, max_instances=1, zonal_redundancy=zonal)
        if is_sidecar:
            est = apply_sidecar_overhead(est)

        weight_gb, mm_gb, hint = self._current_weight_and_mmproj()
        pred = predict_performance(
            self._selected_gpu,
            weight_gb=weight_gb,
            mmproj_gb=mm_gb,
            ctx_size=32768 if preset.vram_gb <= 24 else 65536,
            n_parallel=2,
            model_hint=hint,
        )

        mem_needed = preset.memory_gi + (0.5 if is_sidecar else 0.0)
        over_budget = est.max_total_usd_per_hour > cap + 1e-9
        over_quota = mem_needed > cfg.regional_memory_quota_gi + 1e-9
        selected_model: CatalogModel | None = (
            self._selected_item["model"]
            if (self._selected_item and self._selected_item.get("kind") == "hf")
            else None
        )
        gcp_unconfigured = (not cfg.project_id) or cfg.project_id == "my-gcp-project"
        gated_unauth = bool(selected_model and selected_model.is_gated and not cfg.hf_token_secret_name)
        repo_access = self._repo_access.get(selected_model.repo_id, "") if selected_model else ""
        gated_need_agree = bool(selected_model and selected_model.is_gated and cfg.hf_token_secret_name and repo_access == "need_agree")
        no_single_gguf = bool(selected_model and self._quants_loaded and not self._quants)

        gpu_quota_err = ""
        if self._gpu_quotas and hasattr(self.engine, "check_gpu_quota_for_preset"):
            q_ok, q_reason = self.engine.check_gpu_quota_for_preset(
                self._selected_gpu,
                zonal_redundancy=zonal,
                quotas=self._gpu_quotas,
            )
            if not q_ok:
                gpu_quota_err = q_reason

        blocked = ""
        quota_action_target = ""
        if over_budget:
            blocked = f"超出小时上限 (${est.max_total_usd_per_hour:.2f}/h > ${cap:.2f}/h)"
        elif over_quota:
            blocked = f"超出区域内存配额 ({mem_needed:.1f} GiB > {cfg.regional_memory_quota_gi} GiB)"
            quota_action_target = "memory"
        elif gpu_quota_err:
            blocked = gpu_quota_err
            quota_action_target = self._selected_gpu
        elif no_single_gguf:
            blocked = "该仓库无单文件标准 GGUF（仅含多分片超大权重 / draft 辅助头 / imatrix / patch / 定制 fork 量化，请换标准单文件仓库）"
        elif pred.vram_fit == "oom":
            blocked = f"显存不足 OOM（预估 {pred.vram_total_gib:.1f} GiB > {pred.vram_capacity_gib:.0f} GiB，请换更低量化或更大显存 GPU）"
        self._deploy_blocked_reason = blocked
        self._quota_action_target = quota_action_target

        card = self.query_one("#telemetry-card", Static)
        card.set_class(bool(blocked) or pred.vram_fit == "oom", "over-budget")
        deploy_btn = self.query_one("#btn-deploy", Button)
        dry_btn = self.query_one("#btn-dry-run", Button)
        quota_clickable = bool(quota_action_target) and not gcp_unconfigured
        deploy_btn.disabled = self._deploy_in_progress or (bool(blocked) and not quota_clickable) or (self._selected_item is None)
        dry_btn.disabled = self._deploy_in_progress or bool(blocked) or (self._selected_item is None)
        if self._deploy_in_progress:
            deploy_btn.label = "⏳ 构建部署中..."
            deploy_btn.variant = "default"
        elif gcp_unconfigured:
            deploy_btn.label = "配置 GCP 鉴权"
            deploy_btn.variant = "warning"
        elif quota_action_target == "memory":
            deploy_btn.label = "申请内存配额"
            deploy_btn.variant = "warning"
        elif quota_action_target:
            deploy_btn.label = "申请该卡配额"
            deploy_btn.variant = "warning"
        elif gated_unauth:
            deploy_btn.label = "配置 HF 登录"
            deploy_btn.variant = "warning"
        elif gated_need_agree:
            deploy_btn.label = "去网页同意协议"
            deploy_btn.variant = "warning"
        else:
            deploy_btn.label = "构建并部署"
            deploy_btn.variant = "success"

        budget_line = (
            f"[bold red]✕ {blocked}[/bold red]"
            if blocked
            else f"[bold green]✓ ${est.max_total_usd_per_hour:.2f}/h <= ${cap:.2f}/h (余量 ${cap - est.max_total_usd_per_hour:.2f}/h)[/bold green]"
        )
        vram_style = "green" if pred.vram_fit == "comfortable" else ("yellow" if pred.vram_fit == "tight" else "bold red")
        vram_tag = "充裕" if pred.vram_fit == "comfortable" else ("偏紧" if pred.vram_fit == "tight" else "OOM!")
        ar_monthly = max(0.0, weight_gb + mm_gb + 2.5 - 0.5) * 0.10

        card_lines = [
            f"[bold]预算守卫[/bold]  {budget_line}",
            f"[bold]生成速度[/bold]  [bold cyan]{pred.decode_tok_s_low:.0f}–{pred.decode_tok_s_high:.0f} tok/s[/bold cyan]  ·  Prefill ~{pred.prefill_tok_s_low:.0f}–{pred.prefill_tok_s_high:.0f}",
            f"[bold]显存预测[/bold]  [{vram_style}]{pred.vram_total_gib:.1f}/{pred.vram_capacity_gib:.0f} GiB [{_vram_bar(pred.vram_ratio)}] {vram_tag}[/{vram_style}]",
            f"[bold]冷启加载[/bold]  ~{pred.cold_load_sec:.0f}s (唤醒 ~{pred.auto_wake_sec_low:.0f}–{pred.auto_wake_sec_high:.0f}s)  ·  AR ~${ar_monthly:.2f}/月",
        ]
        if gcp_unconfigured:
            card_lines.append("[bold]云端鉴权[/bold]  [yellow]! 尚未绑定 GCP 项目 · 按 c 打开 Google 鉴权引导或运行 crgpu setup[/yellow]")
        if selected_model and selected_model.is_gated:
            if not cfg.hf_token_secret_name:
                card_lines.append("[bold]模型授权[/bold]  [yellow]🔒 Gated 仓库 · 先点「HF登录」或运行 crgpu hf-login[/yellow]")
            elif repo_access == "need_agree":
                who = f"@{cfg.hf_username}" if cfg.hf_username else "当前账号"
                card_lines.append(f"[bold]模型授权[/bold]  [bold yellow]🔒 {escape_markup(who)} 尚未同意协议 (403) · 点「去网页同意协议」[/bold yellow]")
            elif repo_access == "ok":
                who = f"@{cfg.hf_username}" if cfg.hf_username else cfg.hf_token_secret_name
                card_lines.append(f"[bold]模型授权[/bold]  [bold green]🔓 已获授权 ({escape_markup(who)} · 已实测可下载)[/bold green]")
            elif repo_access == "checking":
                card_lines.append("[bold]模型授权[/bold]  [dim]⏳ 正在预检该 Gated 仓库的协议与下载权限...[/dim]")
            else:
                who = f"@{cfg.hf_username}" if cfg.hf_username else cfg.hf_token_secret_name
                card_lines.append(f"[bold]模型授权[/bold]  [green]🔓 已配 HF ({escape_markup(who)}) · 请确认已在网页点 Agree[/green]")

        card.update("\n".join(card_lines))

    @on(Button.Pressed, "#btn-dry-run")
    def _on_dry_run_btn(self) -> None:
        self._trigger_deploy(dry_run=True)

    @on(Button.Pressed, "#btn-deploy")
    def _on_deploy_btn(self) -> None:
        self._trigger_deploy(dry_run=False)

    def _trigger_deploy(self, *, dry_run: bool) -> None:
        if self._deploy_in_progress:
            self.notify("已有构建/部署任务正在后台执行，请查看下方日志。", severity="warning")
            self._log("[yellow]⏳ 已有构建/部署任务正在运行中，已忽略重复点击。[/yellow]")
            return
        if self._selected_item is None:
            self.notify("请先在左侧选定一个模型或镜像。", severity="warning")
            self._log("[yellow]请先在左侧选定一个模型或镜像。[/yellow]")
            return
        if self._deploy_blocked_reason:
            if not dry_run and self._quota_action_target:
                self.action_open_quota_modal(target=self._quota_action_target, reason=self._deploy_blocked_reason)
                return
            self.notify(f"已拦截: {self._deploy_blocked_reason}", severity="error")
            self._log(f"[red]✕ 已拦截: {escape_markup(self._deploy_blocked_reason)}[/red]")
            return
        cfg = self.engine.load_config()
        if not dry_run and (not cfg.project_id or cfg.project_id == "my-gcp-project"):
            self.notify("尚未绑定 Google Cloud 项目，请先完成 GCP 鉴权引导。", severity="warning", timeout=4)
            self.action_open_gcp_setup()
            return
        if (
            not dry_run
            and self._selected_item.get("kind") == "hf"
            and self._selected_item["model"].is_gated
        ):
            m_sel: CatalogModel = self._selected_item["model"]
            if not cfg.hf_token_secret_name:
                self.notify("该模型需要 HuggingFace 登录权限，请先配置 Read Token。", severity="warning", timeout=4)
                self.action_open_hf_login()
                return
            if self._repo_access.get(m_sel.repo_id) == "need_agree" and self._selected_quant is not None:
                self._open_gated_agree_modal(m_sel.repo_id, self._selected_quant.path)
                return
        name = _sanitize_name(self.query_one("#name-input", Input).value or "gpu-model")
        cap = _parse_pos_float(self.query_one("#cap-input", Input).value, cfg.default_max_hourly_usd)
        zonal = self.query_one("#chk-zonal", Checkbox).value
        clean_gcs = self.query_one("#chk-clean-gcs", Checkbox).value
        use_mmproj = self.query_one("#chk-mmproj", Checkbox).value and bool(self._mmprojs)
        auth_mode = AuthMode(str(self.query_one("#auth-select", Select).value))
        reasoning = str(self.query_one("#reason-select", Select).value)

        build_req: BuildRequest | None = None
        if self._selected_item["kind"] == "hf":
            if self._selected_quant is None:
                self.notify("量化文件仍在解析中，请稍候 1 秒后再点。", severity="warning")
                self._log("[yellow]请等待量化文件列表加载完成。[/yellow]")
                return
            m: CatalogModel = self._selected_item["model"]
            tag = _sanitize_name(self._selected_quant.quant_label)
            mm_file = self._mmprojs[0].path if use_mmproj else None
            build_req = BuildRequest(
                name=name,
                hf_repo=m.repo_id,
                gguf_file=self._selected_quant.path,
                mmproj_file=mm_file,
                tag=tag,
                cleanup_gcs=clean_gcs,
                dry_run=dry_run,
            )
            image_uri = f"{name}:{tag}"
            mmproj_path = "/models/mmproj.gguf" if mm_file else ""
            model_path = "/models/model.gguf"
        else:
            image_uri = str(self._selected_item["image"])
            mmproj_path = ""
            model_path = ""

        preset = self.engine.get_preset(self._selected_gpu)
        est = self.engine.estimate_cost(self._selected_gpu, max_instances=1, zonal_redundancy=zonal)
        if auth_mode == AuthMode.SIDECAR:
            est = apply_sidecar_overhead(est)

        deploy_req = DeployRequest(
            name=name,
            image=image_uri,
            preset_id=self._selected_gpu,
            budget=HourlyBudgetPolicy(max_hourly_usd=cap, auto_sleep_minutes=30, disable_zonal_redundancy=not zonal),
            runner=RunnerType.LLAMA_CPP,
            auth_mode=auth_mode,
            model_alias=name,
            model_path=model_path,
            mmproj_path=mmproj_path,
            ctx_size=32768 if preset.vram_gb <= 24 else 65536,
            reasoning_effort=reasoning,
            run_hooks=True,
            register_new_api=(cfg.gateway_type == "new-api" and bool(cfg.new_api_url)),
            dry_run=dry_run,
        )

        if dry_run:
            self._start_deploy_job(build_req, deploy_req)
            return

        source_desc = (
            f"{build_req.hf_repo}\n  文件: {build_req.gguf_file}"
            + (f" + {build_req.mmproj_file}" if build_req.mmproj_file else "")
            if build_req is not None
            else image_uri
        )
        summary = (
            f"[bold cyan]服务名称[/bold cyan]: {escape_markup(name)}\n"
            f"[bold cyan]模型来源[/bold cyan]: {escape_markup(source_desc)}\n"
            f"[bold cyan]GPU 卡型[/bold cyan]: {preset.id} ({preset.vram_gb}GB VRAM · {preset.cpu}C {preset.memory_gi}GiB)\n"
            f"[bold cyan]计费上限[/bold cyan]: [bold green]${est.max_total_usd_per_hour:.2f}/h <= ${cap:.2f}/h[/bold green] (自动休眠 30m)\n"
            f"[bold cyan]鉴权模式[/bold cyan]: {auth_mode.value}  ·  思考档位: {reasoning or '默认'}\n\n"
            "[dim]确认后将提交云端 Cloud Build + Cloud Run 部署，下方日志区实时显示耗时与进度。[/dim]"
        )

        def _on_confirmed(confirmed: bool | None) -> None:
            if confirmed:
                self._start_deploy_job(build_req, deploy_req)
            else:
                self._log("[dim]已取消本次构建与部署。[/dim]")

        self.push_screen(ConfirmDeployScreen(summary), _on_confirmed)

    def _start_deploy_job(self, build_req: BuildRequest | None, deploy_req: DeployRequest) -> None:
        self._deploy_in_progress = True
        self._refresh_deploy_telemetry()
        tag = "DRY-RUN" if deploy_req.dry_run else "云端构建部署"
        self.notify(f"已启动 [{tag}]: {deploy_req.name} ({deploy_req.preset_id})", timeout=4)
        self._switch_to_tab_safe("tab-services")
        self._bg_execute_deploy(build_req, deploy_req)

    def _finish_deploy_job(self) -> None:
        self._deploy_in_progress = False
        self._refresh_deploy_telemetry()
        self._reload_services_table(refresh_live=False)

    @work(thread=True)
    def _bg_execute_deploy(self, build_req: BuildRequest | None, deploy_req: DeployRequest) -> None:
        tag = "DRY-RUN" if deploy_req.dry_run else "LIVE"
        started = time.monotonic()
        stop_hb = threading.Event()
        stage = ["初始化"]

        def _heartbeat() -> None:
            while not stop_hb.wait(15.0):
                elapsed = int(time.monotonic() - started)
                mins, secs = divmod(elapsed, 60)
                self.call_from_thread(
                    self._log,
                    f"[dim]⏱ [{mins:02d}:{secs:02d}] 仍在执行「{escape_markup(stage[0])}」({escape_markup(deploy_req.name)})...[/dim]",
                )

        hb_thread = threading.Thread(target=_heartbeat, daemon=True)
        if not deploy_req.dry_run:
            hb_thread.start()

        self.call_from_thread(self._log, f"[cyan]🚀 [{tag}] 开始处理 {escape_markup(deploy_req.name)} ({deploy_req.preset_id})...[/cyan]")
        try:
            if not deploy_req.dry_run and hasattr(self.engine, "check_gpu_quota_for_preset"):
                q_ok, q_reason = self.engine.check_gpu_quota_for_preset(
                    deploy_req.preset_id,
                    zonal_redundancy=not deploy_req.budget.disable_zonal_redundancy,
                    quotas=self._gpu_quotas,
                )
                if not q_ok:
                    raise CrGpuError(q_reason)
            if build_req is not None:
                stage[0] = "Cloud Build Zstd 构建（首次通常 3-12 分钟）"
                b_res = self.engine.build_image(
                    build_req,
                    on_progress=lambda m: self.call_from_thread(self._log, f"[dim]▸ {escape_markup(m)}[/dim]"),
                )
                self.call_from_thread(
                    self._log,
                    f"[green]✓ Build ({b_res.status}): {escape_markup(b_res.image_uri)}"
                    + (f" · {b_res.duration_seconds:.0f}s" if b_res.duration_seconds else "")
                    + "[/green]",
                )
                if b_res.status not in {"SUCCESS", "DRY_RUN"}:
                    if b_res.log_url:
                        self.call_from_thread(self._log, f"[red]✗ Build 失败 ({b_res.status}) · 日志: {escape_markup(b_res.log_url)}[/red]")
                    self.call_from_thread(self.notify, f"Cloud Build 失败 ({b_res.status})", severity="error")
                    return
                deploy_req.image = b_res.image_uri
            stage[0] = "Cloud Run GPU 部署与上线"
            d_res = self.engine.deploy(
                deploy_req,
                on_progress=lambda m: self.call_from_thread(self._log, f"[dim]▸ {escape_markup(m)}[/dim]"),
            )
            if deploy_req.dry_run:
                self.call_from_thread(self._log, f"[yellow]✓ Dry-Run 校验通过 (${d_res.cost.max_total_usd_per_hour:.2f}/h <= ${deploy_req.budget.max_hourly_usd:.2f}/h)，已生成脱敏 YAML。[/yellow]")
                self.call_from_thread(self.notify, f"Dry-Run 校验通过: {deploy_req.name}", timeout=4)
            else:
                total_s = int(time.monotonic() - started)
                self.call_from_thread(self._log, f"[bold green]✓ 部署上线 ({total_s}s): {escape_markup(d_res.record.url)}[/bold green]")
                self.call_from_thread(self._log_usage_examples, d_res.record)
                self.call_from_thread(self.notify, f"部署成功: {deploy_req.name}", timeout=6)
        except Exception as exc:
            err = redact_text(str(exc))
            self.call_from_thread(self._log, f"[red]✗ 部署失败: {escape_markup(err)}[/red]")
            self.call_from_thread(self.notify, f"部署失败: {err[:80]}", severity="error", timeout=6)
        finally:
            stop_hb.set()
            self.call_from_thread(self._finish_deploy_job)

    # -----------------------------------------------------------------------
    # Tab 3: Budget & Performance Comparison Matrix
    # -----------------------------------------------------------------------

    @on(Select.Changed, "#matrix-model-select")
    @on(Input.Changed, "#matrix-cap-input")
    @on(Checkbox.Changed, "#matrix-zonal")
    def _on_matrix_controls_changed(self) -> None:
        self._refresh_matrix()

    def _refresh_matrix(self) -> None:
        cfg = self.engine.load_config()
        idx_val = self.query_one("#matrix-model-select", Select).value
        idx = int(idx_val) if isinstance(idx_val, int) else 3
        _, (weight_gb, mm_gb, ctx, hint) = _MATRIX_SCENARIOS[idx]
        cap = _parse_pos_float(self.query_one("#matrix-cap-input", Input).value, cfg.default_max_hourly_usd)
        zonal = self.query_one("#matrix-zonal", Checkbox).value

        tbl = self.query_one("#matrix-table", DataTable)
        tbl.clear()
        for preset in self.engine.list_presets():
            est = self.engine.estimate_cost(preset.id, max_instances=1, zonal_redundancy=zonal)
            pred: PerformancePrediction = predict_performance(
                preset.id,
                weight_gb=weight_gb,
                mmproj_gb=mm_gb,
                ctx_size=ctx,
                n_parallel=2,
                model_hint=hint,
            )
            budget_str = "✓ 预算内" if est.max_total_usd_per_hour <= cap + 1e-9 else f"✕ 超 +${est.max_total_usd_per_hour - cap:.2f}"
            if preset.memory_gi > cfg.regional_memory_quota_gi:
                budget_str += " (超配额)"
            fit_icon = {"comfortable": "✓", "tight": "!", "oom": "✕OOM"}[pred.vram_fit]
            tbl.add_row(
                preset.id,
                f"{preset.vram_gb}GB / {preset.cpu}C {preset.memory_gi}G",
                f"${est.max_total_usd_per_hour:.2f}/h (¥{est.max_total_usd_per_hour * USD_TO_CNY:.1f})",
                budget_str,
                f"{fit_icon} {pred.vram_total_gib:.1f}/{pred.vram_capacity_gib:.0f}G",
                f"{pred.decode_tok_s_low:.0f}–{pred.decode_tok_s_high:.0f} tok/s",
                f"{pred.prefill_tok_s_low:.0f}–{pred.prefill_tok_s_high:.0f} tok/s",
                f"~{pred.cold_load_sec:.0f}s (唤醒 ~{pred.auto_wake_sec_low:.0f}s)",
            )
        self.query_one("#matrix-notes", Static).update(
            "[bold cyan]▸ 校准模型说明 (us-central1 实机基准 · 误差 ±15%)[/bold cyan]\n"
            "  • [bold]显存带宽模型[/bold]: L4 (300 GB/s · 有效 ~230 GB/s) · 0.5x RTX Pro 6000 (~799 GB/s · 有效 ~735 GB/s) · 1x RTX Pro 6000 (1,597 GB/s · 有效 ~1,410 GB/s)\n"
            "  • [bold]实机锚点验证[/bold]: Gemma-3-4B Q6_K -> 实测 168.4 tok/s & 5.2s 冷启 | Qwen3.8-27B Q6_K_XL -> 实测 29.4 tok/s、2,027 tok/s 12K prefill、26.7s 冷启、28.0 GiB 显存\n"
            "  • [bold]MoE 架构识别[/bold]: 自动识别如 30B-A3B 等稀疏模型——显存需装载全部权重，吐字速度按活跃专家参数量加速估算\n"
            "  • [bold]命令行直查[/bold]: 也可在脚本中运行 [dim]crgpu predict --size-gb 24.8 --mmproj-gb 0.93 --ctx-size 65536 --max-hourly 2.0 --json[/dim]"
        )
