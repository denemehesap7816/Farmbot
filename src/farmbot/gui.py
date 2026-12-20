from __future__ import annotations

import ctypes
from dataclasses import replace
from datetime import datetime
import logging
import math
from queue import Empty, SimpleQueue
import shutil
import sys
import threading
import time
import tkinter as tk
from uuid import uuid4
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Literal

import cv2
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

from farmbot.calibration import CAMERA_CHECKLIST, default_alfa2_profile, resolve_roi
from farmbot.config import AppConfig, CombatConfig, PatrolConfig, SafetyConfig, TargetRule
from farmbot.runner import BotRunner
from farmbot.safety import _default_key_state_raw, canonical_key_name, vk_code_for_key
from farmbot.state_machine import BotState
from farmbot.storage import FarmbotStorage
from farmbot.vision.device import HardwareCompatibilityManager, REPO_ROOT, resolve_model_path
from farmbot.vision.overlay import render_overlay, save_overlay_png
from farmbot.window import Alfa2Window, WindowGeometry, monitor_name

try:
    from PIL import Image, ImageTk

    _PIL_TK = True
except Exception:
    Image = None  # type: ignore[assignment]
    ImageTk = None  # type: ignore[assignment]
    _PIL_TK = False

logger = logging.getLogger("farmbot.gui")

_BG_DARK = "#171a21"
_BG_PANEL = "#1f242e"
_BG_INPUT = "#29303d"
_FG_TEXT = "#eef1f6"
_FG_MUTED = "#a3aec2"
_ACCENT_BLUE = "#3b82f6"
_ACCENT_GREEN = "#22c55e"
_ACCENT_AMBER = "#d97706"
_ACCENT_RED = "#dc2626"

_GEOMETRIC_PATTERNS = ("zigzag", "sector_sweep", "spiral", "diamond", "random_roam")
_ALL_ROUTE_PATTERNS = ("free_roam", "auto_cycle", "saved", *_GEOMETRIC_PATTERNS)

_STATE_LABELS: dict[str, str] = {
    BotState.IDLE.value: "Beklemede",
    BotState.TEST_MODE.value: "Test Modu",
    BotState.SEARCH_CAMERA.value: "Kamera Taraması",
    BotState.SEARCH_PATROL.value: "Devriye",
    BotState.APPROACH_SELECT.value: "Hedefe Yaklaşma",
    "approach_target": "Hedefe Yaklaşma",
    BotState.VERIFY_TARGET.value: "Hedef Doğrulama",
    BotState.ATTACKING.value: "Saldırı",
    BotState.LOOTING.value: "Toplama",
    BotState.RECOVER_TARGET_LOST.value: "Hedef Kaybı Kurtarma",
    BotState.RECOVER_STUCK.value: "Takılma Kurtarma",
    BotState.PAUSED_SAFETY.value: "GÜVENLİK DURAKLATMASI",
    BotState.EMERGENCY_STOP.value: "ACİL DURDURMA",
}

_SAFETY_REASONS = {
    "captcha",
    "death",
    "disconnect",
    "freeze",
    "critical_hp",
    "mouse_takeover",
    "focus_lost",
    "minimized",
    "anomaly_losses",
    "potion_depleted",
    "gm_alert",
    "whisper_alert",
    "capture_lost",
    "analysis_lost",
    "runner_errors",
}
_SAFETY_LABELS = {
    "captcha": "CAPTCHA",
    "death": "ÖLÜM",
    "disconnect": "BAĞLANTI KOPTU",
    "freeze": "EKRAN DONDU",
    "critical_hp": "KRİTİK HP",
    "mouse_takeover": "FARE HAREKETİ",
    "focus_lost": "PENCERE ODAĞI KAYBOLDU",
    "minimized": "PENCERE KÜÇÜLTÜLDÜ",
    "pause_toggle": "MANUEL DURAKLATMA",
    "anomaly_losses": "ARDAŞIK HEDEF KAYBI",
    "potion_depleted": "İKSİR TÜKENDİ",
    "gm_alert": "GM MESAJI",
    "whisper_alert": "FISILTI ALGILANDI",
    "capture_lost": "GÖRÜNTÜ KAYBOLDU",
    "analysis_lost": "GÖRÜNTÜ ANALİZİ GECİKİYOR",
    "runner_errors": "ÇALIŞTIRICI HATASI",
    "inventory_full": "ENVANTER DOLU",
    "GUI_STOP": "ARAYÜZ ACİL DURDURMA",
}

_PREVIEW_W = 640
_PREVIEW_H = 344
_CAL_W = 768
_CAL_H = 413


def _resolve_toplevel_hwnd(widget: tk.Misc) -> int:
    """Resolve the native Win32 top-level HWND for a Tk window."""
    widget.update_idletasks()
    wid = int(widget.winfo_id())
    if sys.platform != "win32":
        return wid
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        parent = int(user32.GetParent(wid) or 0)
        return parent if parent else wid
    except Exception:
        return wid


def _parse_int(raw: str, label: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{label} boş olamaz.")
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"{label} geçerli bir tam sayı olmalı: {raw!r}") from exc
    if min_val is not None and val < min_val:
        raise ValueError(f"{label} en az {min_val} olmalıdır.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{label} en fazla {max_val} olmalıdır.")
    return val


def _parse_float(
    raw: str,
    label: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    text = str(raw).strip().replace(",", ".")
    if not text:
        raise ValueError(f"{label} boş olamaz.")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} geçerli bir sayı olmalı: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{label} sonlu bir sayı olmalıdır: {raw!r}")
    if min_val is not None:
        if strict_min and not (val > min_val):
            raise ValueError(f"{label} {min_val} değerinden büyük olmalıdır.")
        if not strict_min and val < min_val:
            raise ValueError(f"{label} en az {min_val} olmalıdır.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{label} en fazla {max_val} olmalıdır.")
    return val


def _validate_key_expr(
    raw: str,
    label: str,
    *,
    allow_empty: bool = False,
    allow_combo: bool = False,
) -> str:
    text = str(raw).strip()
    if not text:
        if allow_empty:
            return ""
        raise ValueError(f"{label} boş olamaz.")
    if allow_combo and "+" in text:
        parts = [p.strip() for p in text.split("+")]
        if any(not p for p in parts):
            raise ValueError(f"{label} geçersiz tuş kombinasyonu: {raw!r}")
        for part in parts:
            try:
                vk_code_for_key(part)
            except ValueError as exc:
                raise ValueError(f"{label} desteklenmeyen tuş içeriyor: {part!r}") from exc
        return "+".join(p.lower() for p in parts)
    try:
        vk_code_for_key(text)
    except ValueError as exc:
        raise ValueError(f"{label} desteklenmeyen tuş: {raw!r}") from exc
    return text


def _validate_key_list(raw: str, label: str) -> list[str]:
    tokens = [k.strip() for k in str(raw).split(",") if k.strip()]
    for tok in tokens:
        try:
            vk_code_for_key(tok)
        except ValueError as exc:
            raise ValueError(f"{label} desteklenmeyen tuş içeriyor: {tok!r}") from exc
    return tokens


def _format_state_label(state_value: str) -> str:
    return _STATE_LABELS.get(state_value, state_value)


def _format_duration_hours(started_at: str | None, ended_at: str | None) -> float:
    if not started_at or not ended_at:
        return 0.0
    try:
        t0 = datetime.fromisoformat(started_at)
        t1 = datetime.fromisoformat(ended_at)
    except ValueError:
        return 0.0
    return max(0.0, (t1 - t0).total_seconds() / 3600.0)


class FarmbotGUI:
    """Dark-themed always-on-top control panel excluded from single-monitor capture."""

    def __init__(
        self,
        storage: FarmbotStorage,
        start_mode: Literal["idle", "test", "calibrate"] = "idle",
    ) -> None:
        self.storage = storage
        self.config: AppConfig = storage.load_config()
        self.start_mode: Literal["idle", "test", "calibrate"] = start_mode
        self.base_profile = default_alfa2_profile()
        self.machine = storage.load_machine_settings()
        self._results = SimpleQueue()
        self._checking_hardware = False
        self._capturing_calibration = False
        self._latest_geometry: WindowGeometry | None = None
        self._last_displayed_geometry: WindowGeometry | None = None
        self._calibration_dirty = True
        self.window = Alfa2Window(title_substring=self.config.window_title)

        self._runner: BotRunner | None = None
        self._runner_lock = threading.Lock()
        self._start_thread: threading.Thread | None = None
        self._starting = False
        self._run_shortcut_down = False
        self._start_generation = 0
        self._dirty_config = False

        self._payload_lock = threading.Lock()
        self._latest_payload: dict[str, Any] | None = None
        self._latest_overlay: np.ndarray | None = None
        self._latest_raw_frame: np.ndarray | None = None
        self._latest_coords: tuple[int, int] | None = None
        self._preview_photo: Any = None
        self._cal_photo: Any = None
        self._closed = False
        self._compact = False
        self._after_id: str | None = None
        self._seen_safety_entries: list[str] = []
        self._last_error_logged: str | None = None
        self._last_device_warning_logged: str | None = None

        # Route WASD live recorder + 2D canvas state
        self._route_recording = False
        self._route_rec_stop = threading.Event()
        self._route_rec_thread: threading.Thread | None = None
        self._route_rec_lock = threading.Lock()
        self._route_rec_queue: list[tuple[int, int]] = []
        self._route_rec_last_coord: tuple[int, int] | None = None
        self._route_rec_error: str | None = None
        self._route_canvas_bounds: tuple[float, float, float, float] = (300.0, 150.0, 700.0, 550.0)

        # Calibration drag editor state
        self._cal_frame_bgr: np.ndarray | None = None
        self._cal_scale_x: float = 1.0
        self._cal_scale_y: float = 1.0
        self._cal_frame_w: int = self.base_profile.ref_w
        self._cal_frame_h: int = self.base_profile.ref_h
        self._drag_start: tuple[int, int] | None = None
        self._drag_rect_id: int | None = None
        self._pending_roi_rect: tuple[int, int, int, int] | None = None

        self.root = tk.Tk()
        self.root.title("Alfa2 Farmbot")
        self.root.configure(bg=_BG_DARK)
        self.root.attributes("-topmost", True)
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{min(960, screen_w - 40)}x{min(720, screen_h - 75)}")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.report_callback_exception = self._handle_callback_exception

        self.farm_mode_var = tk.StringVar(value=self.config.farm_mode)
        self.cape_enabled_var = tk.BooleanVar(value=self.config.combat.cape_enabled)
        self._configure_styles()
        self._build_header_and_compact_strip()
        self._build_notebook()
        self._build_status_bar()
        self._apply_capture_exclusion(self.root)

        self._sync_farm_mode_ui()
        self._refresh_rules_tree()
        self._refresh_routes_list()
        self._load_calibration_roi_list()
        self._refresh_sessions_view()

        if not _PIL_TK:
            self._show_pil_warning(self.preview_canvas)
            self._show_pil_warning(self.cal_canvas)

        if self.storage.last_config_warning:
            self._append_event_log(f"[AYAR UYARISI] {self.storage.last_config_warning}")
            self.status_var.set(f"Ayar uyarısı: {self.storage.last_config_warning}")

        if start_mode == "calibrate":
            self.notebook.select(self.tab_calibration)
        elif start_mode == "test":
            self.notebook.select(self.tab_control)
            self.root.after(200, self._start_test_mode)

        if start_mode != "test" and not self.machine.get("calibration"):
            self.root.after(250, self._first_calibration)
        self._after_id = self.root.after(100, self._poll_updates)

    def _handle_callback_exception(self, exc_type: Any, exc_value: Any, exc_tb: Any) -> None:
        logger.error("Unhandled Tk callback exception", exc_info=(exc_type, exc_value, exc_tb))
        msg = f"{getattr(exc_type, '__name__', 'Error')}: {exc_value}"
        try:
            self.status_var.set(f"Arayüz hatası: {msg}")
            self._append_event_log(f"[GUI HATASI] {msg}")
        except Exception:
            pass

    def _show_pil_warning(self, canvas: tk.Canvas) -> None:
        canvas.delete("pil_warning")
        canvas.create_text(
            16,
            16,
            anchor="nw",
            text="Uyarı: Pillow/ImageTk yüklü değil — görüntü önizlemesi devre dışı.",
            fill="#fbbf24",
            font=("Segoe UI", 10, "bold"),
            tags="pil_warning",
        )

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=_BG_DARK, foreground=_FG_TEXT, fieldbackground=_BG_INPUT)
        style.configure("TFrame", background=_BG_DARK)
        style.configure("Panel.TFrame", background=_BG_PANEL)
        style.configure("TLabel", background=_BG_DARK, foreground=_FG_TEXT)
        style.configure("Muted.TLabel", background=_BG_DARK, foreground=_FG_MUTED)
        style.configure("Panel.TLabel", background=_BG_PANEL, foreground=_FG_TEXT)
        style.configure("Section.TLabel", background=_BG_DARK, foreground=_ACCENT_BLUE, font=("Segoe UI", 9, "bold"))
        style.configure("TCheckbutton", background=_BG_DARK, foreground=_FG_TEXT)
        style.configure("TButton", background="#2d3545", foreground=_FG_TEXT, padding=(8, 4))
        style.map("TButton", background=[("active", "#3b465c")])
        style.configure("Start.TButton", background="#15803d", foreground="#ffffff")
        style.configure("Danger.TButton", background=_ACCENT_RED, foreground="#ffffff")
        style.configure("TNotebook", background=_BG_DARK, borderwidth=0)
        style.configure("TNotebook.Tab", background=_BG_PANEL, foreground=_FG_MUTED, padding=(10, 5))
        style.map("TNotebook.Tab", background=[("selected", "#2e3646")], foreground=[("selected", _FG_TEXT)])
        style.configure(
            "Treeview",
            background=_BG_INPUT,
            foreground=_FG_TEXT,
            fieldbackground=_BG_INPUT,
            rowheight=24,
        )
        style.configure("Treeview.Heading", background=_BG_PANEL, foreground=_FG_TEXT)

    def _apply_capture_exclusion(self, widget: tk.Misc) -> bool:
        try:
            hwnd = _resolve_toplevel_hwnd(widget)
            return Alfa2Window.set_exclude_from_capture(hwnd)
        except Exception:
            return False

    def _build_header_and_compact_strip(self) -> None:
        self.alert_var = tk.StringVar(value="")
        self.alert_banner = tk.Label(
            self.root,
            textvariable=self.alert_var,
            bg=_ACCENT_RED,
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            pady=4,
        )

        self.compact_frame = tk.Frame(self.root, bg=_BG_PANEL, padx=6, pady=4)
        self.compact_state_var = tk.StringVar(value="Beklemede | FPS 0.0")
        tk.Label(
            self.compact_frame,
            textvariable=self.compact_state_var,
            bg=_BG_PANEL,
            fg=_FG_TEXT,
            font=("Segoe UI", 9, "bold"),
        ).pack(fill="x", anchor="w")
        btn_row = tk.Frame(self.compact_frame, bg=_BG_PANEL)
        btn_row.pack(fill="x", pady=(3, 0))
        tk.Button(
            btn_row,
            text="Duraklat / Devam (F8)",
            bg="#374151",
            fg="#ffffff",
            relief="flat",
            command=self._pause_toggle,
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            btn_row,
            text="Acil Durdur (F9)",
            bg=_ACCENT_RED,
            fg="#ffffff",
            relief="flat",
            command=self._emergency_stop,
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            btn_row,
            text="Genişlet",
            bg=_ACCENT_BLUE,
            fg="#ffffff",
            relief="flat",
            command=self._expand_panel,
        ).pack(side="right")

    def _build_notebook(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=6, pady=(6, 2))

        self.tab_control = ttk.Frame(self.notebook)
        self.tab_rules = ttk.Frame(self.notebook)
        self.tab_combat = ttk.Frame(self.notebook)
        self.tab_routes = ttk.Frame(self.notebook)
        self.tab_calibration = ttk.Frame(self.notebook)
        self.tab_sessions = ttk.Frame(self.notebook)
        self.tab_hardware = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_control, text="Kontrol & Test Modu")
        self.notebook.add(self.tab_rules, text="Hedef Kuralları")
        self.notebook.add(self.tab_combat, text="Savaş & Arama")
        self.notebook.add(self.tab_routes, text="Devriye Rotaları")
        self.notebook.add(self.tab_calibration, text="Kalibrasyon")
        self.notebook.add(self.tab_sessions, text="Oturum Geçmişi")

        self.notebook.add(self.tab_hardware, text="Donanım")

        self._build_control_tab()
        self._build_rules_tab()
        self._build_combat_tab()
        self._build_routes_tab()
        self._build_calibration_tab()
        self._build_sessions_tab()
        self._build_hardware_tab()

    def _build_status_bar(self) -> None:
        self.status_var = tk.StringVar(value="Hazır")
        self.status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            style="Muted.TLabel",
            padding=(8, 2),
        )
        self.status_bar.pack(fill="x", side="bottom")

    def _build_farm_mode_bar(self, parent: ttk.Frame) -> ttk.Frame:
        bar = ttk.Frame(parent, style="Panel.TFrame", padding=(8, 4))
        ttk.Label(bar, text="Farm Modu:", style="Panel.TLabel", font=("Segoe UI", 9, "bold")).pack(
            side="left", padx=(0, 8)
        )
        ttk.Radiobutton(
            bar,
            text="Metin Farmı",
            value="metin",
            variable=self.farm_mode_var,
            command=self._on_farm_mode_change,
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            bar,
            text="Canavar Farmı",
            value="monster",
            variable=self.farm_mode_var,
            command=self._on_farm_mode_change,
        ).pack(side="left", padx=(0, 8))
        return bar

    # ── Tab 1: Kontrol & Test Modu ──────────────────────────────────────────
    def _build_control_tab(self) -> None:
        controls = ttk.Frame(self.tab_control)
        controls.pack(fill="x", padx=8, pady=6)

        self.btn_start_test = ttk.Button(
            controls, text="Test Modu Başlat", command=self._start_test_mode
        )
        self.btn_start_test.pack(side="left", padx=3)
        self.btn_start_run = ttk.Button(
            controls, text="Başlat / Durdur (F7)", style="Start.TButton", command=self._toggle_run_mode
        )
        self.btn_start_run.pack(side="left", padx=3)
        self.btn_pause = ttk.Button(
            controls, text="Duraklat / Devam (F8)", command=self._pause_toggle
        )
        self.btn_pause.pack(side="left", padx=3)
        self.btn_stop = ttk.Button(
            controls, text="Acil Durdur (F9)", style="Danger.TButton", command=self._emergency_stop
        )
        self.btn_stop.pack(side="left", padx=3)
        ttk.Button(controls, text="Anlık PNG Kaydet", command=self._save_snapshot).pack(side="right", padx=3)

        mode_bar = self._build_farm_mode_bar(self.tab_control)
        mode_bar.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Checkbutton(
            mode_bar,
            text="Otomatik Pelerin",
            variable=self.cape_enabled_var,
            command=self._on_cape_toggle,
        ).pack(side="right", padx=(8, 0))

        body = ttk.Frame(self.tab_control)
        body.pack(fill="both", expand=True, padx=8, pady=4)

        self.preview_canvas = tk.Canvas(
            body, width=_PREVIEW_W, height=_PREVIEW_H, bg="#0d1016", highlightthickness=1, highlightbackground="#333b4a"
        )
        self.preview_canvas.pack(side="left", fill="both", expand=True)

        stats_frame = ttk.Frame(body, style="Panel.TFrame", padding=10, width=230)
        stats_frame.pack(side="right", fill="y", padx=(8, 0))
        stats_frame.pack_propagate(False)

        self.stat_vars: dict[str, tk.StringVar] = {
            "state": tk.StringVar(value=_format_state_label(BotState.IDLE.value)),
            "reason": tk.StringVar(value="--"),
            "kills": tk.StringVar(value="0"),
            "losses": tk.StringVar(value="0"),
            "stuck": tk.StringVar(value="0"),
            "safety_pauses": tk.StringVar(value="0"),
            "device": tk.StringVar(value="--"),
            "fps": tk.StringVar(value="0.0"),
            "resources": tk.StringVar(value="--"),
            "coords": tk.StringVar(value="--"),
            "hpsp": tk.StringVar(value="-- / --"),
            "action": tk.StringVar(value="--"),
        }
        labels = [
            ("Durum:", "state"),
            ("Neden:", "reason"),
            ("Kırılan:", "kills"),
            ("Kayıp:", "losses"),
            ("Sıkışma:", "stuck"),
            ("Güvenlik Duraklatma:", "safety_pauses"),
            ("VRAM/Cihaz:", "device"),
            ("FPS:", "fps"),
            ("Farmbot CPU / RAM", "resources"),
            ("Koordinat:", "coords"),
            ("HP/SP:", "hpsp"),
            ("Eylem:", "action"),
        ]
        self.state_value_label: ttk.Label | None = None
        self._process_stats = psutil.Process() if psutil is not None else None
        self._next_resource_sample = 0.0
        for label_text, key in labels:
            ttk.Label(stats_frame, text=label_text, style="Panel.TLabel", font=("Segoe UI", 8, "bold")).pack(
                anchor="w", pady=(3, 0)
            )
            val_lbl = ttk.Label(
                stats_frame,
                textvariable=self.stat_vars[key],
                style="Panel.TLabel",
                wraplength=206,
            )
            val_lbl.pack(anchor="w")
            if key == "state":
                self.state_value_label = val_lbl

        log_frame = ttk.Frame(self.tab_control, style="Panel.TFrame", padding=6)
        log_frame.pack(fill="x", padx=8, pady=(2, 6))
        log_hdr = ttk.Frame(log_frame, style="Panel.TFrame")
        log_hdr.pack(fill="x")
        ttk.Label(
            log_hdr,
            text="Güvenlik / Olay Günlüğü",
            style="Panel.TLabel",
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        ttk.Button(log_hdr, text="Temizle", command=self._clear_event_log).pack(side="right")

        log_body = ttk.Frame(log_frame, style="Panel.TFrame")
        log_body.pack(fill="x", pady=(3, 0))
        self.safety_log_text = tk.Text(
            log_body,
            height=4,
            bg="#0f131a",
            fg=_FG_TEXT,
            font=("Consolas", 8),
            state="disabled",
            wrap="word",
            relief="flat",
        )
        log_scroll = ttk.Scrollbar(log_body, orient="vertical", command=self.safety_log_text.yview)
        self.safety_log_text.configure(yscrollcommand=log_scroll.set)
        self.safety_log_text.pack(side="left", fill="x", expand=True)
        log_scroll.pack(side="right", fill="y")

    def _append_event_log(self, message: str) -> None:
        text = str(message).strip()
        if not text:
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {text}\n"
        self.safety_log_text.configure(state="normal")
        self.safety_log_text.insert("end", line)
        line_count = int(self.safety_log_text.index("end-1c").split(".")[0])
        if line_count > 200:
            self.safety_log_text.delete("1.0", f"{line_count - 200}.0")
        self.safety_log_text.see("end")
        self.safety_log_text.configure(state="disabled")

    def _clear_event_log(self) -> None:
        self.safety_log_text.configure(state="normal")
        self.safety_log_text.delete("1.0", "end")
        self.safety_log_text.configure(state="disabled")
        self._seen_safety_entries.clear()

    def _mark_dirty(self) -> None:
        self._dirty_config = True
        if self._runner is None and not self._starting:
            self.status_var.set("Kaydedilmemiş ayar değişiklikleri var.")

    # ── Tab 2: Hedef Kuralları (Metin / Canavar) ────────────────────────────
    def _build_rules_tab(self) -> None:
        mode_bar = self._build_farm_mode_bar(self.tab_rules)
        mode_bar.pack(fill="x", padx=8, pady=(6, 2))
        self.rules_mode_hint_var = tk.StringVar(value="")
        ttk.Label(
            self.tab_rules,
            textvariable=self.rules_mode_hint_var,
            style="Muted.TLabel",
            padding=(10, 0),
        ).pack(fill="x", anchor="w")

        top = ttk.Frame(self.tab_rules)
        top.pack(fill="both", expand=True, padx=8, pady=6)

        cols = ("enabled", "name", "min_lv", "max_lv", "priority")
        self.rules_tree = ttk.Treeview(top, columns=cols, show="headings", selectmode="browse")
        self.rules_tree.heading("enabled", text="Aktif")
        self.rules_tree.heading("name", text="Metin Adı / Kalıp")
        self.rules_tree.heading("min_lv", text="Min Lv")
        self.rules_tree.heading("max_lv", text="Max Lv")
        self.rules_tree.heading("priority", text="Öncelik")
        self.rules_tree.column("enabled", width=60, anchor="center")
        self.rules_tree.column("name", width=280)
        self.rules_tree.column("min_lv", width=70, anchor="center")
        self.rules_tree.column("max_lv", width=70, anchor="center")
        self.rules_tree.column("priority", width=80, anchor="center")
        self.rules_tree.pack(fill="both", expand=True)
        self.rules_tree.bind("<<TreeviewSelect>>", self._on_rule_select)

        editor = ttk.Frame(self.tab_rules)
        editor.pack(fill="x", padx=8, pady=4)
        self.rule_name_var = tk.StringVar(value="Metin")
        self.rule_min_var = tk.StringVar(value="1")
        self.rule_max_var = tk.StringVar(value="120")
        self.rule_prio_var = tk.StringVar(value="10")
        self.rule_enabled_var = tk.BooleanVar(value=True)
        self.allow_glow_var = tk.BooleanVar(value=self.config.safety.allow_unlabeled_glow)

        ttk.Label(editor, text="Ad:").pack(side="left")
        ttk.Entry(editor, textvariable=self.rule_name_var, width=22).pack(side="left", padx=4)
        ttk.Label(editor, text="Min:").pack(side="left")
        ttk.Entry(editor, textvariable=self.rule_min_var, width=5).pack(side="left", padx=3)
        ttk.Label(editor, text="Max:").pack(side="left")
        ttk.Entry(editor, textvariable=self.rule_max_var, width=5).pack(side="left", padx=3)
        ttk.Label(editor, text="Öncelik:").pack(side="left")
        ttk.Entry(editor, textvariable=self.rule_prio_var, width=5).pack(side="left", padx=3)
        ttk.Checkbutton(editor, text="Aktif", variable=self.rule_enabled_var).pack(side="left", padx=4)

        btns = ttk.Frame(self.tab_rules)
        btns.pack(fill="x", padx=8, pady=6)
        ttk.Button(btns, text="Ekle", command=self._add_rule).pack(side="left", padx=2)
        ttk.Button(btns, text="Güncelle", command=self._update_rule).pack(side="left", padx=2)
        ttk.Button(btns, text="Sil", command=self._delete_rule).pack(side="left", padx=2)
        ttk.Button(btns, text="Aç/Kapat", command=self._toggle_rule).pack(side="left", padx=2)
        ttk.Button(btns, text="Yukarı", command=lambda: self._move_rule(-1)).pack(side="left", padx=2)
        ttk.Button(btns, text="Aşağı", command=lambda: self._move_rule(1)).pack(side="left", padx=2)
        self.allow_glow_check = ttk.Checkbutton(
            btns, text="Etiketsiz Parlamaya İzin Ver", variable=self.allow_glow_var
        )
        self.allow_glow_check.pack(side="left", padx=10)
        ttk.Button(btns, text="Kaydet", style="Start.TButton", command=self._save_rules_config).pack(
            side="right", padx=2
        )

    # ── Tab 3: Savaş & Arama (Scrollable) ───────────────────────────────────
    def _build_combat_tab(self) -> None:
        c = self.config.combat
        p = self.config.patrol
        s = self.config.safety

        outer = ttk.Frame(self.tab_combat)
        outer.pack(fill="both", expand=True)

        canvas = tk.Canvas(outer, bg=_BG_DARK, highlightthickness=0)
        vscroll = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        frame = ttk.Frame(canvas, padding=10)
        frame_win = canvas.create_window((0, 0), window=frame, anchor="nw")
        canvas.configure(yscrollcommand=vscroll.set)

        canvas.pack(side="left", fill="both", expand=True)
        vscroll.pack(side="right", fill="y")

        frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(frame_win, width=e.width))

        def _on_mousewheel(event: Any) -> None:
            if str(self.notebook.select()) == str(self.tab_combat):
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel, add="+")

        self.combat_vars: dict[str, tk.Variable] = {
            "hp_pot_enabled": tk.BooleanVar(value=c.hp_pot_enabled),
            "hp_pot_key": tk.StringVar(value=c.hp_pot_key),
            "hp_pot_threshold": tk.StringVar(value=str(c.hp_pot_threshold)),
            "hp_pot_backup_key": tk.StringVar(value=c.hp_pot_backup_key or ""),
            "sp_pot_enabled": tk.BooleanVar(value=c.sp_pot_enabled),
            "sp_pot_key": tk.StringVar(value=c.sp_pot_key),
            "sp_pot_threshold": tk.StringVar(value=str(c.sp_pot_threshold)),
            "skills_enabled": tk.BooleanVar(value=c.skills_enabled),
            "skill_keys": tk.StringVar(value=",".join(c.skill_keys)),
            "skill_interval_sec": tk.StringVar(value=str(c.skill_interval_sec)),
            "buffs_enabled": tk.BooleanVar(value=c.buffs_enabled),
            "buff_keys": tk.StringVar(value=",".join(c.buff_keys)),
            "buff_interval_sec": tk.StringVar(value=str(c.buff_interval_sec)),
            "buff_dismount_required": tk.BooleanVar(value=c.buff_dismount_required),
            "mount_toggle_key": tk.StringVar(value=c.mount_toggle_key),
            "cape_enabled": self.cape_enabled_var,
            "cape_key": tk.StringVar(value=c.cape_key),
            "cape_interval_sec": tk.StringVar(value=str(c.cape_interval_sec)),
            "loot_enabled": tk.BooleanVar(value=c.loot_enabled),
            "loot_key": tk.StringVar(value=c.loot_key),
            "loot_periodic_sec": tk.StringVar(value=str(c.loot_periodic_sec)),
            "loot_post_kill_delay_sec": tk.StringVar(value=str(c.loot_post_kill_delay_sec)),
            "attack_mode": tk.StringVar(value=c.attack_mode),
            "deselect_mode": tk.StringVar(value=c.deselect_mode),
            "mounted": tk.BooleanVar(value=c.mounted),
            "camera_rotate_mode": tk.StringVar(value=p.camera_rotate_mode),
            "camera_left_key": tk.StringVar(value=p.camera_left_key),
            "camera_right_key": tk.StringVar(value=p.camera_right_key),
            "continuous_walk": tk.BooleanVar(value=p.continuous_walk),
            "nameplate_hold_key": tk.StringVar(value=p.nameplate_hold_key or ""),
            "patrol_stuck_sec": tk.StringVar(value=str(p.patrol_stuck_sec)),
            "critical_hp_pause_pct": tk.StringVar(value=str(s.critical_hp_pause_pct)),
            "mouse_takeover_px": tk.StringVar(value=str(s.mouse_takeover_px)),
            "freeze_sec": tk.StringVar(value=str(s.freeze_sec)),
            "beep_on_alert": tk.BooleanVar(value=s.beep_on_alert),
            "emergency_stop_key": tk.StringVar(value=s.emergency_stop_key),
            "pause_key": tk.StringVar(value=s.pause_key),
            "gm_alert_pause": tk.BooleanVar(value=s.gm_alert_pause),
            "whisper_alert_pause": tk.BooleanVar(value=s.whisper_alert_pause),
            "max_consecutive_losses": tk.StringVar(value=str(s.max_consecutive_losses)),
            "capture_mode": tk.StringVar(value=self.config.capture_mode),
            "dataset_harvest_enabled": tk.BooleanVar(value=self.config.dataset_harvest_enabled),
            "yolo_model_path": tk.StringVar(value=self.config.yolo_model_path or ""),
            "min_target_confidence": tk.StringVar(value=str(self.config.min_target_confidence)),
        }

        row = 0

        def add_section(title: str) -> None:
            nonlocal row
            ttk.Label(frame, text=title, style="Section.TLabel").grid(
                row=row, column=0, columnspan=4, sticky="w", padx=4, pady=(10, 2)
            )
            row += 1

        def add_row(label: str, widget_fn: Any) -> None:
            nonlocal row
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
            widget_fn(row)
            row += 1

        add_section("Farm Modu")
        add_row(
            "Aktif Farm Türü:",
            lambda r: (
                ttk.Radiobutton(
                    frame,
                    text="Metin Farmı",
                    value="metin",
                    variable=self.farm_mode_var,
                    command=self._on_farm_mode_change,
                ).grid(row=r, column=1, sticky="w"),
                ttk.Radiobutton(
                    frame,
                    text="Canavar Farmı",
                    value="monster",
                    variable=self.farm_mode_var,
                    command=self._on_farm_mode_change,
                ).grid(row=r, column=2, sticky="w", padx=4),
                ttk.Button(
                    frame,
                    text="Kuralları Aç",
                    command=lambda: self.notebook.select(self.tab_rules),
                ).grid(row=r, column=3, sticky="w", padx=4),
            ),
        )

        add_section("Savaş & İksirler")
        add_row(
            "HP İksiri (tuş / eşik %):",
            lambda r: (
                ttk.Checkbutton(frame, text="Aktif", variable=self.combat_vars["hp_pot_enabled"]).grid(
                    row=r, column=1, sticky="w"
                ),
                ttk.Entry(frame, textvariable=self.combat_vars["hp_pot_key"], width=8).grid(row=r, column=2, padx=4, sticky="w"),
                ttk.Entry(frame, textvariable=self.combat_vars["hp_pot_threshold"], width=8).grid(row=r, column=3, sticky="w"),
            ),
        )
        add_row(
            "Yedek HP İksir Tuşu:",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["hp_pot_backup_key"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "SP İksiri (tuş / eşik %):",
            lambda r: (
                ttk.Checkbutton(frame, text="Aktif", variable=self.combat_vars["sp_pot_enabled"]).grid(
                    row=r, column=1, sticky="w"
                ),
                ttk.Entry(frame, textvariable=self.combat_vars["sp_pot_key"], width=8).grid(row=r, column=2, padx=4, sticky="w"),
                ttk.Entry(frame, textvariable=self.combat_vars["sp_pot_threshold"], width=8).grid(row=r, column=3, sticky="w"),
            ),
        )
        add_row(
            "Beceriler (tuşlar / sn):",
            lambda r: (
                ttk.Checkbutton(frame, text="Aktif", variable=self.combat_vars["skills_enabled"]).grid(
                    row=r, column=1, sticky="w"
                ),
                ttk.Entry(frame, textvariable=self.combat_vars["skill_keys"], width=18).grid(row=r, column=2, padx=4, sticky="w"),
                ttk.Entry(frame, textvariable=self.combat_vars["skill_interval_sec"], width=8).grid(row=r, column=3, sticky="w"),
            ),
        )
        add_row(
            "Bufflar (tuşlar / sn):",
            lambda r: (
                ttk.Checkbutton(frame, text="Aktif", variable=self.combat_vars["buffs_enabled"]).grid(
                    row=r, column=1, sticky="w"
                ),
                ttk.Entry(frame, textvariable=self.combat_vars["buff_keys"], width=18).grid(row=r, column=2, padx=4, sticky="w"),
                ttk.Entry(frame, textvariable=self.combat_vars["buff_interval_sec"], width=8).grid(row=r, column=3, sticky="w"),
            ),
        )
        add_row(
            "Buff İçin Binekten İn:",
            lambda r: (
                ttk.Checkbutton(
                    frame, text="İn → Skill → Bin", variable=self.combat_vars["buff_dismount_required"]
                ).grid(row=r, column=1, sticky="w"),
                ttk.Entry(frame, textvariable=self.combat_vars["mount_toggle_key"], width=12).grid(
                    row=r, column=2, padx=4, sticky="w"
                ),
            ),
        )
        def _build_cape_row(r: int) -> None:
            ttk.Checkbutton(
                frame,
                text="Aktif",
                variable=self.combat_vars["cape_enabled"],
                command=self._on_cape_toggle,
            ).grid(row=r, column=1, sticky="w")
            cape_key_entry = ttk.Entry(frame, textvariable=self.combat_vars["cape_key"], width=8)
            cape_key_entry.grid(row=r, column=2, padx=4, sticky="w")
            cape_key_entry.bind("<FocusOut>", self._sync_cape_fields_if_enabled)
            cape_key_entry.bind("<Return>", self._sync_cape_fields_if_enabled)
            cape_interval_entry = ttk.Entry(
                frame, textvariable=self.combat_vars["cape_interval_sec"], width=8
            )
            cape_interval_entry.grid(row=r, column=3, sticky="w")
            cape_interval_entry.bind("<FocusOut>", self._sync_cape_fields_if_enabled)
            cape_interval_entry.bind("<Return>", self._sync_cape_fields_if_enabled)

        add_row("Otomatik Pelerin (tuş / sn):", _build_cape_row)
        add_row(
            "Eşya Toplama (tuş / periyot / gecikme):",
            lambda r: (
                ttk.Checkbutton(frame, text="Aktif", variable=self.combat_vars["loot_enabled"]).grid(
                    row=r, column=1, sticky="w"
                ),
                ttk.Entry(frame, textvariable=self.combat_vars["loot_key"], width=8).grid(row=r, column=2, padx=4, sticky="w"),
                ttk.Entry(frame, textvariable=self.combat_vars["loot_periodic_sec"], width=8).grid(row=r, column=3, sticky="w"),
            ),
        )
        add_row(
            "Kesim Sonrası Toplama Gecikmesi (sn):",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["loot_post_kill_delay_sec"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "Saldırı Modu:",
            lambda r: ttk.Combobox(
                frame,
                textvariable=self.combat_vars["attack_mode"],
                values=("click_only", "click_then_space_hold", "click_then_space_tap"),
                state="readonly",
                width=24,
            ).grid(row=r, column=1, columnspan=2, sticky="w", padx=4),
        )
        add_row(
            "Hedef Bırakma Modu:",
            lambda r: ttk.Combobox(
                frame,
                textvariable=self.combat_vars["deselect_mode"],
                values=("esc", "next_target"),
                state="readonly",
                width=24,
            ).grid(row=r, column=1, columnspan=2, sticky="w", padx=4),
        )
        add_row(
            "Binekli (Mounted):",
            lambda r: ttk.Checkbutton(frame, text="Binek üzerinde", variable=self.combat_vars["mounted"]).grid(
                row=r, column=1, sticky="w"
            ),
        )

        add_section("Hareket & Arama")
        add_row(
            "Hareket (WASD)",
            lambda r: ttk.Checkbutton(
                frame, text="S?rekli y?r?y??", variable=self.combat_vars["continuous_walk"]
            ).grid(row=r, column=1, sticky="w", padx=4),
        )
        add_row(
            "Kamera Döndürme (mod / sol / sağ):",
            lambda r: (
                ttk.Combobox(
                    frame,
                    textvariable=self.combat_vars["camera_rotate_mode"],
                    values=("keys", "right_drag"),
                    state="readonly",
                    width=14,
                ).grid(row=r, column=1, sticky="w", padx=4),
                ttk.Entry(frame, textvariable=self.combat_vars["camera_left_key"], width=6).grid(
                    row=r, column=2, sticky="w", padx=4
                ),
                ttk.Entry(frame, textvariable=self.combat_vars["camera_right_key"], width=6).grid(
                    row=r, column=3, sticky="w"
                ),
            ),
        )
        add_row(
            "İsim Etiketi Basılı Tutma Tuşu:",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["nameplate_hold_key"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "Takılma Algılama Süresi (sn):",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["patrol_stuck_sec"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )

        add_section("Güvenlik & Kısayollar")
        add_row(
            "Acil Durdur / Duraklat Tuşu:",
            lambda r: (
                ttk.Entry(frame, textvariable=self.combat_vars["emergency_stop_key"], width=10).grid(
                    row=r, column=1, sticky="w", padx=4
                ),
                ttk.Entry(frame, textvariable=self.combat_vars["pause_key"], width=10).grid(
                    row=r, column=2, sticky="w", padx=4
                ),
            ),
        )
        add_row(
            "Kritik HP Duraklat (%):",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["critical_hp_pause_pct"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "Fare Müdahale Eşiği (px, 0=kapalı):",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["mouse_takeover_px"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "Ekran Donma Süresi (sn):",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["freeze_sec"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "Maks. Ardışık Hedef Kaybı:",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["max_consecutive_losses"], width=10).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "Uyarı & Bildirimler:",
            lambda r: (
                ttk.Checkbutton(frame, text="Sesli uyarı (bip)", variable=self.combat_vars["beep_on_alert"]).grid(
                    row=r, column=1, sticky="w"
                ),
                ttk.Checkbutton(frame, text="GM mesajında duraklat", variable=self.combat_vars["gm_alert_pause"]).grid(
                    row=r, column=2, sticky="w", padx=4
                ),
                ttk.Checkbutton(
                    frame, text="Fısıltıda duraklat", variable=self.combat_vars["whisper_alert_pause"]
                ).grid(row=r, column=3, sticky="w"),
            ),
        )

        add_section("Yakalama & Model")
        add_row(
            "Yakalama Modu:",
            lambda r: (
                ttk.Combobox(
                    frame,
                    textvariable=self.combat_vars["capture_mode"],
                    values=("printwindow", "mss"),
                    state="readonly",
                    width=16,
                ).grid(row=r, column=1, sticky="w", padx=4),
                ttk.Checkbutton(
                    frame, text="Veri seti hasadı", variable=self.combat_vars["dataset_harvest_enabled"]
                ).grid(row=r, column=2, columnspan=2, sticky="w", padx=4),
            ),
        )
        add_row(
            "En düşük hedef güveni (0–1)",
            lambda r: ttk.Entry(frame, textvariable=self.combat_vars["min_target_confidence"], width=12).grid(
                row=r, column=1, sticky="w", padx=4
            ),
        )
        add_row(
            "YOLO Model Yolu:",
            lambda r: (
                ttk.Entry(frame, textvariable=self.combat_vars["yolo_model_path"], width=34).grid(
                    row=r, column=1, columnspan=2, sticky="w", padx=4
                ),
                ttk.Button(frame, text="Seç...", command=self._browse_yolo).grid(row=r, column=3, padx=4, sticky="w"),
            ),
        )

        ttk.Button(
            frame, text="Savaş ve Sistem Ayarlarını Kaydet", style="Start.TButton", command=self._save_combat_config
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=14)

    # ── Tab 4: Devriye Rotaları ─────────────────────────────────────────────
    def _build_routes_tab(self) -> None:
        container = ttk.Frame(self.tab_routes, padding=10)
        container.pack(fill="both", expand=True)

        pattern_bar = ttk.Frame(container)
        pattern_bar.pack(fill="x", pady=(0, 6))
        self.route_pattern_var = tk.StringVar(value=self.config.patrol.route_pattern)
        self.route_radius_var = tk.StringVar(value=str(self.config.patrol.route_radius))
        self.route_loop_var = tk.StringVar(value=self.config.patrol.route_loop_mode)
        ttk.Label(pattern_bar, text="Rota Deseni:").pack(side="left")
        ttk.Combobox(
            pattern_bar,
            textvariable=self.route_pattern_var,
            values=_ALL_ROUTE_PATTERNS,
            state="readonly",
            width=14,
        ).pack(side="left", padx=(4, 10))
        ttk.Label(pattern_bar, text="Yarıçap:").pack(side="left")
        ttk.Entry(pattern_bar, textvariable=self.route_radius_var, width=5).pack(side="left", padx=(4, 10))
        ttk.Button(pattern_bar, text="Deseni Kaydet", command=self._save_route_pattern).pack(side="left", padx=2)
        ttk.Button(pattern_bar, text="Önizleme Üret", command=self._generate_preview_route).pack(side="left", padx=4)
        ttk.Label(pattern_bar, text="Dönüş:").pack(side="left", padx=(10, 4))
        ttk.Radiobutton(
            pattern_bar,
            text="Gidiş-Dönüş",
            value="ping_pong",
            variable=self.route_loop_var,
            command=self._on_route_loop_change,
        ).pack(side="left", padx=(0, 6))
        ttk.Radiobutton(
            pattern_bar,
            text="Döngü",
            value="loop",
            variable=self.route_loop_var,
            command=self._on_route_loop_change,
        ).pack(side="left")

        rec_bar = ttk.Frame(container)
        rec_bar.pack(fill="x", pady=(0, 8))
        self.route_rec_btn = ttk.Button(
            rec_bar,
            text="WASD ile Rota Kaydet",
            style="Start.TButton",
            command=self._toggle_route_recording,
        )
        self.route_rec_btn.pack(side="left")
        ttk.Label(rec_bar, text="Adım:").pack(side="left", padx=(10, 4))
        self.route_step_var = tk.StringVar(value="20")
        ttk.Entry(rec_bar, textvariable=self.route_step_var, width=5).pack(side="left")
        self.route_rec_status_var = tk.StringVar(
            value="Kayıt kapalı — WASD ile gezerek veya sağdaki haritaya tıklayarak rota oluşturun."
        )
        ttk.Label(rec_bar, textvariable=self.route_rec_status_var, style="Muted.TLabel").pack(
            side="left", padx=(10, 0)
        )

        split = ttk.Frame(container)
        split.pack(fill="both", expand=True)

        left = ttk.Frame(split)
        left.pack(side="left", fill="y", padx=(0, 10))
        ttk.Label(left, text="Kayıtlı Rotalar (SQLite)").pack(anchor="w")
        self.routes_listbox = tk.Listbox(left, width=26, height=16, bg=_BG_INPUT, fg=_FG_TEXT)
        self.routes_listbox.pack(fill="y", expand=True, pady=4)
        self.routes_listbox.bind("<<ListboxSelect>>", self._on_route_select)

        ttk.Button(left, text="Aktif Rota Yap", command=self._set_active_route).pack(fill="x", pady=2)
        ttk.Button(left, text="Seçili Rotayı Sil", command=self._delete_selected_route).pack(fill="x", pady=2)

        right = ttk.Frame(split)
        right.pack(side="left", fill="both", expand=True)
        name_row = ttk.Frame(right)
        name_row.pack(fill="x")
        ttk.Label(name_row, text="Rota Adı:").pack(side="left")
        self.route_name_var = tk.StringVar(value="Yeni Rota")
        ttk.Entry(name_row, textvariable=self.route_name_var, width=20).pack(side="left", padx=6)
        ttk.Button(name_row, text="Mevcut Koordinatı Ekle", command=self._add_current_coord_waypoint).pack(
            side="left", padx=4
        )
        ttk.Button(
            name_row,
            text="Rotayı Kaydet ve Aktif Et",
            style="Start.TButton",
            command=self._save_new_route,
        ).pack(side="right")

        editor_split = ttk.Frame(right)
        editor_split.pack(fill="both", expand=True, pady=6)

        wp_col = ttk.Frame(editor_split)
        wp_col.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self.waypoints_listbox = tk.Listbox(wp_col, width=24, height=14, bg=_BG_INPUT, fg=_FG_TEXT)
        self.waypoints_listbox.pack(fill="both", expand=True)
        self._draft_waypoints: list[tuple[int, int]] = []
        self._route_records: list[dict[str, Any]] = []

        wp_btns = ttk.Frame(wp_col)
        wp_btns.pack(fill="x", pady=(6, 0))
        ttk.Button(wp_btns, text="Seçili Noktayı Kaldır", command=self._remove_draft_waypoint).pack(side="left")
        ttk.Button(wp_btns, text="Listeyi Temizle", command=self._clear_draft_waypoints).pack(side="left", padx=6)

        map_col = ttk.Frame(editor_split)
        map_col.pack(side="left", fill="both")
        ttk.Label(
            map_col,
            text="Rota Haritası (Sol tık: ekle, Sağ tık: geri al)",
            style="Muted.TLabel",
        ).pack(anchor="w")
        self.route_canvas = tk.Canvas(
            map_col,
            width=300,
            height=240,
            bg="#0d1016",
            highlightthickness=1,
            highlightbackground="#333b4a",
            cursor="crosshair",
        )
        self.route_canvas.pack(fill="both", expand=True, pady=(4, 0))
        self.route_canvas.bind("<Button-1>", self._on_route_canvas_click)
        self.route_canvas.bind("<Button-3>", self._on_route_canvas_right_click)
        self._redraw_route_canvas()

    # ── Tab 5: Kalibrasyon ──────────────────────────────────────────────────
    def _build_calibration_tab(self) -> None:
        top = ttk.Frame(self.tab_calibration, padding=8)
        top.pack(fill="x")
        checklist_text = " | ".join(CAMERA_CHECKLIST)
        ttk.Label(top, text=f"Kamera Kontrol Listesi: {checklist_text}", wraplength=900, style="Muted.TLabel").pack(
            anchor="w"
        )

        mid = ttk.Frame(self.tab_calibration, padding=8)
        mid.pack(fill="both", expand=True)

        left = ttk.Frame(mid)
        left.pack(side="left", fill="y", padx=(0, 8))
        ttk.Label(left, text="ROI Listesi").pack(anchor="w")
        self.roi_listbox = tk.Listbox(left, width=26, height=16, bg=_BG_INPUT, fg=_FG_TEXT)
        self.roi_listbox.pack(fill="y", expand=True, pady=4)
        self.roi_listbox.bind("<<ListboxSelect>>", self._on_roi_select)
        ttk.Button(left, text="Yeniden Ölç", command=self._recalibrate).pack(fill="x", pady=2)
        ttk.Button(left, text="Son Kareyi Yükle", command=self._load_live_cal_frame).pack(fill="x", pady=2)
        self.calibration_geometry_var = tk.StringVar(value="Oyun penceresi ölçümü bekleniyor.")
        ttk.Label(left, textvariable=self.calibration_geometry_var, wraplength=190).pack(anchor="w")
        ttk.Button(left, text="PNG Dosyası Yükle", command=self._load_png_cal_frame).pack(fill="x", pady=2)
        ttk.Button(left, text="ROI Override Kaydet", style="Start.TButton", command=self._save_roi_override).pack(
            fill="x", pady=6
        )
        self.roi_readout_var = tk.StringVar(value="Bir ROI seçin ve kare üzerinde sürükleyin.")
        ttk.Label(left, textvariable=self.roi_readout_var, wraplength=190, style="Muted.TLabel").pack(anchor="w", pady=4)

        self.cal_canvas = tk.Canvas(
            mid, width=_CAL_W, height=_CAL_H, bg="#0d1016", highlightthickness=1, highlightbackground="#333b4a"
        )
        self.cal_canvas.pack(side="left", fill="both", expand=True)
        self.cal_canvas.bind("<Configure>", lambda _event: self._redraw_calibration_canvas())
        self.cal_canvas.bind("<ButtonPress-1>", self._cal_drag_start)
        self.cal_canvas.bind("<B1-Motion>", self._cal_drag_move)
        self.cal_canvas.bind("<ButtonRelease-1>", self._cal_drag_end)

    # ── Tab 6: Oturum Geçmişi ───────────────────────────────────────────────
    def _build_sessions_tab(self) -> None:
        container = ttk.Frame(self.tab_sessions, padding=10)
        container.pack(fill="both", expand=True)

        hdr = ttk.Frame(container)
        hdr.pack(fill="x", pady=(0, 6))
        self.sessions_summary_var = tk.StringVar(value="Özet: --")
        ttk.Label(hdr, textvariable=self.sessions_summary_var, font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Button(hdr, text="Yenile", command=self._refresh_sessions_view).pack(side="right")
        if _PIL_TK:
            from farmbot.review_ui import export_from_gui, open_review

            export_button = ttk.Button(hdr, text="Veri seti sürümü çıkar")
            export_button.configure(command=lambda: export_from_gui(self.root, self.storage, export_button))
            export_button.pack(side="right", padx=4)
            ttk.Button(hdr, text="Örnek incele", command=lambda: open_review(self.root, self.storage)).pack(side="right")

        cols = ("id", "started", "mode", "map", "kills", "kph", "losses", "stuck", "safety", "notes")
        self.sessions_tree = ttk.Treeview(container, columns=cols, show="headings", selectmode="browse")
        headers = [
            ("id", "#", 45, "center"),
            ("started", "Başlangıç", 145, "w"),
            ("mode", "Mod", 60, "center"),
            ("map", "Harita", 70, "center"),
            ("kills", "Kırılan", 60, "center"),
            ("kph", "Saatlik", 65, "center"),
            ("losses", "Kayıp", 55, "center"),
            ("stuck", "Sıkışma", 60, "center"),
            ("safety", "Güvenlik", 65, "center"),
            ("notes", "Not", 220, "w"),
        ]
        for col, text, width, anchor in headers:
            self.sessions_tree.heading(col, text=text)
            self.sessions_tree.column(col, width=width, anchor=anchor)  # type: ignore[arg-type]
        self.sessions_tree.pack(fill="both", expand=True)

    def _refresh_sessions_view(self) -> None:
        for item in self.sessions_tree.get_children():
            self.sessions_tree.delete(item)
        try:
            summary = self.storage.session_summary()
            sessions = self.storage.list_sessions(limit=25)
        except Exception as exc:
            self.sessions_summary_var.set(f"Oturum geçmişi okunamadı: {exc}")
            return

        total_hours = 0.0
        for rec in sessions:
            dur_h = _format_duration_hours(rec.get("started_at"), rec.get("ended_at"))
            total_hours += dur_h
            kills = int(rec.get("kills") or 0)
            kph_txt = f"{(kills / dur_h):.1f}" if dur_h >= (1.0 / 60.0) else "--"
            started = str(rec.get("started_at") or "")[:19].replace("T", " ")
            notes = str(rec.get("notes") or "")[:80]
            self.sessions_tree.insert(
                "",
                "end",
                values=(
                    rec.get("id", ""),
                    started,
                    rec.get("mode", ""),
                    rec.get("map_name", ""),
                    kills,
                    kph_txt,
                    int(rec.get("target_losses") or 0),
                    int(rec.get("stuck_count") or 0),
                    int(rec.get("safety_pauses") or 0),
                    notes,
                ),
            )

        total_kills = int(summary.get("total_kills") or 0)
        avg_kph = (
            f"{sum(int(r.get('kills') or 0) for r in sessions) / total_hours:.1f}/sa"
            if total_hours >= (1.0 / 60.0)
            else "--"
        )
        self.sessions_summary_var.set(
            f"Oturum: {summary.get('total_sessions', 0)} | "
            f"Toplam Kırılan: {total_kills} | "
            f"Ort. Hız: {avg_kph} | "
            f"Kayıp: {summary.get('total_target_losses', 0)} | "
            f"Sıkışma: {summary.get('total_stuck_count', 0)} | "
            f"Güvenlik: {summary.get('total_safety_pauses', 0)}"
        )

    # ── Actions: Runner Lifecycle ───────────────────────────────────────────
    def _on_runner_update(self, payload: dict[str, Any]) -> None:
        with self._payload_lock:
            self._latest_payload = payload

    def _set_start_buttons_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        try:
            self.btn_start_test.configure(state=state)
            self.btn_start_run.configure(state=state)
        except Exception:
            pass

    def _ensure_runner_stopped(self) -> None:
        with self._runner_lock:
            runner = self._runner
            self._runner = None
        if runner is not None:
            runner.stop()
            self.active_hardware_var.set("Görüntü işleme beklemede")

    def _launch_runner_async(self, mode: Literal["test", "run"]) -> None:
        if self._closed or self._starting:
            return
        if self._checking_hardware:
            self.status_var.set("Uyumluluk testi tamamlanıyor.")
            return

        if self._dirty_config:
            self._append_event_log("Kaydedilmemiş ayar değişiklikleri ile başlatılıyor.")

        if mode == "run":
            from farmbot.main import run_preflight_checks

            issues = run_preflight_checks(self.config, self.window)
            for issue in issues:
                self._append_event_log(f"[BAŞLATMA UYARISI] {issue}")

        self._ensure_runner_stopped()
        self.alert_banner.pack_forget()
        self._seen_safety_entries.clear()
        self._last_error_logged = None
        self._last_device_warning_logged = None

        with self._runner_lock:
            if self._closed or self._starting:
                return
            self._starting = True
            self._start_generation += 1
            gen = self._start_generation
        cfg_snapshot = replace(
            self.config,
            farm_mode=self.config.farm_mode,
            target_rules=[replace(r) for r in self.config.target_rules],
            monster_rules=[replace(r) for r in self.config.monster_rules],
            combat=replace(self.config.combat),
            patrol=replace(self.config.patrol),
            safety=replace(self.config.safety),
            roi_overrides={k: dict(v) for k, v in self.config.roi_overrides.items()},
        )
        self._set_start_buttons_enabled(False)
        self.stat_vars["state"].set("Başlatılıyor...")
        self.status_var.set("Başlatılıyor...")

        def _worker() -> None:
            runner: BotRunner | None = None
            err: Exception | None = None
            try:
                runner = BotRunner(
                    cfg_snapshot,
                    self.storage,
                    mode=mode,
                    on_update=self._on_runner_update,
                )
                with self._runner_lock:
                    cancelled = self._closed or gen != self._start_generation
                if cancelled:
                    runner.stop()
                    return
                runner.start()
                discard = False
                with self._runner_lock:
                    if self._closed or gen != self._start_generation:
                        discard = True
                    else:
                        self._runner = runner
                if discard:
                    runner.stop()
                    return
            except Exception as exc:
                err = exc
                logger.exception("Failed to start BotRunner (mode=%s)", mode)
                if runner is not None:
                    try:
                        runner.stop()
                    except Exception:
                        pass
            finally:
                with self._runner_lock:
                    if (
                        gen == self._start_generation
                        and self._start_thread is threading.current_thread()
                    ):
                        self._start_thread = None

            def _finish() -> None:
                if gen != self._start_generation:
                    return
                self._starting = False
                self._set_start_buttons_enabled(True)
                if self._closed:
                    return
                if err is not None:
                    self.stat_vars["state"].set(_format_state_label(BotState.IDLE.value))
                    self.status_var.set(f"Başlatma hatası: {err}")
                    self._append_event_log(f"[BAŞLATMA HATASI] {err}")
                    messagebox.showerror("Başlatma Hatası", f"Bot başlatılamadı:\n{err}")
                    return
                if mode == "run":
                    self._compact_panel()
                    try:
                        self.window.bring_to_front()
                    except Exception:
                        pass
                else:
                    self.status_var.set("Test Modu çalışıyor")
                    self._expand_panel()

            try:
                self.root.after(0, _finish)
            except (tk.TclError, RuntimeError):
                pass

        starter = threading.Thread(target=_worker, name="farmbot-gui-starter", daemon=True)
        with self._runner_lock:
            self._start_thread = starter
        starter.start()

    def _start_test_mode(self) -> None:
        self._launch_runner_async("test")

    def _start_run_mode(self) -> None:
        self._launch_runner_async("run")

    def _toggle_run_mode(self) -> None:
        with self._runner_lock:
            stopping = self._starting or (self._runner is not None and self._runner.mode == "run")
        if stopping:
            self._emergency_stop()
        else:
            self._start_run_mode()

    def _pause_toggle(self) -> None:
        with self._runner_lock:
            runner = self._runner
        if runner is not None:
            runner.pause_toggle()
        self._expand_panel()

    def _emergency_stop(self) -> None:
        with self._runner_lock:
            self._start_generation += 1
            self._starting = False
            runner = self._runner
        self._set_start_buttons_enabled(True)
        if runner is not None:
            runner.watchdog.trigger_emergency_stop(reason="GUI_STOP")
        self._ensure_runner_stopped()
        self._expand_panel()
        self._apply_state_visual(BotState.EMERGENCY_STOP.value)
        self.stat_vars["reason"].set(_SAFETY_LABELS["GUI_STOP"])
        self.status_var.set("Acil durdurma etkinleştirildi (GUI_STOP).")
        self._append_event_log("Acil durdurma tetiklendi (GUI_STOP).")
        self._refresh_sessions_view()

    def _apply_state_visual(self, state_value: str) -> None:
        label = _format_state_label(state_value)
        self.stat_vars["state"].set(label)
        if self.state_value_label is not None:
            if state_value == BotState.EMERGENCY_STOP.value:
                self.state_value_label.configure(foreground=_ACCENT_RED)
            elif state_value == BotState.PAUSED_SAFETY.value:
                self.state_value_label.configure(foreground=_ACCENT_AMBER)
            elif state_value in (BotState.ATTACKING.value, BotState.LOOTING.value):
                self.state_value_label.configure(foreground=_ACCENT_GREEN)
            else:
                self.state_value_label.configure(foreground=_FG_TEXT)

    def _compact_panel(self) -> None:
        if self._compact:
            return
        self._compact = True
        self.notebook.pack_forget()
        self.status_bar.pack_forget()
        self.compact_frame.pack(fill="both", expand=True)
        self.root.geometry("300x76+8+8")
        self._apply_capture_exclusion(self.root)

    def _expand_panel(self) -> None:
        if not self._compact:
            return
        self._compact = False
        self.compact_frame.pack_forget()
        self.notebook.pack(fill="both", expand=True, padx=6, pady=(6, 2))
        self.status_bar.pack(fill="x", side="bottom")
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{min(960, screen_w - 40)}x{min(720, screen_h - 75)}")
        self._apply_capture_exclusion(self.root)

    def _is_preview_visible(self) -> bool:
        if self._compact:
            return False
        try:
            return str(self.notebook.select()) == str(self.tab_control)
        except Exception:
            return False

    def _save_snapshot(self) -> None:
        img = self._latest_overlay if self._latest_overlay is not None else self._latest_raw_frame
        if img is None:
            messagebox.showinfo("Bilgi", "Henüz kaydedilecek görüntü yok.")
            return
        try:
            out_path = save_overlay_png(img, self.storage.data_dir / "captures")
        except (OSError, RuntimeError) as exc:
            messagebox.showerror("Hata", f"PNG kaydedilemedi:\n{exc}")
            return
        messagebox.showinfo("Kaydedildi", f"PNG kaydedildi:\n{out_path}")

    # ── UI Polling ──────────────────────────────────────────────────────────
    def _poll_updates(self) -> None:
        if self._closed:
            return
        key_state = _default_key_state_raw(vk_code_for_key("F7"))
        down = bool(key_state & 0x8000)
        pressed = not self._run_shortcut_down and bool(key_state & 0x8001)
        self._run_shortcut_down = down
        if pressed:
            self._toggle_run_mode()
        payload: dict[str, Any] | None = None
        with self._payload_lock:
            if self._latest_payload is not None:
                payload = self._latest_payload
                self._latest_payload = None

        if payload is not None:
            self._render_payload(payload)
        while True:
            try:
                callback = self._results.get_nowait()
            except Empty:
                break
            callback()
        self._drain_route_recorder()

        self._after_id = self.root.after(100, self._poll_updates)

    def _render_payload(self, payload: dict[str, Any]) -> None:
        if payload.get("waiting_for_initial_focus"):
            message = "Başlatmak için Alfa2 penceresine geçin"
            self.status_var.set(message)
            self.compact_state_var.set(message)
            self.stat_vars["state"].set(message)
            return
        frame = payload.get("frame_bgr")
        hud = payload.get("hud")
        report = payload.get("report")
        device = payload.get("device")
        fps = float(payload.get("fps") or 0.0)
        detections = payload.get("detections") or []
        exclusions = payload.get("exclusions") or []

        state_value = report.state.value if report is not None else BotState.IDLE.value
        state_label = _format_state_label(state_value)
        action_str = report.planned_action if report is not None else "--"

        self._apply_state_visual(state_value)
        frame_age = payload.get("frame_age_ms")
        self.stat_vars["fps"].set(f"{fps:.1f}" if frame_age is None else f"{fps:.1f} · {frame_age:.0f} ms")
        now = time.monotonic()
        if self._process_stats is not None and now >= self._next_resource_sample:
            self._next_resource_sample = now + 1.0
            try:
                process = self._process_stats
                self.stat_vars["resources"].set(
                    f"%{process.cpu_percent():.0f} · {process.memory_info().rss / (1024 ** 2):.0f} MiB"
                )
            except (OSError, psutil.Error):
                self.stat_vars["resources"].set("--")
        self.stat_vars["action"].set(action_str)
        self.compact_state_var.set(f"{state_label} | FPS {fps:.1f}")

        # Sync safety_log entries incrementally
        safety_log = payload.get("safety_log") or []
        if len(safety_log) < len(self._seen_safety_entries):
            self._seen_safety_entries.clear()
        for entry in safety_log[len(self._seen_safety_entries) :]:
            text = str(entry)
            self._seen_safety_entries.append(text)
            self._append_event_log(f"[GÜVENLİK] {text}")

        err = payload.get("error") or payload.get("last_error")
        if err:
            err_text = str(err)
            if err_text != self._last_error_logged:
                self._last_error_logged = err_text
                self._append_event_log(f"[HATA] {err_text}")
                self.status_var.set(f"Hata: {err_text}")
        else:
            self._last_error_logged = None
            if report is not None and report.state not in (BotState.PAUSED_SAFETY, BotState.EMERGENCY_STOP):
                if self.status_var.get() in ("Başlatılıyor...", "Başlatmak için Alfa2 penceresine geçin"):
                    self.status_var.set("Çalışıyor")

        if payload.get("capture_lost") or payload.get("analysis_lost"):
            reason = "analysis_lost" if payload.get("analysis_lost") else "capture_lost"
            self.alert_var.set(_SAFETY_LABELS[reason])
            self.alert_banner.configure(bg=_ACCENT_AMBER)
            self.alert_banner.pack(fill="x", before=self.compact_frame if self._compact else self.notebook)

        if report is not None:
            self.stat_vars["kills"].set(str(report.kills))
            self.stat_vars["losses"].set(str(report.target_losses))
            self.stat_vars["stuck"].set(str(report.stuck_count))
            self.stat_vars["safety_pauses"].set(str(report.safety_pauses))
            reason_raw = report.reason or ""
            reason_label = _SAFETY_LABELS.get(reason_raw, reason_raw) if reason_raw else "--"
            self.stat_vars["reason"].set(reason_label)

            if report.state == BotState.EMERGENCY_STOP:
                self.alert_var.set(f"ACİL DURDURMA: {reason_label}")
                self.alert_banner.configure(bg=_ACCENT_RED)
                self.alert_banner.pack(fill="x", before=self.compact_frame if self._compact else self.notebook)
                self._expand_panel()
            elif report.state == BotState.PAUSED_SAFETY and reason_raw in _SAFETY_REASONS:
                self.alert_var.set(f"GÜVENLİK DURAKLATMASI: {reason_label}")
                self.alert_banner.configure(bg=_ACCENT_AMBER)
                self.alert_banner.pack(fill="x", before=self.compact_frame if self._compact else self.notebook)
                self._expand_panel()
            elif hud is not None and hud.captcha_signal:
                self.alert_var.set("CAPTCHA ALGILANDI - DURAKLATILDI")
                self.alert_banner.configure(bg=_ACCENT_AMBER)
                self.alert_banner.pack(fill="x", before=self.compact_frame if self._compact else self.notebook)
            elif not payload.get("capture_lost"):
                self.alert_banner.pack_forget()

        if device is not None:
            vram = f" · {device.free_vram_mb}/{device.total_vram_mb} MiB VRAM" if device.total_vram_mb else ""
            self.stat_vars["device"].set(f"{device.yolo_device if device.mode != 'opencv' else 'OpenCV'}{vram}")
            performance = payload.get("performance")
            if performance:
                self.active_hardware_var.set(
                    f"{device.yolo_device if device.mode != 'opencv' else 'OpenCV'} · "
                    f"{performance.name} · {payload.get('capture_target_fps', performance.fps):.1f} FPS · {performance.image_size} px · "
                    f"{performance.threads} iş parçacığı"
                )
            dev_warn = getattr(device, "warning", None)
            if dev_warn:
                warn_text = str(dev_warn)
                if warn_text != self._last_device_warning_logged:
                    self._last_device_warning_logged = warn_text
                    self._append_event_log(f"[CİHAZ UYARISI] {warn_text}")
                    if not err:
                        self.status_var.set(f"Cihaz uyarısı: {warn_text}")

        if hud is not None:
            self._latest_coords = hud.coords
            coords_text = f"{hud.coords[0]};{hud.coords[1]}" if hud.coords is not None else "--"
            hp_txt = f"{hud.player_hp_pct:.0f}%" if hud.player_hp_pct is not None else "--"
            sp_txt = f"{hud.player_sp_pct:.0f}%" if hud.player_sp_pct is not None else "--"
            self.stat_vars["coords"].set(coords_text)
            self.stat_vars["hpsp"].set(f"{hp_txt} / {sp_txt}")

        if frame is not None:
            self._latest_raw_frame = frame
            self._latest_geometry = payload.get("geometry")
            if self._latest_geometry is not None:
                self._show_calibration_geometry(self._latest_geometry)
                if not self.machine.get("calibration") and not self._capturing_calibration:
                    self._accept_calibration_frame(frame, self._latest_geometry)
            if hud is not None and device is not None and self._is_preview_visible():
                overlay = render_overlay(
                    frame_bgr=frame,
                    hud=hud,
                    detections=detections,
                    state=state_value,
                    planned_action=action_str,
                    device=device,
                    fps=fps,
                    exclusions=exclusions,
                    blacklist_points=payload.get("blacklist_points") or (),
                    player_exclusion_box=payload.get("player_exclusion_box"),
                    safe_playfield_rect=payload.get("safe_playfield_rect"),
                    capture_ms=payload.get("capture_ms"),
                    ocr_ms=payload.get("ocr_ms"),
                    detect_ms=payload.get("detect_ms"),
                )
                self._latest_overlay = overlay
                if _PIL_TK and Image is not None and ImageTk is not None:
                    self._draw_bgr_on_canvas(self.preview_canvas, overlay, _PREVIEW_W, _PREVIEW_H, is_cal=False)

    def _draw_bgr_on_canvas(
        self, canvas: tk.Canvas, img_bgr: np.ndarray, max_w: int, max_h: int, is_cal: bool
    ) -> None:
        if not _PIL_TK or Image is None or ImageTk is None:
            self._show_pil_warning(canvas)
            return
        h, w = img_bgr.shape[:2]
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw > 1 and ch > 1:
            max_w, max_h = min(max_w, cw), min(max_h, ch)
        scale = min(max_w / max(1, w), max_h / max(1, h))
        dw = max(1, int(round(w * scale)))
        dh = max(1, int(round(h * scale)))
        resized = cv2.resize(img_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.delete("img")
        canvas.delete("pil_warning")
        canvas.create_image(0, 0, anchor="nw", image=photo, tags="img")
        if is_cal:
            self._cal_photo = photo
            self._cal_frame_w = w
            self._cal_frame_h = h
            self._cal_scale_x = w / float(dw)
            self._cal_scale_y = h / float(dh)
        else:
            self._preview_photo = photo

    # ── Rules Handlers ──────────────────────────────────────────────────────
    def _active_rules(self) -> list[TargetRule]:
        return self.config.monster_rules if self.config.farm_mode == "monster" else self.config.target_rules

    def _replace_active_rules(self, new_rules: list[TargetRule]) -> None:
        if self.config.farm_mode == "monster":
            self.config = replace(self.config, monster_rules=new_rules)
        else:
            self.config = replace(self.config, target_rules=new_rules)

    def _sync_farm_mode_ui(self) -> None:
        is_monster = self.config.farm_mode == "monster"
        if self.farm_mode_var.get() != self.config.farm_mode:
            self.farm_mode_var.set(self.config.farm_mode)
        if is_monster:
            self.rules_tree.heading("name", text="Canavar Adı / Kalıp (* = Tümü)")
            self.rules_mode_hint_var.set(
                "Canavar Farmı aktif: Yalnızca canavar isim etiketleri hedeflenir (Metin parlaması ve Metin YOLO kapalıdır). Tüm canavarlar için '*' kullanın."
            )
            self.allow_glow_check.state(["disabled"])
            if self.rule_name_var.get().strip() == "Metin":
                self.rule_name_var.set("*")
        else:
            self.rules_tree.heading("name", text="Metin Adı / Kalıp")
            self.rules_mode_hint_var.set(
                "Metin Farmı aktif: Metin isim etiketleri, Metin parlaması ve isteğe bağlı YOLO ağırlığı kullanılır."
            )
            self.allow_glow_check.state(["!disabled"])
            if self.rule_name_var.get().strip() == "*":
                self.rule_name_var.set("Metin")

    def _on_farm_mode_change(self) -> None:
        mode = str(self.farm_mode_var.get()).strip()
        if mode not in ("metin", "monster"):
            return
        if mode == self.config.farm_mode:
            self._sync_farm_mode_ui()
            return
        candidate = replace(self.config, farm_mode=mode)  # type: ignore[arg-type]
        self.config = candidate
        try:
            self.storage.save_config(candidate)
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("Failed to persist farm_mode=%s: %s", mode, exc)
            self._mark_dirty()
        self._sync_farm_mode_ui()
        self._refresh_rules_tree()
        self._apply_live_config_if_running()
        mode_label = "Canavar Farmı" if mode == "monster" else "Metin Farmı"
        self.status_var.set(f"Aktif mod: {mode_label}")

    def _refresh_rules_tree(self) -> None:
        for item in self.rules_tree.get_children():
            self.rules_tree.delete(item)
        for idx, rule in enumerate(self._active_rules()):
            self.rules_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=("Evet" if rule.enabled else "Hayır", rule.name_pattern, rule.min_level, rule.max_level, rule.priority),
            )

    def _selected_rule_index(self) -> int | None:
        sel = self.rules_tree.selection()
        return int(sel[0]) if sel else None

    def _on_rule_select(self, _event: Any) -> None:
        idx = self._selected_rule_index()
        rules = self._active_rules()
        if idx is None or idx >= len(rules):
            return
        rule = rules[idx]
        self.rule_name_var.set(rule.name_pattern)
        self.rule_min_var.set(str(rule.min_level))
        self.rule_max_var.set(str(rule.max_level))
        self.rule_prio_var.set(str(rule.priority))
        self.rule_enabled_var.set(rule.enabled)

    def _build_rule_from_form(self) -> TargetRule:
        name = self.rule_name_var.get().strip()
        if not name:
            raise ValueError("Hedef adı/kalıbı boş olamaz.")
        min_lv = _parse_int(self.rule_min_var.get(), "Min Seviye", min_val=1)
        max_lv = _parse_int(self.rule_max_var.get(), "Max Seviye", min_val=1)
        if min_lv > max_lv:
            raise ValueError(f"Min seviye ({min_lv}) max seviyeden ({max_lv}) büyük olamaz.")
        priority = _parse_int(self.rule_prio_var.get(), "Öncelik", min_val=0)
        return TargetRule(
            name_pattern=name,
            min_level=min_lv,
            max_level=max_lv,
            priority=priority,
            enabled=bool(self.rule_enabled_var.get()),
        )

    def _add_rule(self) -> None:
        try:
            rule = self._build_rule_from_form()
        except ValueError as exc:
            messagebox.showerror("Geçersiz Kural", str(exc))
            return
        new_rules = [*self._active_rules(), rule]
        self._replace_active_rules(new_rules)
        self._mark_dirty()
        self._refresh_rules_tree()

    def _update_rule(self) -> None:
        idx = self._selected_rule_index()
        if idx is None:
            return
        try:
            rule = self._build_rule_from_form()
        except ValueError as exc:
            messagebox.showerror("Geçersiz Kural", str(exc))
            return
        new_rules = list(self._active_rules())
        new_rules[idx] = rule
        self._replace_active_rules(new_rules)
        self._mark_dirty()
        self._refresh_rules_tree()

    def _delete_rule(self) -> None:
        idx = self._selected_rule_index()
        if idx is None:
            return
        new_rules = list(self._active_rules())
        del new_rules[idx]
        self._replace_active_rules(new_rules)
        self._mark_dirty()
        self._refresh_rules_tree()

    def _toggle_rule(self) -> None:
        idx = self._selected_rule_index()
        if idx is None:
            return
        new_rules = list(self._active_rules())
        new_rules[idx] = replace(new_rules[idx], enabled=not new_rules[idx].enabled)
        self._replace_active_rules(new_rules)
        self._mark_dirty()
        self._refresh_rules_tree()

    def _move_rule(self, delta: int) -> None:
        idx = self._selected_rule_index()
        if idx is None:
            return
        new_idx = idx + delta
        rules = self._active_rules()
        if 0 <= new_idx < len(rules):
            new_rules = list(rules)
            new_rules[idx], new_rules[new_idx] = new_rules[new_idx], new_rules[idx]
            self._replace_active_rules(new_rules)
            self._mark_dirty()
            self._refresh_rules_tree()
            self.rules_tree.selection_set(str(new_idx))

    def _save_rules_config(self) -> bool:
        mode_label = "Canavar kuralları" if self.config.farm_mode == "monster" else "Metin kuralları"
        try:
            new_safety = replace(self.config.safety, allow_unlabeled_glow=bool(self.allow_glow_var.get()))
            candidate = replace(self.config, safety=new_safety)
            self.storage.save_config(candidate)
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showerror("Kayıt Hatası", f"{mode_label} kaydedilemedi:\n{exc}")
            return False
        self.config = candidate
        self._dirty_config = False
        self._apply_live_config_if_running()
        self.status_var.set(f"{mode_label} kaydedildi.")
        messagebox.showinfo("Kaydedildi", f"{mode_label} config.json içine kaydedildi.")
        return True

    def _apply_live_config_if_running(self) -> None:
        with self._runner_lock:
            runner = self._runner
        if runner is not None:
            runner.apply_live_config(self.config)

    # ── Combat / Settings Handlers ──────────────────────────────────────────
    def _browse_yolo(self) -> None:
        path = filedialog.askopenfilename(title="YOLO Model Seç", filetypes=[("PyTorch Weights", "*.pt"), ("All", "*.*")])
        if not path:
            return
        try:
            model = Path(path).resolve()
            # Keep model references relative to one of the existing search roots.
            for root in (self.storage.data_dir.resolve(), REPO_ROOT):
                if model.is_relative_to(root):
                    self.combat_vars["yolo_model_path"].set(model.relative_to(root).as_posix())
                    return
            models = self.storage.data_dir / "models"
            models.mkdir(exist_ok=True)
            destination = models / model.name
            if destination.exists():
                destination = models / f"{model.stem}_{uuid4().hex[:8]}{model.suffix}"
            shutil.copy2(model, destination)
            self.combat_vars["yolo_model_path"].set(f"models/{destination.name}")
        except OSError as exc:
            messagebox.showerror("Model kopyalanamadı", str(exc))

    def _parse_and_validate_combat_form(
        self,
    ) -> tuple[CombatConfig, PatrolConfig, SafetyConfig, dict[str, Any]]:
        v = self.combat_vars
        hp_pot_key = _validate_key_expr(str(v["hp_pot_key"].get()), "HP İksir Tuşu")
        hp_pot_backup_raw = _validate_key_expr(
            str(v["hp_pot_backup_key"].get()), "Yedek HP İksir Tuşu", allow_empty=True
        )
        sp_pot_key = _validate_key_expr(str(v["sp_pot_key"].get()), "SP İksir Tuşu")
        skill_keys = _validate_key_list(str(v["skill_keys"].get()), "Beceri Tuşları")
        buff_keys = _validate_key_list(str(v["buff_keys"].get()), "Buff Tuşları")
        mount_toggle_key = _validate_key_expr(
            str(v["mount_toggle_key"].get()), "Binek Tuşu", allow_combo=True
        )
        cape_key = _validate_key_expr(
            str(v["cape_key"].get()), "Pelerin Tuşu", allow_combo=True
        )
        cape_interval_sec = _parse_float(
            str(v["cape_interval_sec"].get()), "Pelerin Aralığı (sn)", min_val=0.0, strict_min=True
        )
        loot_key = _validate_key_expr(str(v["loot_key"].get()), "Toplama Tuşu")
        camera_left_key = _validate_key_expr(str(v["camera_left_key"].get()), "Sol Kamera Tuşu")
        camera_right_key = _validate_key_expr(str(v["camera_right_key"].get()), "Sağ Kamera Tuşu")
        nameplate_raw = _validate_key_expr(
            str(v["nameplate_hold_key"].get()), "İsim Etiketi Tuşu", allow_empty=True
        )
        emergency_stop_key = _validate_key_expr(
            str(v["emergency_stop_key"].get()), "Acil Durdurma Tuşu"
        )
        pause_key = _validate_key_expr(str(v["pause_key"].get()), "Duraklatma Tuşu")

        if canonical_key_name(emergency_stop_key) == canonical_key_name(pause_key):
            raise ValueError(
                f"Acil durdurma ve duraklatma tuşları aynı olamaz ({canonical_key_name(pause_key)})."
            )

        new_combat = replace(
            self.config.combat,
            hp_pot_enabled=bool(v["hp_pot_enabled"].get()),
            hp_pot_key=hp_pot_key,
            hp_pot_threshold=_parse_float(str(v["hp_pot_threshold"].get()), "HP İksir Eşiği", min_val=0.0, max_val=100.0),
            hp_pot_backup_key=hp_pot_backup_raw or None,
            sp_pot_enabled=bool(v["sp_pot_enabled"].get()),
            sp_pot_key=sp_pot_key,
            sp_pot_threshold=_parse_float(str(v["sp_pot_threshold"].get()), "SP İksir Eşiği", min_val=0.0, max_val=100.0),
            skills_enabled=bool(v["skills_enabled"].get()),
            skill_keys=skill_keys,
            skill_interval_sec=_parse_float(str(v["skill_interval_sec"].get()), "Beceri Aralığı", min_val=0.0, strict_min=True),
            buffs_enabled=bool(v["buffs_enabled"].get()),
            buff_keys=buff_keys,
            buff_interval_sec=_parse_float(str(v["buff_interval_sec"].get()), "Buff Aralığı", min_val=0.0, strict_min=True),
            buff_dismount_required=bool(v["buff_dismount_required"].get()),
            mount_toggle_key=mount_toggle_key,
            cape_enabled=bool(v["cape_enabled"].get()),
            cape_key=cape_key,
            cape_interval_sec=cape_interval_sec,
            loot_enabled=bool(v["loot_enabled"].get()),
            loot_key=loot_key,
            loot_periodic_sec=_parse_float(str(v["loot_periodic_sec"].get()), "Periyodik Toplama", min_val=0.0),
            loot_post_kill_delay_sec=_parse_float(
                str(v["loot_post_kill_delay_sec"].get()), "Kesim Sonrası Toplama Gecikmesi", min_val=0.0
            ),
            attack_mode=str(v["attack_mode"].get()),  # type: ignore[arg-type]
            deselect_mode=str(v["deselect_mode"].get()),  # type: ignore[arg-type]
            mounted=bool(v["mounted"].get()),
        )

        new_patrol = replace(
            self.config.patrol,
            camera_rotate_mode=str(v["camera_rotate_mode"].get()),  # type: ignore[arg-type]
            camera_left_key=camera_left_key,
            camera_right_key=camera_right_key,
            continuous_walk=bool(v["continuous_walk"].get()),
            nameplate_hold_key=nameplate_raw or None,
            patrol_stuck_sec=_parse_float(
                str(v["patrol_stuck_sec"].get()),
                "Takılma Algılama Süresi",
                min_val=0.4,
                max_val=15.0,
            ),
        )

        new_safety = replace(
            self.config.safety,
            critical_hp_pause_pct=_parse_float(
                str(v["critical_hp_pause_pct"].get()), "Kritik HP (%)", min_val=0.0, max_val=100.0
            ),
            mouse_takeover_px=_parse_int(str(v["mouse_takeover_px"].get()), "Fare Müdahale Eşiği", min_val=0),
            freeze_sec=_parse_float(str(v["freeze_sec"].get()), "Donma Süresi", min_val=0.0, strict_min=True),
            beep_on_alert=bool(v["beep_on_alert"].get()),
            emergency_stop_key=emergency_stop_key,
            pause_key=pause_key,
            gm_alert_pause=bool(v["gm_alert_pause"].get()),
            whisper_alert_pause=bool(v["whisper_alert_pause"].get()),
            max_consecutive_losses=_parse_int(
                str(v["max_consecutive_losses"].get()), "Maks. Ardışık Hedef Kaybı", min_val=1
            ),
        )

        yolo_val = str(v["yolo_model_path"].get()).strip()
        app_overrides: dict[str, Any] = {
            "capture_mode": str(v["capture_mode"].get()),
            "dataset_harvest_enabled": bool(v["dataset_harvest_enabled"].get()),
            "yolo_model_path": yolo_val or None,
            "min_target_confidence": _parse_float(str(v["min_target_confidence"].get()), "Hedef güveni", min_val=0.0, max_val=1.0),
        }
        # Validate candidate AppConfig eagerly before returning.
        replace(self.config, combat=new_combat, patrol=new_patrol, safety=new_safety, **app_overrides)
        return (new_combat, new_patrol, new_safety, app_overrides)

    def _save_combat_config(self) -> bool:
        try:
            new_combat, new_patrol, new_safety, app_overrides = self._parse_and_validate_combat_form()
            candidate = replace(
                self.config,
                combat=new_combat,
                patrol=new_patrol,
                safety=new_safety,
                **app_overrides,
            )
            self.storage.save_config(candidate)
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showerror("Geçersiz Ayar", str(exc))
            return False

        self.config = candidate
        self._dirty_config = False
        self._apply_live_config_if_running()
        self.status_var.set("Savaş ve sistem ayarları kaydedildi.")
        messagebox.showinfo("Kaydedildi", "Savaş ve arama ayarları kaydedildi.")
        return True

    def _on_cape_toggle(self) -> None:
        enabled = bool(self.cape_enabled_var.get())
        if enabled:
            try:
                cape_key = _validate_key_expr(
                    str(self.combat_vars["cape_key"].get()), "Pelerin Tuşu", allow_combo=True
                )
                cape_interval = _parse_float(
                    str(self.combat_vars["cape_interval_sec"].get()),
                    "Pelerin Aralığı (sn)",
                    min_val=0.0,
                    strict_min=True,
                )
            except ValueError as exc:
                self.cape_enabled_var.set(False)
                messagebox.showerror("Geçersiz Ayar", str(exc))
                return
            new_combat = replace(
                self.config.combat,
                cape_enabled=True,
                cape_key=cape_key,
                cape_interval_sec=cape_interval,
            )
        else:
            new_combat = replace(self.config.combat, cape_enabled=False)

        candidate = replace(self.config, combat=new_combat)
        self.config = candidate
        try:
            self.storage.save_config(candidate)
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("Failed to persist cape settings: %s", exc)
            self._mark_dirty()
        self._apply_live_config_if_running()
        if new_combat.cape_enabled:
            self.status_var.set(
                f"Otomatik pelerin açık ({new_combat.cape_key} / {new_combat.cape_interval_sec:g} sn)"
            )
        else:
            self.status_var.set("Otomatik pelerin kapatıldı.")

    def _sync_cape_fields_if_enabled(self, _event: Any = None) -> None:
        if not bool(self.cape_enabled_var.get()):
            return
        try:
            cape_key = _validate_key_expr(
                str(self.combat_vars["cape_key"].get()), "Pelerin Tuşu", allow_combo=True
            )
            cape_interval = _parse_float(
                str(self.combat_vars["cape_interval_sec"].get()),
                "Pelerin Aralığı (sn)",
                min_val=0.0,
                strict_min=True,
            )
        except ValueError:
            return
        if (
            self.config.combat.cape_enabled
            and cape_key == self.config.combat.cape_key
            and cape_interval == self.config.combat.cape_interval_sec
        ):
            return
        candidate = replace(
            self.config,
            combat=replace(
                self.config.combat,
                cape_enabled=True,
                cape_key=cape_key,
                cape_interval_sec=cape_interval,
            ),
        )
        self.config = candidate
        try:
            self.storage.save_config(candidate)
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("Failed to persist cape settings: %s", exc)
            self._mark_dirty()
        self._apply_live_config_if_running()
        self.status_var.set(f"Otomatik pelerin güncellendi ({cape_key} / {cape_interval:g} sn)")

    # ── Routes Handlers ─────────────────────────────────────────────────────
    def _on_route_loop_change(self) -> None:
        loop_mode = str(self.route_loop_var.get()).strip()
        if loop_mode not in ("ping_pong", "loop"):
            return
        if loop_mode == self.config.patrol.route_loop_mode:
            return
        candidate = replace(
            self.config,
            patrol=replace(self.config.patrol, route_loop_mode=loop_mode),  # type: ignore[arg-type]
        )
        self.config = candidate
        try:
            self.storage.save_config(candidate)
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("Failed to persist route_loop_mode=%s: %s", loop_mode, exc)
            self._mark_dirty()
        self._apply_live_config_if_running()
        label = "Gidiş-Dönüş" if loop_mode == "ping_pong" else "Döngü"
        self.status_var.set(f"Rota dönüş modu: {label}")
        self._redraw_route_canvas()

    def _toggle_route_recording(self) -> None:
        if self._route_recording:
            self._stop_route_recording()
            return
        try:
            min_step = _parse_int(self.route_step_var.get(), "Adım", min_val=5)
        except ValueError as exc:
            messagebox.showwarning("Uyarı", str(exc))
            return
        self._route_rec_stop.clear()
        with self._route_rec_lock:
            self._route_rec_queue.clear()
            self._route_rec_last_coord = self._latest_coords
            self._route_rec_error = None
        seed = list(self._draft_waypoints)
        self._route_recording = True
        self.route_rec_btn.configure(text="Kaydı Durdur", style="Stop.TButton")
        self.route_rec_status_var.set(
            f"KAYIT AÇIK — Alfa2'de WASD ile yürüyün ({len(seed)} nokta)"
        )
        self._route_rec_thread = threading.Thread(
            target=self._route_rec_worker,
            args=(float(min_step), seed),
            daemon=True,
            name="route-recorder",
        )
        self._route_rec_thread.start()

    def _stop_route_recording(self) -> None:
        self._route_rec_stop.set()
        thread = self._route_rec_thread
        self._route_rec_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        was_recording = self._route_recording
        self._route_recording = False
        if hasattr(self, "route_rec_btn") and not self._closed:
            try:
                self.route_rec_btn.configure(text="WASD ile Rota Kaydet", style="Start.TButton")
                if was_recording:
                    self.route_rec_status_var.set(
                        f"Kayıt durduruldu — {len(self._draft_waypoints)} nokta hazır. Kaydedip aktif edebilirsiniz."
                    )
            except Exception:
                pass

    def _route_rec_worker(self, min_step: float, seed: list[tuple[int, int]]) -> None:
        from farmbot.capture import FrameCapture
        from farmbot.navigation import RouteRecorder
        from farmbot.vision.hud import HudReader
        from farmbot.vision.ocr import DualOCREngine

        recorder = RouteRecorder(min_step_dist=min_step)
        recorder.reset(seed)
        capture: FrameCapture | None = None
        ocr: DualOCREngine | None = None
        hud_reader: HudReader | None = None
        try:
            while not self._route_rec_stop.is_set():
                coords: tuple[int, int] | None = None
                with self._runner_lock:
                    runner_active = self._runner is not None
                if runner_active:
                    coords = self._latest_coords
                else:
                    if capture is None:
                        capture = FrameCapture(
                            self.window,
                            capture_mode=self.config.capture_mode,
                        )
                        ocr = DualOCREngine(use_gpu=False)
                        profile = self.base_profile.apply_overrides(self.machine.get("roi_overrides", self.config.roi_overrides))
                        hud_reader = HudReader(profile, ocr_engine=ocr)
                    geom = self.window.geometry()
                    if geom is not None and not geom.minimized:
                        frame = capture.grab()
                        if frame is not None and hud_reader is not None:
                            coords = hud_reader.read_coords_only(frame.image_bgr)
                if coords is not None:
                    added = recorder.feed(coords)
                    with self._route_rec_lock:
                        self._route_rec_last_coord = coords
                        if added is not None:
                            self._route_rec_queue.append(added)
                self._route_rec_stop.wait(0.35)
        except Exception as exc:
            logger.warning("Route recorder worker stopped with error: %s", exc)
            with self._route_rec_lock:
                self._route_rec_error = str(exc)
        finally:
            if capture is not None:
                try:
                    capture.close()
                except Exception:
                    pass
            if ocr is not None:
                try:
                    ocr.close()
                except Exception:
                    pass

    def _drain_route_recorder(self) -> None:
        if not self._route_recording and not self._route_rec_queue and self._route_rec_error is None:
            return
        with self._route_rec_lock:
            new_pts = list(self._route_rec_queue)
            self._route_rec_queue.clear()
            last_coord = self._route_rec_last_coord
            rec_err = self._route_rec_error
            self._route_rec_error = None
        if rec_err is not None:
            self._stop_route_recording()
            self.route_rec_status_var.set(f"Kayıt hatası: {rec_err}")
            return
        changed = False
        for pt in new_pts:
            if not self._draft_waypoints or self._draft_waypoints[-1] != pt:
                self._draft_waypoints.append(pt)
                changed = True
        if last_coord is not None:
            self._latest_coords = last_coord
        if changed:
            self._refresh_waypoints_list()
        elif self._route_recording and last_coord is not None:
            self._redraw_route_canvas()
        if self._route_recording:
            coord_txt = f"({last_coord[0]}, {last_coord[1]})" if last_coord is not None else "bekleniyor..."
            self.route_rec_status_var.set(
                f"KAYIT AÇIK — Alfa2'de WASD ile yürüyün | Konum: {coord_txt} | {len(self._draft_waypoints)} nokta"
            )

    def _redraw_route_canvas(self) -> None:
        canvas = getattr(self, "route_canvas", None)
        if canvas is None:
            return
        canvas.delete("all")
        w = max(120, int(canvas.winfo_width() or 300))
        h = max(120, int(canvas.winfo_height() or 240))
        if w <= 1:
            w = 300
        if h <= 1:
            h = 240

        pts = list(self._draft_waypoints)
        all_pts = list(pts)
        if self._latest_coords is not None:
            all_pts.append((int(self._latest_coords[0]), int(self._latest_coords[1])))

        if all_pts:
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            cx = (min(xs) + max(xs)) / 2.0
            cy = (min(ys) + max(ys)) / 2.0
            span = max(float(max(xs) - min(xs)), float(max(ys) - min(ys)), 160.0) * 1.25
        else:
            cx, cy, span = 500.0, 350.0, 320.0

        min_x = cx - span / 2.0
        max_x = cx + span / 2.0
        min_y = cy - span / 2.0
        max_y = cy + span / 2.0
        self._route_canvas_bounds = (min_x, min_y, max_x, max_y)

        pad = 20.0
        usable_w = max(20.0, w - 2.0 * pad)
        usable_h = max(20.0, h - 2.0 * pad)

        def _to_canvas(mx: float, my: float) -> tuple[float, float]:
            px = pad + ((mx - min_x) / max(1.0, max_x - min_x)) * usable_w
            py = pad + ((my - min_y) / max(1.0, max_y - min_y)) * usable_h
            return (px, py)

        # Subtle grid
        for i in range(1, 4):
            gx = pad + usable_w * (i / 4.0)
            gy = pad + usable_h * (i / 4.0)
            canvas.create_line(gx, pad, gx, h - pad, fill="#1c222e", dash=(2, 4))
            canvas.create_line(pad, gy, w - pad, gy, fill="#1c222e", dash=(2, 4))

        # Polyline segments
        if len(pts) >= 2:
            for i in range(len(pts) - 1):
                x1, y1 = _to_canvas(pts[i][0], pts[i][1])
                x2, y2 = _to_canvas(pts[i + 1][0], pts[i + 1][1])
                canvas.create_line(x1, y1, x2, y2, fill="#38bdf8", width=2, arrow="last", arrowshape=(7, 9, 3))
            if self.route_loop_var.get() == "loop" and len(pts) >= 3:
                x1, y1 = _to_canvas(pts[-1][0], pts[-1][1])
                x2, y2 = _to_canvas(pts[0][0], pts[0][1])
                canvas.create_line(x1, y1, x2, y2, fill="#64748b", width=1, dash=(4, 4), arrow="last")

        # Waypoint dots + index labels
        for idx, (mx, my) in enumerate(pts, start=1):
            px, py = _to_canvas(mx, my)
            if idx == 1:
                color = _ACCENT_GREEN
            elif idx == len(pts):
                color = _ACCENT_RED
            else:
                color = "#38bdf8"
            canvas.create_oval(px - 4, py - 4, px + 4, py + 4, fill=color, outline="#ffffff", width=1)
            canvas.create_text(px + 8, py - 7, text=str(idx), fill=_FG_TEXT, font=("Segoe UI", 8))

        # Live player coordinate marker
        if self._latest_coords is not None:
            px, py = _to_canvas(self._latest_coords[0], self._latest_coords[1])
            canvas.create_oval(px - 5, py - 5, px + 5, py + 5, fill=_ACCENT_AMBER, outline="#000000", width=1)

    def _on_route_canvas_click(self, event: tk.Event) -> None:
        canvas = getattr(self, "route_canvas", None)
        if canvas is None:
            return
        w = max(120, int(canvas.winfo_width() or 300))
        h = max(120, int(canvas.winfo_height() or 240))
        if w <= 1:
            w = 300
        if h <= 1:
            h = 240
        pad = 20.0
        usable_w = max(20.0, w - 2.0 * pad)
        usable_h = max(20.0, h - 2.0 * pad)
        min_x, min_y, max_x, max_y = self._route_canvas_bounds
        rx = max(0.0, min(1.0, (float(event.x) - pad) / usable_w))
        ry = max(0.0, min(1.0, (float(event.y) - pad) / usable_h))
        mx = max(1, min(9999, int(round(min_x + rx * (max_x - min_x)))))
        my = max(1, min(9999, int(round(min_y + ry * (max_y - min_y)))))
        self._draft_waypoints.append((mx, my))
        self._refresh_waypoints_list()

    def _on_route_canvas_right_click(self, _event: tk.Event) -> None:
        if self._draft_waypoints:
            self._draft_waypoints.pop()
            self._refresh_waypoints_list()

    def _save_route_pattern(self) -> bool:
        pattern = str(self.route_pattern_var.get()).strip() or "free_roam"
        try:
            radius = _parse_int(self.route_radius_var.get(), "Yarıçap", min_val=20)
            new_patrol = replace(self.config.patrol, route_pattern=pattern, route_radius=radius)  # type: ignore[arg-type]
            candidate = replace(self.config, patrol=new_patrol)
            self.storage.save_config(candidate)
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showwarning("Uyarı", str(exc))
            return False

        self.config = candidate
        self._dirty_config = False
        with self._runner_lock:
            runner = self._runner
        if runner is not None:
            runner.apply_live_config(self.config)
            if pattern in _GEOMETRIC_PATTERNS and self._latest_coords is not None:
                runner.regenerate_route(self._latest_coords, pattern=pattern)
        self.status_var.set(f"Rota deseni kaydedildi: {pattern} (r={radius})")
        messagebox.showinfo("Kaydedildi", f"Rota deseni kaydedildi: {pattern} (r={radius})")
        return True

    def _generate_preview_route(self) -> None:
        from farmbot.navigation import generate_exploration_route

        pattern = str(self.route_pattern_var.get()).strip() or "free_roam"
        gen_pattern = pattern if pattern in _GEOMETRIC_PATTERNS else "random_roam"
        try:
            radius = _parse_int(self.route_radius_var.get(), "Yarıçap", min_val=20)
        except ValueError as exc:
            messagebox.showwarning("Uyarı", str(exc))
            return
        anchor = self._latest_coords if self._latest_coords is not None else (500, 350)
        pts = generate_exploration_route(gen_pattern, anchor, radius=radius)
        self._draft_waypoints = pts
        self.route_name_var.set(f"{gen_pattern}_{anchor[0]}_{anchor[1]}")
        self._refresh_waypoints_list()
        # Preview is strictly read-only: never mutate self._runner or call regenerate_route().

    def _refresh_routes_list(self) -> None:
        self._route_records = self.storage.list_routes(self.config.active_map)
        self.routes_listbox.delete(0, "end")
        active_id = self.config.patrol.active_route_id
        for rec in self._route_records:
            mark = "★ " if rec["id"] == active_id else ""
            self.routes_listbox.insert("end", f"{mark}#{rec['id']} {rec['name']} ({len(rec['waypoints'])})")

    def _on_route_select(self, _event: Any) -> None:
        sel = self.routes_listbox.curselection()
        if not sel:
            return
        rec = self._route_records[sel[0]]
        self.route_name_var.set(rec["name"])
        self._draft_waypoints = [(int(x), int(y)) for x, y in rec["waypoints"]]
        self._refresh_waypoints_list()

    def _refresh_waypoints_list(self) -> None:
        self.waypoints_listbox.delete(0, "end")
        for idx, (x, y) in enumerate(self._draft_waypoints, start=1):
            self.waypoints_listbox.insert("end", f"{idx}. ({x}, {y})")
        self._redraw_route_canvas()

    def _add_current_coord_waypoint(self) -> None:
        if self._latest_coords is None:
            messagebox.showinfo("Bilgi", "Canlı HUD koordinatı okunamadı.")
            return
        pt = (int(self._latest_coords[0]), int(self._latest_coords[1]))
        if self._draft_waypoints and self._draft_waypoints[-1] == pt:
            self.status_var.set(f"Aynı koordinat zaten son nokta: ({pt[0]}, {pt[1]})")
            return
        self._draft_waypoints.append(pt)
        self._refresh_waypoints_list()

    def _remove_draft_waypoint(self) -> None:
        sel = self.waypoints_listbox.curselection()
        if not sel:
            return
        del self._draft_waypoints[sel[0]]
        self._refresh_waypoints_list()

    def _clear_draft_waypoints(self) -> None:
        self._draft_waypoints.clear()
        self._refresh_waypoints_list()

    def _save_new_route(self) -> None:
        if self._route_recording:
            self._stop_route_recording()
        name = self.route_name_var.get().strip() or "Rota"
        if not self._draft_waypoints:
            messagebox.showwarning("Uyarı", "En az bir koordinat ekleyin.")
            return
        loop_mode = str(self.route_loop_var.get()).strip()
        if loop_mode not in ("ping_pong", "loop"):
            loop_mode = "ping_pong"
        try:
            route_id = self.storage.save_route(self.config.active_map, name, self._draft_waypoints)
            candidate = replace(
                self.config,
                patrol=replace(
                    self.config.patrol,
                    active_route_id=route_id,
                    route_pattern="saved",
                    route_loop_mode=loop_mode,  # type: ignore[arg-type]
                ),
            )
            self.storage.save_config(candidate)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Hata", f"Rota kaydedilemedi:\n{exc}")
            return
        self.config = candidate
        self.route_pattern_var.set("saved")
        self._apply_live_config_if_running()
        self._refresh_routes_list()
        loop_label = "Gidiş-Dönüş" if loop_mode == "ping_pong" else "Döngü"
        self.status_var.set(f"Aktif rota kaydedildi: {name} ({len(self._draft_waypoints)} nokta, {loop_label})")

    def _set_active_route(self) -> None:
        sel = self.routes_listbox.curselection()
        if not sel:
            return
        loop_mode = str(self.route_loop_var.get()).strip()
        if loop_mode not in ("ping_pong", "loop"):
            loop_mode = self.config.patrol.route_loop_mode
        try:
            route_id = int(self._route_records[sel[0]]["id"])
            candidate = replace(
                self.config,
                patrol=replace(
                    self.config.patrol,
                    active_route_id=route_id,
                    route_pattern="saved",
                    route_loop_mode=loop_mode,  # type: ignore[arg-type]
                ),
            )
            self.storage.save_config(candidate)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Hata", f"Aktif rota kaydedilemedi:\n{exc}")
            return
        self.config = candidate
        self.route_pattern_var.set("saved")
        self._apply_live_config_if_running()
        self._refresh_routes_list()
        self.status_var.set(f"Aktif rota seçildi: #{route_id} (saved)")

    def _delete_selected_route(self) -> None:
        sel = self.routes_listbox.curselection()
        if not sel:
            return
        rid = int(self._route_records[sel[0]]["id"])
        self.storage.delete_route(rid)
        if self.config.patrol.active_route_id == rid:
            candidate = replace(
                self.config,
                patrol=replace(self.config.patrol, active_route_id=None),
            )
            try:
                self.storage.save_config(candidate)
            except (ValueError, OSError) as exc:
                messagebox.showerror("Hata", f"Ayarlar kaydedilemedi:\n{exc}")
                self._refresh_routes_list()
                return
            self.config = candidate
        self._apply_live_config_if_running()
        self._refresh_routes_list()

    # ── Calibration Handlers ────────────────────────────────────────────────
    def _build_hardware_tab(self) -> None:
        panel = ttk.Frame(self.tab_hardware, padding=10)
        panel.pack(fill="both", expand=True)
        controls = ttk.Frame(panel)
        controls.pack(fill="x", pady=(0, 8))
        self.hardware_profile_var = tk.StringVar(value={
            "auto": "Otomatik", "low": "Düşük", "balanced": "Dengeli", "high": "Yüksek",
        }.get(self.machine.get("profile", "auto"), "Otomatik"))
        ttk.Label(controls, text="Performans profili").pack(side="left")
        choice = ttk.Combobox(controls, state="readonly", textvariable=self.hardware_profile_var,
                              values=("Otomatik", "Düşük", "Dengeli", "Yüksek"), width=11)
        choice.pack(side="left", padx=6)
        choice.bind("<<ComboboxSelected>>", self._save_hardware_profile)
        ttk.Button(controls, text="Uyumluluk Testi", command=self._test_hardware).pack(side="left", padx=6)
        ttk.Button(controls, text="Yeniden Kalibre Et",
                   command=lambda: self._recalibrate(select_tab=True)).pack(side="left")
        self.active_hardware_var = tk.StringVar(value="Görüntü işleme beklemede")
        ttk.Label(panel, textvariable=self.active_hardware_var).pack(anchor="w", pady=(0, 8))
        results = ttk.Frame(panel)
        results.pack(fill="both", expand=True)
        self.hardware_output = tk.Text(results, wrap="word", height=12, state="disabled",
                                       background=_BG_INPUT, foreground=_FG_TEXT)
        scrollbar = ttk.Scrollbar(results, command=self.hardware_output.yview)
        scrollbar.pack(side="right", fill="y")
        self.hardware_output.configure(yscrollcommand=scrollbar.set)
        self.hardware_output.pack(side="left", fill="both", expand=True)
        manager = HardwareCompatibilityManager()
        self._write_hardware_report([f"{manager.cores} mantıksal CPU · {manager.ram_mb} MiB RAM",
                                     "GPU, sürücü ve çıkarım sonuçları için Uyumluluk Testi’ni çalıştırın."])

    def _write_hardware_report(self, lines: list[str]) -> None:
        self.hardware_output.configure(state="normal")
        self.hardware_output.delete("1.0", "end")
        self.hardware_output.insert("1.0", "\n".join(lines))
        self.hardware_output.configure(state="disabled")

    def _save_hardware_profile(self, _event: tk.Event) -> None:
        key = {"Otomatik": "auto", "Düşük": "low", "Dengeli": "balanced", "Yüksek": "high"}[
            self.hardware_profile_var.get()]
        self.storage.update_machine_settings(profile=key)
        self.machine["profile"] = key
        self.status_var.set("Performans profili kaydedildi. Sonraki başlatmada uygulanacak.")

    def _test_hardware(self) -> None:
        if self._checking_hardware or self._starting:
            return
        with self._runner_lock:
            if self._runner is not None and self._runner.is_running():
                self.status_var.set("Uyumluluk testi için çalışan oturumu durdurun.")
                return
        self._checking_hardware = True
        self._set_start_buttons_enabled(False)
        self._write_hardware_report(["Model ve görüntü işleme testi çalışıyor…"])
        config = self.config
        data_dir = self.storage.data_dir
        profile = self.machine.get("profile", "auto")

        def worker() -> None:
            manager = HardwareCompatibilityManager(profile)
            try:
                weights = resolve_model_path(config.yolo_model_path or "models/metin_yolo_best.pt", data_dir)
                manager.prepare(weights, resolve_model_path(config.lightweight_model_path, data_dir),
                                missing_model=weights is None, verify_alternatives=True)
                report = manager.report(inventory=True)
                lines = [f"{report['cpu']} · {report['logical_cpus']} mantıksal CPU · {report['ram_mb']} MiB RAM"]
                for adapter in report["adapters"]:
                    lines.append(f"{adapter.get('Name')} · sürücü {adapter.get('DriverVersion')} · "
                                 f"aygıt durumu {adapter.get('ConfigManagerErrorCode')}")
                for display in report["monitors"]:
                    lines.append(f"Monitör · {display['width']} × {display['height']} · "
                                 f"({display['left']}, {display['top']})")
                lines.append(f"PyTorch CUDA çalışma zamanı · {report['pytorch_cuda_runtime'] or '--'}")
                for attempt in report["attempts"]:
                    detail = f"{attempt['ms']:.1f} ms · {attempt.get('adapter', '')}" if "ms" in attempt else attempt["detail"]
                    lines.append(f"{attempt['backend']} · {attempt['status']} · {detail}")
                decision = report["decision"]
                lines.append(f"Test seçimi · {decision['mode']} / {decision['yolo_device']} · {report['profile']['name']}")
                if decision["warning"]:
                    lines.append(decision["warning"])
                ocr = report["windows_ocr"]
                lines.append(f"Windows OCR · {ocr.get('language') or ocr.get('error')}")
                lines.extend(f"{name} · {version}" for name, version in report["dependencies"].items())
            except Exception as exc:
                lines = [f"Uyumluluk testi tamamlanamadı · {exc}"]
            finally:
                manager.close()
            self._results.put(lambda: self._finish_hardware_test(lines))

        threading.Thread(target=worker, name="farmbot-hardware-check", daemon=True).start()

    def _finish_hardware_test(self, lines: list[str]) -> None:
        self._checking_hardware = False
        self._set_start_buttons_enabled(True)
        self._write_hardware_report(lines)

    def _first_calibration(self) -> None:
        if not self._closed and not self.machine.get("calibration") and not self._starting:
            self._recalibrate(select_tab=True, automatic=True)

    def _recalibrate(self, *, select_tab: bool = False, automatic: bool = False) -> None:
        if self._capturing_calibration:
            return
        with self._runner_lock:
            if self._runner is not None and self._runner.mode == "run" and self._runner.is_running():
                self.status_var.set("Kalibrasyon için canlı oturumu durdurun.")
                return
        geom = self.window.geometry()
        if geom is None or geom.minimized:
            if not automatic:
                self.status_var.set("Kalibrasyon için oyun penceresini açın.")
            return
        if select_tab:
            self.notebook.select(self.tab_calibration)
        self._capturing_calibration = True
        self.status_var.set("Kalibrasyon karesi alınıyor…")
        capture_mode = self.config.capture_mode
        window = self.window

        def worker() -> None:
            from farmbot.capture import FrameCapture

            capture = FrameCapture(window, capture_mode=capture_mode)
            captured = None
            try:
                captured = capture.grab()
            except Exception:
                logger.exception("Kalibrasyon karesi alınamadı")
            finally:
                capture.close()
                self._results.put(lambda: self._finish_calibration(captured))

        threading.Thread(target=worker, name="farmbot-calibration", daemon=True).start()

    def _finish_calibration(self, captured) -> None:
        self._capturing_calibration = False
        if captured is None:
            self.status_var.set("Kare alınamadı. Oyunu öne getirip kalibrasyonu tekrar deneyin.")
            return
        self._accept_calibration_frame(captured.image_bgr, captured.geometry)

    def _show_calibration_geometry(self, geometry: WindowGeometry) -> None:
        changed = self.machine.get("calibration") != geometry.calibration_key
        if self._last_displayed_geometry == geometry and changed == self._calibration_dirty:
            return
        self._last_displayed_geometry = geometry
        self._calibration_dirty = changed
        note = "\nPencere boyutu veya DPI değişti. Ölçümü yenileyin." if changed else ""
        self.calibration_geometry_var.set(
            f"{geometry.width} × {geometry.height} · DPI {geometry.dpi}/{geometry.monitor_dpi or geometry.dpi}\n"
            f"{monitor_name(geometry.monitor)} · ({geometry.client_x}, {geometry.client_y}){note}"
        )

    def _accept_calibration_frame(self, frame: np.ndarray, geometry: WindowGeometry) -> None:
        self._cal_frame_bgr = frame
        self._clear_pending_roi()
        key = geometry.calibration_key
        self.storage.update_machine_settings(calibration=key)
        self.machine["calibration"] = key
        self._show_calibration_geometry(geometry)
        self._redraw_calibration_canvas()
        self.status_var.set("Pencere ölçüldü. HUD bölgelerini kare üzerinde kontrol edin.")

    def _load_calibration_roi_list(self) -> None:
        self.roi_listbox.delete(0, "end")
        for name in self.base_profile.rois:
            self.roi_listbox.insert("end", name)

    def _selected_roi_name(self) -> str | None:
        sel = self.roi_listbox.curselection()
        if not sel:
            return None
        return str(self.roi_listbox.get(sel[0]))

    def _clear_pending_roi(self) -> None:
        self._pending_roi_rect = None
        self._drag_start = None
        if self._drag_rect_id is not None:
            try:
                self.cal_canvas.delete(self._drag_rect_id)
            except Exception:
                pass
            self._drag_rect_id = None

    def _on_roi_select(self, _event: Any) -> None:
        self._clear_pending_roi()
        self._redraw_calibration_canvas()

    def _clamp_frame_coords(self, x: float, y: float) -> tuple[int, int]:
        fw = max(1, int(self._cal_frame_w))
        fh = max(1, int(self._cal_frame_h))
        cx = max(0, min(fw, int(round(x))))
        cy = max(0, min(fh, int(round(y))))
        return (cx, cy)

    def _load_live_cal_frame(self) -> None:
        if self._latest_raw_frame is None:
            messagebox.showinfo("Bilgi", "Önce Test Modu ile bir kare yakalayın veya PNG yükleyin.")
            return
        self._cal_frame_bgr = self._latest_raw_frame.copy()
        self._clear_pending_roi()
        self._redraw_calibration_canvas()

    def _load_png_cal_frame(self) -> None:
        path = filedialog.askopenfilename(title="PNG Kare Seç", filetypes=[("PNG", "*.png"), ("Image", "*.jpg;*.bmp")])
        if not path:
            return
        try:
            raw = Path(path).read_bytes()
        except OSError as exc:
            messagebox.showerror("Hata", f"Dosya okunamadı:\n{exc}")
            return
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Hata", "Görüntü okunamadı.")
            return
        self._cal_frame_bgr = img
        self._clear_pending_roi()
        self._redraw_calibration_canvas()

    def _redraw_calibration_canvas(self) -> None:
        self.cal_canvas.delete("roi")
        if self._cal_frame_bgr is not None:
            self._draw_bgr_on_canvas(self.cal_canvas, self._cal_frame_bgr, _CAL_W, _CAL_H, is_cal=True)
            h, w = self._cal_frame_bgr.shape[:2]
            self._cal_frame_w = w
            self._cal_frame_h = h
        else:
            w, h = self.base_profile.ref_w, self.base_profile.ref_h
            self._cal_frame_w = w
            self._cal_frame_h = h
            self._cal_scale_x = w / float(_CAL_W)
            self._cal_scale_y = h / float(_CAL_H)

        roi_name = self._selected_roi_name()
        if not roi_name:
            return
        profile = self.base_profile.apply_overrides(self.machine.get("roi_overrides", self.config.roi_overrides))
        roi = profile.rois[roi_name]
        x1, y1, x2, y2 = resolve_roi(roi, w, h)
        self.roi_readout_var.set(f"{roi_name}\n({x1}, {y1}) -> ({x2}, {y2})\nw={x2-x1}, h={y2-y1}")
        cx1 = x1 / self._cal_scale_x
        cy1 = y1 / self._cal_scale_y
        cx2 = x2 / self._cal_scale_x
        cy2 = y2 / self._cal_scale_y
        self.cal_canvas.create_rectangle(cx1, cy1, cx2, cy2, outline=_ACCENT_GREEN, width=2, tags="roi")

    def _cal_drag_start(self, event: tk.Event) -> None:
        self._clear_pending_roi()
        self._drag_start = (int(event.x), int(event.y))

    def _cal_drag_move(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        sx, sy = self._drag_start
        ex, ey = int(event.x), int(event.y)
        if self._drag_rect_id is not None:
            self.cal_canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.cal_canvas.create_rectangle(
            sx, sy, ex, ey, outline=_ACCENT_BLUE, width=2, dash=(4, 2)
        )
        px1, py1 = self._clamp_frame_coords(min(sx, ex) * self._cal_scale_x, min(sy, ey) * self._cal_scale_y)
        px2, py2 = self._clamp_frame_coords(max(sx, ex) * self._cal_scale_x, max(sy, ey) * self._cal_scale_y)
        self.roi_readout_var.set(f"Yeni alan: ({px1}, {py1}) -> ({px2}, {py2})\nw={px2-px1}, h={py2-py1}")

    def _cal_drag_end(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        sx, sy = self._drag_start
        ex, ey = int(event.x), int(event.y)
        self._drag_start = None
        px1, py1 = self._clamp_frame_coords(min(sx, ex) * self._cal_scale_x, min(sy, ey) * self._cal_scale_y)
        px2, py2 = self._clamp_frame_coords(max(sx, ex) * self._cal_scale_x, max(sy, ey) * self._cal_scale_y)
        if px2 - px1 >= 4 and py2 - py1 >= 4:
            self._pending_roi_rect = (px1, py1, px2, py2)
        else:
            self._clear_pending_roi()

    def _save_roi_override(self) -> None:
        roi_name = self._selected_roi_name()
        if not roi_name or self._pending_roi_rect is None:
            messagebox.showinfo("Bilgi", "Önce bir ROI seçip fareyle yeni dikdörtgen çizin.")
            return
        x1, y1, x2, y2 = self._pending_roi_rect
        if x2 <= x1 or y2 <= y1:
            messagebox.showwarning("Uyarı", "Geçersiz ROI boyutu (genişlik ve yükseklik > 0 olmalı).")
            self._clear_pending_roi()
            return
        base_roi = self.base_profile.rois[roi_name]
        w = self._cal_frame_bgr.shape[1] if self._cal_frame_bgr is not None else self.base_profile.ref_w
        h = self._cal_frame_bgr.shape[0] if self._cal_frame_bgr is not None else self.base_profile.ref_h
        anchor_x = {
            "top_left": 0,
            "bottom_left": 0,
            "top_center": w // 2,
            "bottom_center": w // 2,
            "top_right": w,
            "bottom_right": w,
        }[base_roi.anchor]
        anchor_y = 0 if base_roi.anchor.startswith("top_") else h
        new_overrides = dict(self.machine.get("roi_overrides", self.config.roi_overrides))
        new_overrides[roi_name] = {
            "anchor": base_roi.anchor,
            "dx": x1 - anchor_x,
            "dy": y1 - anchor_y,
            "w": x2 - x1,
            "h": y2 - y1,
            "ref_w": w,
            "ref_h": h,
        }
        try:
            self.storage.update_machine_settings(roi_overrides=new_overrides)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Hata", f"ROI override kaydedilemedi:\n{exc}")
            return
        self.machine["roi_overrides"] = new_overrides
        self._clear_pending_roi()
        self._redraw_calibration_canvas()
        messagebox.showinfo("Kaydedildi", f"{roi_name} ölçümü kaydedildi. Sonraki başlatmada uygulanacak.")

    # ── Lifecycle ───────────────────────────────────────────────────────────
    def run(self) -> None:
        self.root.mainloop()

    def on_close(self) -> None:
        with self._runner_lock:
            if self._closed:
                return
            self._closed = True
            self._start_generation += 1
            self._starting = False
            start_thread = self._start_thread
            self._start_thread = None
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if start_thread is not None and start_thread is not threading.current_thread():
            start_thread.join(timeout=2.5)
        self._stop_route_recording()
        try:
            self._ensure_runner_stopped()
        finally:
            try:
                self.root.destroy()
            except Exception:
                pass
