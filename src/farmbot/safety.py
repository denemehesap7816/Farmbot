from __future__ import annotations

import ctypes
import logging
import math
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, Literal

from farmbot.config import SafetyConfig
from farmbot.window import Alfa2Window

logger = logging.getLogger(__name__)

SafetyEventKind = Literal[
    "emergency_stop",
    "pause_toggle",
    "mouse_takeover",
    "focus_lost",
    "minimized",
    "captcha",
    "death",
    "disconnect",
    "freeze",
    "critical_hp",
]

_POLL_INTERVAL_SEC = 0.02
_ACTIVE_CHECK_INTERVAL_SEC = 0.10

_VK_SPECIAL: dict[str, int] = {
    "BACKSPACE": 0x08,
    "TAB": 0x09,
    "ENTER": 0x0D,
    "SHIFT": 0x10,
    "CTRL": 0x11,
    "ALT": 0x12,
    "PAUSE": 0x13,
    "CAPSLOCK": 0x14,
    "ESC": 0x1B,
    "SPACE": 0x20,
    "PAGEUP": 0x21,
    "PAGEDOWN": 0x22,
    "END": 0x23,
    "HOME": 0x24,
    "LEFT": 0x25,
    "UP": 0x26,
    "RIGHT": 0x27,
    "DOWN": 0x28,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
    "NUMPAD0": 0x60,
    "NUMPAD1": 0x61,
    "NUMPAD2": 0x62,
    "NUMPAD3": 0x63,
    "NUMPAD4": 0x64,
    "NUMPAD5": 0x65,
    "NUMPAD6": 0x66,
    "NUMPAD7": 0x67,
    "NUMPAD8": 0x68,
    "NUMPAD9": 0x69,
    "DIVIDE": 0x6F,
    "NUMLOCK": 0x90,
    "LSHIFT": 0xA0,
    "RSHIFT": 0xA1,
    "LCTRL": 0xA2,
    "RCTRL": 0xA3,
    "LALT": 0xA4,
    "RALT": 0xA5,
    ";": 0xBA,
    "=": 0xBB,
    ",": 0xBC,
    "-": 0xBD,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
    "[": 0xDB,
    "\\": 0xDC,
    "]": 0xDD,
    "'": 0xDE,
}

_KEY_ALIASES: dict[str, str] = {
    "RETURN": "ENTER",
    "CONTROL": "CTRL",
    "LCTRL": "CTRL",
    "MENU": "ALT",
    "ESCAPE": "ESC",
    "ARROWLEFT": "LEFT",
    "ARROWUP": "UP",
    "ARROWRIGHT": "RIGHT",
    "ARROWDOWN": "DOWN",
    "PGUP": "PAGEUP",
    "PGDN": "PAGEDOWN",
    "INS": "INSERT",
    "DEL": "DELETE",
    "BACK": "BACKSPACE",
}

_USER32: ctypes.WinDLL | None = None
_BEEP_LOCK = threading.Lock()
_BEEPING = False


class DryRunViolationError(RuntimeError):
    """Raised when an input action is attempted while dry_run=True."""


class SafetyBlockError(RuntimeError):
    """Raised when an input action is blocked by watchdog or safe-zone guards."""


@dataclass(frozen=True)
class SafetyEvent:
    kind: SafetyEventKind
    message: str
    ts: float


def canonical_key_name(key: str) -> str:
    """Normalize a key name to its canonical uppercase identifier."""
    if not isinstance(key, str):
        raise ValueError(f"Unsupported key: {key!r}")
    if key == " ":
        return "SPACE"
    raw = key.strip().upper()
    if not raw:
        raise ValueError(f"Unsupported key: {key!r}")
    return _KEY_ALIASES.get(raw, raw)


def vk_code_for_key(key: str) -> int:
    """Map a readable key name to its Win32 virtual-key (VK) code."""
    if not isinstance(key, str):
        raise ValueError(f"Unsupported key: {key!r}")
    if key == " ":
        return _VK_SPECIAL["SPACE"]
    raw_norm = key.strip().upper()
    if not raw_norm:
        raise ValueError(f"Unsupported key: {key!r}")

    # Check explicit key names (e.g. LCTRL -> 0xA2) before alias collapsing.
    if raw_norm in _VK_SPECIAL:
        return _VK_SPECIAL[raw_norm]

    norm = _KEY_ALIASES.get(raw_norm, raw_norm)
    if norm in _VK_SPECIAL:
        return _VK_SPECIAL[norm]

    if len(norm) == 1:
        ch = ord(norm)
        if ord("A") <= ch <= ord("Z") or ord("0") <= ch <= ord("9"):
            return ch

    if norm.startswith("F") and norm[1:].isdigit():
        num = int(norm[1:])
        if 1 <= num <= 24:
            return 0x70 + (num - 1)

    raise ValueError(f"Unsupported key: {key!r}")


def _get_user32() -> ctypes.WinDLL | None:
    global _USER32
    if sys.platform != "win32":
        return None
    if _USER32 is not None:
        return _USER32

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    _USER32 = user32
    return _USER32


def _default_key_state_raw(vk: int) -> int:
    user32 = _get_user32()
    if user32 is None:
        return 0
    return int(user32.GetAsyncKeyState(vk)) & 0xFFFF


def _default_key_state(vk: int) -> bool:
    return bool(_default_key_state_raw(vk) & 0x8001)


def _default_cursor_pos() -> tuple[int, int] | None:
    user32 = _get_user32()
    if user32 is None:
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.GetCursorPos(ctypes.byref(pt)):
        return None
    return (int(pt.x), int(pt.y))


def _maybe_beep(enabled: bool, freq: int = 880, duration_ms: int = 180) -> None:
    global _BEEPING
    if not enabled or sys.platform != "win32":
        return
    with _BEEP_LOCK:
        if _BEEPING:
            return
        _BEEPING = True

    def _run_beep() -> None:
        global _BEEPING
        try:
            import winsound

            winsound.Beep(freq, duration_ms)
        except (ImportError, RuntimeError, OSError):
            pass
        finally:
            with _BEEP_LOCK:
                _BEEPING = False

    threading.Thread(target=_run_beep, name="farmbot-safety-beep", daemon=True).start()


class SafetyWatchdog:
    """Monitors global emergency-stop/pause hotkeys, cursor takeover, and focus state."""

    def __init__(
        self,
        config: SafetyConfig,
        window: Alfa2Window,
        on_event: Callable[[SafetyEvent], None] | None = None,
        _key_state_fn: Callable[[int], bool] | None = None,
        _cursor_fn: Callable[[], tuple[int, int] | None] | None = None,
    ) -> None:
        self.config = config
        self.window = window
        self._on_event = on_event
        self._uses_default_key_state = _key_state_fn is None
        self._key_state_fn = _key_state_fn if _key_state_fn is not None else _default_key_state
        self._cursor_fn = _cursor_fn if _cursor_fn is not None else _default_cursor_pos

        self._stop_vk = vk_code_for_key(config.emergency_stop_key)
        self._pause_vk = vk_code_for_key(config.pause_key)

        self._stop_event = threading.Event()
        self._thread_stop = threading.Event()
        self._lock = threading.Lock()

        self._paused = False
        self._active_monitoring = False
        self._last_pause_kind: SafetyEventKind | None = None
        self._last_pause_message: str = ""
        self._last_bot_cursor: tuple[int, int] | None = None
        self._prev_stop_down = False
        self._prev_pause_down = False
        self._thread: threading.Thread | None = None

    def _read_key_state(self, vk: int) -> tuple[bool, bool]:
        """Return (is_currently_down, pressed_since_last_poll)."""
        if self._uses_default_key_state:
            raw = _default_key_state_raw(vk)
            return (bool(raw & 0x8000), bool(raw & 0x0001))
        return (bool(self._key_state_fn(vk)), False)

    def _emit(self, event: SafetyEvent) -> None:
        if self._on_event is not None:
            self._on_event(event)

    def update_config(self, config: SafetyConfig) -> None:
        """Hot-reload safety settings including hotkey bindings."""
        new_stop_vk = vk_code_for_key(config.emergency_stop_key)
        new_pause_vk = vk_code_for_key(config.pause_key)
        with self._lock:
            old_stop_vk = self._stop_vk
            old_pause_vk = self._pause_vk
            self.config = config
            self._stop_vk = new_stop_vk
            self._pause_vk = new_pause_vk
        if new_stop_vk != old_stop_vk:
            stop_down, _ = self._read_key_state(new_stop_vk)
            with self._lock:
                if self._stop_vk == new_stop_vk:
                    self._prev_stop_down = stop_down
        if new_pause_vk != old_pause_vk:
            pause_down, _ = self._read_key_state(new_pause_vk)
            with self._lock:
                if self._pause_vk == new_pause_vk:
                    self._prev_pause_down = pause_down

    def set_active_monitoring(self, enabled: bool) -> None:
        """Enable/disable periodic async window-focus and cursor-takeover checks."""
        with self._lock:
            self._active_monitoring = bool(enabled)

    def start(self) -> None:
        """Start the 20 ms daemon hotkey polling thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            stop_vk = self._stop_vk
            pause_vk = self._pause_vk

        # Seed current physical state (and drain any stale 0x0001 bit) outside lock.
        try:
            stop_down, _ = self._read_key_state(stop_vk)
        except Exception:
            logger.exception("Failed to read initial emergency-stop key state")
            stop_down = False
        try:
            pause_down, _ = self._read_key_state(pause_vk)
        except Exception:
            logger.exception("Failed to read initial pause key state")
            pause_down = False

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread_stop.clear()
            self._prev_stop_down = stop_down
            self._prev_pause_down = pause_down
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="farmbot-safety-watchdog",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the polling thread and wait for it to exit cleanly."""
        self._thread_stop.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def _poll_loop(self) -> None:
        last_active_check = 0.0
        while not self._thread_stop.is_set():
            try:
                self._poll_once()
                with self._lock:
                    active = (
                        self._active_monitoring
                        and not self._paused
                        and not self._stop_event.is_set()
                    )
                if active:
                    now = time.monotonic()
                    if (now - last_active_check) >= _ACTIVE_CHECK_INTERVAL_SEC:
                        last_active_check = now
                        ready, reason = self.check_window_ready()
                        if not ready:
                            kind: SafetyEventKind = (
                                "minimized" if "minimized" in reason.lower() else "focus_lost"
                            )
                            self.pause(kind, reason)
                        else:
                            self.check_cursor_takeover()
            except Exception:
                logger.exception("Unhandled exception in safety watchdog poll loop")
            self._thread_stop.wait(_POLL_INTERVAL_SEC)

    def _poll_once(self) -> None:
        with self._lock:
            stop_vk = self._stop_vk
            pause_vk = self._pause_vk
            stop_key_name = self.config.emergency_stop_key

        stop_down, stop_tap = self._read_key_state(stop_vk)
        pause_down, pause_tap = self._read_key_state(pause_vk)

        with self._lock:
            fire_stop = (stop_down and not self._prev_stop_down) or (stop_tap and not stop_down)
            fire_pause = (pause_down and not self._prev_pause_down) or (
                pause_tap and not pause_down
            )
            self._prev_stop_down = stop_down
            self._prev_pause_down = pause_down

        if fire_stop:
            self.trigger_emergency_stop(stop_key_name)
        elif fire_pause:
            self.toggle_pause()

    def trigger_emergency_stop(self, reason: str = "F9") -> None:
        """Latch the atomic emergency stop flag and notify listeners."""
        with self._lock:
            was_stopped = self._stop_event.is_set()
            self._stop_event.set()
            self._paused = False
            beep = self.config.beep_on_alert
        if not was_stopped:
            self._emit(SafetyEvent(kind="emergency_stop", message=reason, ts=time.time()))
            _maybe_beep(beep, freq=980, duration_ms=250)

    def pause(self, kind: SafetyEventKind, reason: str = "") -> None:
        """Pause the bot with an event reason; never overwrites an emergency stop."""
        with self._lock:
            if self._stop_event.is_set():
                return
            self._paused = True
            self._last_pause_kind = kind
            self._last_pause_message = reason
            beep = self.config.beep_on_alert
        self._emit(SafetyEvent(kind=kind, message=reason, ts=time.time()))
        _maybe_beep(beep, freq=660, duration_ms=140)

    def toggle_pause(self) -> bool:
        """Toggle pause state (ignored while emergency-stopped). Returns new pause state."""
        with self._lock:
            if self._stop_event.is_set():
                return False
            self._paused = not self._paused
            new_state = self._paused
            if new_state:
                self._last_pause_kind = "pause_toggle"
                self._last_pause_message = "paused"
            else:
                self._last_pause_kind = None
                self._last_pause_message = ""
                self._last_bot_cursor = None
            beep = self.config.beep_on_alert
        self._emit(
            SafetyEvent(
                kind="pause_toggle",
                message="paused" if new_state else "resumed",
                ts=time.time(),
            )
        )
        if new_state:
            _maybe_beep(beep, freq=660, duration_ms=120)
        return new_state

    def clear_pause(self) -> None:
        """Clear pause flag only if emergency stop is not active."""
        with self._lock:
            if not self._stop_event.is_set():
                self._paused = False
                self._last_pause_kind = None
                self._last_pause_message = ""
                self._last_bot_cursor = None

    def last_pause_detail(self) -> tuple[SafetyEventKind | None, str]:
        with self._lock:
            return (self._last_pause_kind, self._last_pause_message)

    def reset_stop(self) -> None:
        """Explicit user reset from GUI: clears emergency stop, pause, and cursor baseline."""
        with self._lock:
            self._stop_event.clear()
            self._paused = False
            self._last_pause_kind = None
            self._last_pause_message = ""
            self._last_bot_cursor = None

    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def note_bot_cursor_move(self, x: int, y: int) -> None:
        """Record the expected screen cursor position after a bot-initiated move."""
        with self._lock:
            self._last_bot_cursor = (int(x), int(y))

    def clear_cursor_baseline(self) -> None:
        """Clear expected cursor baseline (e.g. after WebGL pointer-lock right-drag)."""
        with self._lock:
            self._last_bot_cursor = None

    def sync_cursor_if_along_drag(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        tol_px: float = 28.0,
    ) -> bool:
        """Re-sync baseline if the game locked/clamped the cursor along a bot right-drag."""
        pos = self._cursor_fn()
        if pos is None:
            return False
        cx, cy = pos
        x1, y1 = float(start[0]), float(start[1])
        x2, y2 = float(end[0]), float(end[1])
        dx, dy = x2 - x1, y2 - y1
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq <= 1e-6:
            dist = math.hypot(cx - x1, cy - y1)
        else:
            t = max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / seg_len_sq))
            px, py = x1 + t * dx, y1 + t * dy
            dist = math.hypot(cx - px, cy - py)
        if dist <= float(tol_px):
            self.note_bot_cursor_move(cx, cy)
            return True
        return False

    def check_cursor_takeover(self) -> bool:
        """Pause and return True if the user moved the cursor past mouse_takeover_px (<=0 disables)."""
        with self._lock:
            limit = int(self.config.mouse_takeover_px)
            last = self._last_bot_cursor
        if limit <= 0 or last is None:
            return False
        pos = self._cursor_fn()
        if pos is None:
            return False
        cx, cy = pos
        dist = math.hypot(cx - last[0], cy - last[1])
        if dist > float(limit):
            self.pause(
                "mouse_takeover",
                f"mouse moved {dist:.1f}px (limit {limit}px)",
            )
            return True
        return False

    def check_window_ready(self) -> tuple[bool, str]:
        """Return (True, '') only when the target window exists, is restored, and is foreground."""
        geom = self.window.geometry()
        if geom is None:
            return (False, "minimized or window unavailable")
        if geom.minimized:
            return (False, "minimized: target window is iconic")
        if geom.width <= 0 or geom.height <= 0:
            return (False, "minimized: target window has invalid size")
        if not geom.foreground:
            return (False, "focus lost: target window is not foreground")
        return (True, "")
