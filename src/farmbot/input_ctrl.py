from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from typing import Callable, Literal, Protocol

from farmbot.calibration import CalibrationProfile
from farmbot.safety import (
    DryRunViolationError,
    SafetyBlockError,
    SafetyWatchdog,
    canonical_key_name,
    vk_code_for_key,
)
from farmbot.window import Alfa2Window, WindowGeometry

logger = logging.getLogger(__name__)

MouseButton = Literal["left", "right"]

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MAPVK_VK_TO_VSC = 0

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

_EXTENDED_VKS = frozenset(
    {
        0x21,  # PAGEUP
        0x22,  # PAGEDOWN
        0x23,  # END
        0x24,  # HOME
        0x25,  # LEFT
        0x26,  # UP
        0x27,  # RIGHT
        0x28,  # DOWN
        0x2D,  # INSERT
        0x2E,  # DELETE
        0x6F,  # DIVIDE
        0x90,  # NUMLOCK
        0xA3,  # RCTRL
        0xA5,  # RALT
    }
)
_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_union", _INPUT_UNION),
    ]


_USER32: ctypes.WinDLL | None = None


def _get_user32() -> ctypes.WinDLL:
    global _USER32
    if sys.platform != "win32":
        raise RuntimeError("Win32SendInputSender is only supported on Windows")
    if _USER32 is not None:
        return _USER32

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    user32.MapVirtualKeyExW.argtypes = [wintypes.UINT, wintypes.UINT, wintypes.HANDLE]
    user32.MapVirtualKeyExW.restype = wintypes.UINT
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
    user32.GetKeyboardLayout.restype = wintypes.HANDLE
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.MonitorFromPoint.restype = wintypes.HANDLE
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    _USER32 = user32
    return _USER32


class InputSender(Protocol):
    def move_mouse_abs(self, screen_x: int, screen_y: int) -> None: ...
    def mouse_down(self, button: MouseButton) -> None: ...
    def mouse_up(self, button: MouseButton) -> None: ...
    def key_down(self, key: str) -> None: ...
    def key_up(self, key: str) -> None: ...


def normalize_mouse_position(x: int, y: int, left: int, top: int, width: int, height: int) -> tuple[int, int]:
    if not (0 <= x - left < width and 0 <= y - top < height):
        raise SafetyBlockError("point outside virtual desktop")
    return ((2 * (x - left) + 1) * 32768 // width,
            (2 * (y - top) + 1) * 32768 // height)


class Win32SendInputSender:
    """Win32 SendInput sender using virtual-desktop absolute coords and scan codes."""

    def __init__(self) -> None:
        self._pressed_scans: dict[int, int] = {}

    def _send(self, inp: _INPUT) -> None:
        user32 = _get_user32()
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            err = ctypes.get_last_error()
            logger.warning("SendInput returned %s (err=%s)", sent, err)
            raise OSError(err, f"SendInput failed (sent={sent})")

    def move_mouse_abs(self, screen_x: int, screen_y: int) -> None:
        user32 = _get_user32()
        vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))

        nx, ny = normalize_mouse_position(screen_x, screen_y, vx, vy, vw, vh)
        if not user32.MonitorFromPoint(wintypes.POINT(screen_x, screen_y), 0):
            raise SafetyBlockError("point outside connected monitors")

        inp = _INPUT(type=INPUT_MOUSE)
        inp.mi = _MOUSEINPUT(
            dx=nx,
            dy=ny,
            mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            time=0,
            dwExtraInfo=0,
        )
        self._send(inp)

    def mouse_down(self, button: MouseButton) -> None:
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button!r}")
        flag = MOUSEEVENTF_LEFTDOWN if button == "left" else MOUSEEVENTF_RIGHTDOWN
        inp = _INPUT(type=INPUT_MOUSE)
        inp.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=0)
        self._send(inp)

    def mouse_up(self, button: MouseButton) -> None:
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button!r}")
        flag = MOUSEEVENTF_LEFTUP if button == "left" else MOUSEEVENTF_RIGHTUP
        inp = _INPUT(type=INPUT_MOUSE)
        inp.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=0)
        self._send(inp)

    def _send_key(self, key: str, is_up: bool) -> None:
        user32 = _get_user32()
        vk = vk_code_for_key(key)
        scan = self._pressed_scans.get(vk)
        if scan is None:
            foreground = user32.GetForegroundWindow()
            thread_id = user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
            layout = user32.GetKeyboardLayout(thread_id)
            scan = int(user32.MapVirtualKeyExW(vk, MAPVK_VK_TO_VSC, layout))
        flags = 0
        w_vk = 0
        w_scan = scan
        if scan:
            flags |= KEYEVENTF_SCANCODE
        else:
            w_vk = vk
            w_scan = 0
        if vk in _EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        if is_up:
            flags |= KEYEVENTF_KEYUP

        inp = _INPUT(type=INPUT_KEYBOARD)
        inp.ki = _KEYBDINPUT(wVk=w_vk, wScan=w_scan, dwFlags=flags, time=0, dwExtraInfo=0)
        self._send(inp)
        if is_up:
            self._pressed_scans.pop(vk, None)
        else:
            self._pressed_scans[vk] = scan

    def key_down(self, key: str) -> None:
        self._send_key(key, is_up=False)

    def key_up(self, key: str) -> None:
        self._send_key(key, is_up=True)


class GuardedInputController:
    """Foreground-, safe-zone-, watchdog-, and dry-run-guarded input controller."""

    def __init__(
        self,
        window: Alfa2Window,
        profile: CalibrationProfile,
        watchdog: SafetyWatchdog,
        dry_run: bool = False,
        _sender: InputSender | None = None,
        move_settle_sec: float = 0.015,
        click_hold_sec: float = 0.025,
        _sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.window = window
        self.profile = profile
        self.watchdog = watchdog
        self.dry_run = dry_run
        self.target_frame: tuple[WindowGeometry, float] | None = None
        self.last_click_at = 0.0
        self.stop_requested: Callable[[], bool] = lambda: False
        self._sender: InputSender = _sender if _sender is not None else Win32SendInputSender()
        self._move_settle_sec = max(0.0, float(move_settle_sec))
        self._click_hold_sec = max(0.0, float(click_hold_sec))
        self._sleep_fn: Callable[[float], None] = _sleep_fn if _sleep_fn is not None else time.sleep
        self._state_lock = threading.RLock()
        self._held_keys: set[str] = set()
        self._held_mouse_buttons: set[str] = set()
        self._release_callbacks: list[Callable[[], None]] = []

    def add_release_callback(self, cb: Callable[[], None]) -> None:
        """Register a callback invoked (outside state lock) whenever release_all() runs."""
        with self._state_lock:
            if cb not in self._release_callbacks:
                self._release_callbacks.append(cb)

    def is_key_held(self, key: str) -> bool:
        """Return True if the canonical key is currently tracked as held."""
        norm = canonical_key_name(key)
        with self._state_lock:
            return norm in self._held_keys

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to seconds in <=0.025s chunks. Return False if stopped/paused."""
        remaining = max(0.0, float(seconds))
        while remaining > 0.0:
            if self.stop_requested() or self.watchdog.is_stopped() or self.watchdog.is_paused():
                return False
            chunk = min(remaining, 0.025)
            self._sleep_fn(chunk)
            remaining -= chunk
        return not (self.stop_requested() or self.watchdog.is_stopped() or self.watchdog.is_paused())

    def _require_not_dry_run(self) -> None:
        if self.dry_run:
            raise DryRunViolationError("Input is forbidden in dry-run mode")

    def _require_ready(self, *, check_cursor: bool = False) -> WindowGeometry:
        if self.stop_requested():
            raise SafetyBlockError("runner stopping")
        if self.watchdog.is_stopped():
            raise SafetyBlockError("emergency stop active")
        if self.watchdog.is_paused():
            raise SafetyBlockError("watchdog paused")
        ready, reason = self.watchdog.check_window_ready()
        if not ready:
            raise SafetyBlockError(reason)
        if check_cursor and self.watchdog.check_cursor_takeover():
            raise SafetyBlockError("mouse takeover detected")
        geom = self.window.geometry()
        if geom is None:
            raise SafetyBlockError("window unavailable")
        return geom

    def is_point_safe(self, x: int, y: int, w: int, h: int) -> tuple[bool, str]:
        """Validate client point against exclusions and playfield safe-zone margins."""
        # Check exclusions before playfield margins so overlap areas (e.g.
        # target_x_cark_exclusion) report the specific exclusion conflict.
        for roi, (ex1, ey1, ex2, ey2) in zip(
            self.profile.exclusions, self.profile.resolved_exclusions(w, h)
        ):
            if ex1 <= x < ex2 and ey1 <= y < ey2:
                return (False, f"point ({x}, {y}) overlaps exclusion {roi.name}")

        px1, py1, px2, py2 = self.profile.safe_playfield_rect(w, h)
        if not (px1 <= x < px2 and py1 <= y < py2):
            return (False, f"point ({x}, {y}) outside playfield safe zone")

        return (True, "")

    def _validate_client_point(self, x: int, y: int, geom: WindowGeometry) -> tuple[int, int]:
        safe, reason = self.is_point_safe(x, y, geom.width, geom.height)
        if not safe:
            raise SafetyBlockError(reason)
        return geom.client_to_screen(int(x), int(y))

    def click_client(self, x: int, y: int, button: MouseButton = "left") -> None:
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button!r}")
        self._require_not_dry_run()
        geom = self._require_ready(check_cursor=True)
        if self.target_frame is not None:
            expected, deadline = self.target_frame
            if geom != expected or time.monotonic() >= deadline:
                raise SafetyBlockError("target frame expired or window geometry changed")
        sx, sy = self._validate_client_point(x, y, geom)
        with self._state_lock:
            self._sender.move_mouse_abs(sx, sy)
        self.watchdog.note_bot_cursor_move(sx, sy)
        if not self._sleep_interruptible(self._move_settle_sec):
            raise SafetyBlockError("input interrupted before click")
        if self.target_frame is not None and (
            time.monotonic() >= deadline or self.window.geometry() != geom
        ):
            raise SafetyBlockError("target frame expired or window geometry changed")
        with self._state_lock:
            self._sender.mouse_down(button)
            self._held_mouse_buttons.add(button)
        try:
            self._sleep_interruptible(self._click_hold_sec)
        finally:
            with self._state_lock:
                if button in self._held_mouse_buttons:
                    try:
                        self._sender.mouse_up(button)
                    finally:
                        self._held_mouse_buttons.discard(button)
            self.last_click_at = time.monotonic()

    def right_drag_client(
        self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.25
    ) -> None:
        self._require_not_dry_run()
        geom = self._require_ready(check_cursor=True)
        sx1, sy1 = self._validate_client_point(x1, y1, geom)
        sx2, sy2 = self._validate_client_point(x2, y2, geom)

        with self._state_lock:
            self._sender.move_mouse_abs(sx1, sy1)
        self.watchdog.note_bot_cursor_move(sx1, sy1)
        with self._state_lock:
            self._sender.mouse_down("right")
            self._held_mouse_buttons.add("right")
        try:
            steps = max(1, min(20, int(round(duration / 0.025)))) if duration > 0 else 1
            sleep_sec = max(0.0, duration / steps) if duration > 0 else 0.0
            for i in range(1, steps + 1):
                if self.watchdog.is_stopped() or self.watchdog.is_paused():
                    break
                ready, _ = self.watchdog.check_window_ready()
                if not ready:
                    break
                t = i / steps
                mx = round(sx1 + (sx2 - sx1) * t)
                my = round(sy1 + (sy2 - sy1) * t)
                with self._state_lock:
                    self._sender.move_mouse_abs(mx, my)
                self.watchdog.note_bot_cursor_move(mx, my)
                if sleep_sec > 0 and not self._sleep_interruptible(sleep_sec):
                    break
        finally:
            try:
                with self._state_lock:
                    if "right" in self._held_mouse_buttons:
                        try:
                            self._sender.mouse_up("right")
                        finally:
                            self._held_mouse_buttons.discard("right")
            except Exception:
                logger.exception("Failed to release right mouse button after drag")
            # Chrome/WebGL pointer-lock or camera-drag often keeps/clamps cursor at drag origin
            # or asynchronously unlocks/warps it away from the drag segment.
            clear_fn = getattr(self.watchdog, "clear_cursor_baseline", None)
            if callable(clear_fn):
                clear_fn()
            else:
                sync_fn = getattr(self.watchdog, "sync_cursor_if_along_drag", None)
                if callable(sync_fn):
                    sync_fn((sx1, sy1), (sx2, sy2))

    def _key_down_locked(self, key: str) -> str:
        vk_code_for_key(key)
        norm = canonical_key_name(key)
        with self._state_lock:
            self._sender.key_down(norm)
            self._held_keys.add(norm)
        return norm

    def tap_key(self, key: str, hold_sec: float = 0.05) -> None:
        self._require_not_dry_run()
        self._require_ready(check_cursor=False)
        norm = self._key_down_locked(key)
        try:
            if hold_sec > 0:
                self._sleep_interruptible(hold_sec)
        finally:
            self._release_key_unchecked(norm)

    def tap_combo(self, combo: str, hold_sec: float = 0.06) -> None:
        parts = [p.strip() for p in str(combo).split("+") if p.strip()]
        if not parts:
            raise ValueError(f"Unsupported key combo: {combo!r}")
        if len(parts) == 1:
            self.tap_key(parts[0], hold_sec=hold_sec)
            return
        self._require_not_dry_run()
        self._require_ready(check_cursor=False)
        for p in parts:
            vk_code_for_key(p)
        modifiers = parts[:-1]
        main_key = parts[-1]
        pressed_mods: list[str] = []
        try:
            for mod in modifiers:
                norm_mod = self._key_down_locked(mod)
                pressed_mods.append(norm_mod)
            if not self._sleep_interruptible(0.03):
                raise SafetyBlockError("combo interrupted before main key")
            self.tap_key(main_key, hold_sec=hold_sec)
            self._sleep_interruptible(0.02)
        finally:
            for mod in reversed(pressed_mods):
                try:
                    self._release_key_unchecked(mod)
                except Exception:
                    logger.exception("Failed to release modifier key %r in combo", mod)

    def key_down(self, key: str) -> None:
        self._require_not_dry_run()
        self._require_ready(check_cursor=False)
        self._key_down_locked(key)

    def key_up(self, key: str) -> None:
        self._require_not_dry_run()
        vk_code_for_key(key)
        norm = canonical_key_name(key)
        with self._state_lock:
            if norm not in self._held_keys:
                return
            self._release_key_unchecked(norm)

    def _release_key_unchecked(self, key: str) -> None:
        norm = canonical_key_name(key)
        with self._state_lock:
            try:
                self._sender.key_up(norm)
            finally:
                self._held_keys.discard(norm)

    def release_all(self) -> None:
        """Safely release every held key and mouse button, even after an emergency stop."""
        if self.dry_run:
            return
        with self._state_lock:
            keys = list(self._held_keys)
            buttons = list(self._held_mouse_buttons)
            callbacks = list(self._release_callbacks)
            try:
                for key in keys:
                    try:
                        self._sender.key_up(key)
                    except Exception:
                        logger.warning("Failed to release key %r during release_all", key)
                for button in buttons:
                    try:
                        self._sender.mouse_up(button)  # type: ignore[arg-type]
                    except Exception:
                        logger.warning(
                            "Failed to release mouse button %r during release_all", button
                        )
            finally:
                self._held_keys.clear()
                self._held_mouse_buttons.clear()

        for cb in callbacks:
            try:
                cb()
            except Exception:
                logger.exception("Release callback failed during release_all")
