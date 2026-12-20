from __future__ import annotations

import ctypes
import re
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

SW_RESTORE = 9
WDA_EXCLUDEFROMCAPTURE = 0x00000011
_DEFAULT_DPI = 96

_WNDENUMPROC = getattr(ctypes, 'WINFUNCTYPE', ctypes.CFUNCTYPE)(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_DPI_AWARENESS_SET = False
_USER32: ctypes.WinDLL | None = None
_GET_MONITOR_DPI = None


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32)]


def _get_user32() -> ctypes.WinDLL | None:
    """Return a privately configured user32 WinDLL instance on Windows."""
    global _USER32, _GET_MONITOR_DPI
    if sys.platform != "win32":
        return None
    if _USER32 is not None:
        return _USER32

    user32 = ctypes.WinDLL("user32", use_last_error=True)

    user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL

    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL

    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL

    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int

    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int

    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL

    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL

    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL

    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HANDLE
    user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MONITORINFOEXW)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND

    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL

    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL

    user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL

    if hasattr(user32, "GetDpiForWindow"):
        user32.GetDpiForWindow.argtypes = [wintypes.HWND]
        user32.GetDpiForWindow.restype = wintypes.UINT

    if hasattr(user32, "SetProcessDpiAwarenessContext"):
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL

    if hasattr(user32, "SetProcessDPIAware"):
        user32.SetProcessDPIAware.argtypes = []
        user32.SetProcessDPIAware.restype = wintypes.BOOL

    try:
        shcore = ctypes.WinDLL("shcore")
        _GET_MONITOR_DPI = shcore.GetDpiForMonitor
        _GET_MONITOR_DPI.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                    ctypes.POINTER(wintypes.UINT), ctypes.POINTER(wintypes.UINT)]
        _GET_MONITOR_DPI.restype = ctypes.c_long
    except (AttributeError, OSError):
        pass
    _USER32 = user32
    return _USER32


def _ensure_dpi_awareness_once() -> None:
    """Enable per-monitor DPI awareness v2 once per process with safe fallbacks."""
    global _DPI_AWARENESS_SET
    if _DPI_AWARENESS_SET:
        return
    user32 = _get_user32()
    if user32 is None:
        return

    setter = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if setter is not None:
        try:
            if bool(setter(ctypes.c_void_p(-4))):
                _DPI_AWARENESS_SET = True
                return
        except (OSError, ValueError):
            pass

    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        hr = int(shcore.SetProcessDpiAwareness(2))
        # S_OK (0) or E_ACCESSDENIED (already set)
        if hr == 0 or hr == -2147024891:
            _DPI_AWARENESS_SET = True
            return
    except (OSError, AttributeError, ValueError):
        pass

    legacy = getattr(user32, "SetProcessDPIAware", None)
    if legacy is not None:
        try:
            if bool(legacy()):
                _DPI_AWARENESS_SET = True
                return
        except (OSError, ValueError):
            pass

    _DPI_AWARENESS_SET = True


def set_exclude_from_capture(hwnd: int) -> bool:
    """Mark a window with WDA_EXCLUDEFROMCAPTURE so screen captures omit it."""
    if not hwnd:
        return False
    user32 = _get_user32()
    if user32 is None:
        return False
    return bool(user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), WDA_EXCLUDEFROMCAPTURE))


@dataclass(frozen=True)
class WindowGeometry:
    hwnd: int
    client_x: int
    client_y: int
    width: int
    height: int
    dpi: int
    minimized: bool
    foreground: bool
    monitor: int = 0
    monitor_dpi: int = 0

    @property
    def calibration_key(self) -> str:
        display_dpi = self.monitor_dpi or self.dpi
        return f"{self.width}x{self.height}@{self.dpi}/{display_dpi}"

    def client_to_screen(self, x: int, y: int) -> tuple[int, int]:
        return self.client_x + x, self.client_y + y


def monitor_name(handle: int) -> str:
    user32 = _get_user32()
    if user32 is None or not handle:
        return "--"
    info = _MONITORINFOEXW()
    info.cbSize = ctypes.sizeof(info)
    return info.szDevice if user32.GetMonitorInfoW(handle, ctypes.byref(info)) else "--"


class Alfa2Window:
    def __init__(
        self,
        title_substring: str = "Alfa2",
        _geom_provider: Callable[[], WindowGeometry | None] | None = None,
    ) -> None:
        self.title_substring = title_substring
        self._geom_provider = _geom_provider
        self._hwnd: int | None = None
        _ensure_dpi_awareness_once()

    @staticmethod
    def _window_title(user32: ctypes.WinDLL, hwnd: int) -> str:
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value

    def _is_valid_cached_hwnd(self, user32: ctypes.WinDLL, hwnd: int | None) -> bool:
        if not hwnd:
            return False
        if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
            return False
        title = self._window_title(user32, hwnd)
        if not title:
            return False
        title_lower = title.lower()
        target_lower = self.title_substring.lower()
        if "farmbot" in title_lower and "farmbot" not in target_lower:
            return False
        return target_lower in title_lower

    def find(self) -> int | None:
        """Enumerate top-level visible windows matching title_substring.

        Ranks exact > case-insensitive exact > starts-with > word-boundary > substring,
        and skips Farmbot's own GUI window unless explicitly targeted.
        """
        user32 = _get_user32()
        if user32 is None:
            return None

        target = self.title_substring
        target_lower = target.lower()
        allow_farmbot = "farmbot" in target_lower
        word_re = re.compile(rf"\b{re.escape(target_lower)}\b") if target_lower else None

        exact_match: int | None = None
        ci_exact_match: int | None = None
        startswith_match: int | None = None
        word_match: int | None = None
        substring_match: int | None = None

        def _enum_callback(hwnd: int, _lparam: int) -> bool:
            nonlocal exact_match, ci_exact_match, startswith_match, word_match, substring_match
            if not user32.IsWindowVisible(hwnd):
                return True
            title = self._window_title(user32, hwnd)
            if not title:
                return True
            title_lower = title.lower()
            if not allow_farmbot and "farmbot" in title_lower:
                return True
            if title == target:
                exact_match = int(hwnd)
                return False
            if ci_exact_match is None and title_lower == target_lower:
                ci_exact_match = int(hwnd)
            elif startswith_match is None and title_lower.startswith(target_lower):
                startswith_match = int(hwnd)
            elif word_match is None and word_re is not None and word_re.search(title_lower):
                word_match = int(hwnd)
            elif substring_match is None and target_lower in title_lower:
                substring_match = int(hwnd)
            return True

        callback = _WNDENUMPROC(_enum_callback)
        user32.EnumWindows(callback, 0)

        hwnd = exact_match or ci_exact_match or startswith_match or word_match or substring_match
        self._hwnd = hwnd
        return hwnd

    def geometry(self) -> WindowGeometry | None:
        """Return current client-area geometry or None if unavailable."""
        if self._geom_provider is not None:
            return self._geom_provider()

        user32 = _get_user32()
        if user32 is None:
            return None

        hwnd = self._hwnd if self._is_valid_cached_hwnd(user32, self._hwnd) else self.find()
        if not hwnd or not user32.IsWindow(hwnd):
            self._hwnd = None
            return None

        pt = wintypes.POINT(0, 0)
        if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return None

        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None

        width = max(0, int(rect.right - rect.left))
        height = max(0, int(rect.bottom - rect.top))

        dpi_fn = getattr(user32, "GetDpiForWindow", None)
        dpi = int(dpi_fn(hwnd)) if dpi_fn is not None else _DEFAULT_DPI
        if dpi <= 0:
            dpi = _DEFAULT_DPI

        monitor = int(user32.MonitorFromWindow(hwnd, 2) or 0)
        display_x, display_y = wintypes.UINT(), wintypes.UINT()
        if monitor and _GET_MONITOR_DPI:
            _GET_MONITOR_DPI(monitor, 0, ctypes.byref(display_x), ctypes.byref(display_y))
        minimized = bool(user32.IsIconic(hwnd))
        foreground = int(user32.GetForegroundWindow() or 0) == hwnd

        return WindowGeometry(
            hwnd=hwnd,
            client_x=int(pt.x),
            client_y=int(pt.y),
            width=width,
            height=height,
            dpi=dpi,
            minimized=minimized,
            foreground=foreground,
            monitor=monitor,
            monitor_dpi=int(display_x.value or dpi),
        )

    def is_foreground(self) -> bool:
        geom = self.geometry()
        return bool(geom and geom.foreground)

    def is_minimized(self) -> bool:
        geom = self.geometry()
        return bool(geom and geom.minimized)

    def bring_to_front(self) -> bool:
        """Restore the window if minimized and verify foreground focus was achieved."""
        user32 = _get_user32()
        if user32 is None:
            return False

        geom = self.geometry()
        hwnd = geom.hwnd if geom is not None else self.find()
        if not hwnd or not user32.IsWindow(hwnd):
            return False

        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        if int(user32.GetForegroundWindow() or 0) == int(hwnd):
            return True

        # Retry once after SW_RESTORE
        user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        return int(user32.GetForegroundWindow() or 0) == int(hwnd)

    def client_to_screen(self, x: int, y: int) -> tuple[int, int]:
        """Translate client-area coordinates to screen coordinates."""
        geom = self.geometry()
        if geom is None:
            raise RuntimeError(f"Window matching {self.title_substring!r} is unavailable")
        if geom.minimized or geom.width <= 0 or geom.height <= 0:
            raise RuntimeError(
                f"Window matching {self.title_substring!r} is minimized or has zero client size"
            )
        return (geom.client_x + x, geom.client_y + y)

    set_exclude_from_capture = staticmethod(set_exclude_from_capture)
