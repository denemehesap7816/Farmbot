from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Callable, Literal

import cv2
import numpy as np

from farmbot.window import Alfa2Window, WindowGeometry

logger = logging.getLogger(__name__)

PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002
PW_FLAGS = PW_CLIENTONLY | PW_RENDERFULLCONTENT
BI_RGB = 0
DIB_RGB_COLORS = 0
_HGDI_ERROR = ctypes.c_void_p(-1).value


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _RGBQUAD(ctypes.Structure):
    _fields_ = [
        ("rgbBlue", ctypes.c_ubyte),
        ("rgbGreen", ctypes.c_ubyte),
        ("rgbRed", ctypes.c_ubyte),
        ("rgbReserved", ctypes.c_ubyte),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", _RGBQUAD * 1),
    ]


_CAPTURE_LIBS: tuple[ctypes.WinDLL, ctypes.WinDLL] | None = None


def _get_capture_libs() -> tuple[ctypes.WinDLL, ctypes.WinDLL] | None:
    """Return privately configured (user32, gdi32) WinDLL instances on Windows."""
    global _CAPTURE_LIBS
    if sys.platform != "win32":
        return None
    if _CAPTURE_LIBS is not None:
        return _CAPTURE_LIBS

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL

    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL

    _CAPTURE_LIBS = (user32, gdi32)
    return _CAPTURE_LIBS


@dataclass
class CapturedFrame:
    image_bgr: np.ndarray
    ts: float
    geometry: WindowGeometry
    dhash: int
    frozen: bool = False


def compute_dhash(image_bgr: np.ndarray) -> int:
    """Compute a 64-bit difference hash from a 9x8 grayscale resize."""
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return int.from_bytes(np.packbits(diff.ravel()).tobytes(), "big")


def hamming_distance(a: int, b: int) -> int:
    """Return the Hamming distance between two integer hashes."""
    return (int(a) ^ int(b)).bit_count()


class FreezeDetector:
    def __init__(
        self,
        freeze_sec: float = 15.0,
        max_hamming: int = 2,
        max_mean_diff: float = 0.8,
    ) -> None:
        self.freeze_sec = float(freeze_sec)
        self.max_hamming = int(max_hamming)
        self.max_mean_diff = float(max_mean_diff)
        self._anchor_hash: int | None = None
        self._anchor_thumb: np.ndarray | None = None
        self._anchor_ts: float | None = None
        self._last_ts: float | None = None
        self._frozen = False

    def reset(self) -> None:
        self._anchor_hash = None
        self._anchor_thumb = None
        self._anchor_ts = None
        self._last_ts = None
        self._frozen = False

    def on_capture_miss(self) -> None:
        """Reset freeze tracking when the window is minimized or frame capture fails."""
        self.reset()

    @staticmethod
    def _thumb(frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)

    def update(
        self,
        frame_bgr: np.ndarray,
        ts: float,
        *,
        dhash: int | None = None,
        thumb: np.ndarray | None = None,
    ) -> bool:
        """Update with a new frame and return True iff frozen >= freeze_sec."""
        frame_thumb = thumb if thumb is not None else self._thumb(frame_bgr)
        frame_hash = dhash if dhash is not None else compute_dhash(frame_thumb)
        self._last_ts = ts
        if self._anchor_hash is None or self._anchor_thumb is None or self._anchor_ts is None:
            self._anchor_hash = frame_hash
            self._anchor_thumb = frame_thumb
            self._anchor_ts = ts
            self._frozen = False
            return False

        hash_same = hamming_distance(frame_hash, self._anchor_hash) <= self.max_hamming
        mean_diff = float(cv2.absdiff(frame_thumb, self._anchor_thumb).mean())
        if hash_same and mean_diff <= self.max_mean_diff:
            self._frozen = (ts - self._anchor_ts) >= self.freeze_sec
        else:
            self._anchor_hash = frame_hash
            self._anchor_thumb = frame_thumb
            self._anchor_ts = ts
            self._frozen = False
        return self._frozen

    def is_frozen(self, ts: float | None = None) -> bool:
        if self._anchor_hash is None or self._anchor_ts is None:
            return False
        if ts is None or (self._last_ts is not None and ts <= self._last_ts):
            return self._frozen
        return (ts - self._anchor_ts) >= self.freeze_sec


def capture_printwindow_client(hwnd: int, width: int, height: int) -> np.ndarray | None:
    """Capture a window's client area as a contiguous BGR ndarray via PrintWindow."""
    if not hwnd or width <= 0 or height <= 0:
        return None
    libs = _get_capture_libs()
    if libs is None:
        return None
    user32, gdi32 = libs

    hwnd_dc = None
    mem_dc = None
    bmp = None
    old_obj = None
    try:
        hwnd_dc = user32.GetWindowDC(hwnd)
        if not hwnd_dc:
            return None
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        if not mem_dc:
            return None
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
        if not bmp:
            return None
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        if not old_obj or old_obj == _HGDI_ERROR:
            old_obj = None
            return None

        if not user32.PrintWindow(hwnd, mem_dc, PW_FLAGS):
            return None

        # Win32 requires the bitmap to be unselected from any DC before calling GetDIBits.
        gdi32.SelectObject(mem_dc, old_obj)
        old_obj = None

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        buf = np.empty((height, width, 4), dtype=np.uint8)
        copied = gdi32.GetDIBits(
            mem_dc,
            bmp,
            0,
            height,
            buf.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
        )
        if copied != height:
            return None

        return np.ascontiguousarray(buf[:, :, :3])
    finally:
        if old_obj and mem_dc:
            gdi32.SelectObject(mem_dc, old_obj)
        if bmp:
            gdi32.DeleteObject(bmp)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        if hwnd_dc:
            user32.ReleaseDC(hwnd, hwnd_dc)


def _is_blank_frame(img: np.ndarray) -> bool:
    sampled = img[::8, ::8]
    return sampled.size == 0 or int(sampled.max()) <= 2 or float(sampled.std()) < 0.5


class FrameCapture:
    def __init__(
        self,
        window: Alfa2Window,
        capture_mode: Literal["printwindow", "mss"] = "printwindow",
        target_fps: float = 15.0,
        freeze_sec: float = 15.0,
        _grabber: Callable[[WindowGeometry], np.ndarray | None] | None = None,
    ) -> None:
        if capture_mode not in ("printwindow", "mss"):
            raise ValueError(f"Unsupported capture_mode: {capture_mode!r}")
        self.window = window
        self.capture_mode = capture_mode
        self.target_fps = float(target_fps)
        self._last_geometry = None
        self._grabber = _grabber
        self._freeze_detector = FreezeDetector(freeze_sec=freeze_sec)
        self._last_grab_ts: float | None = None
        self._local = threading.local()
        self._mss_lock = threading.Lock()
        self._freeze_lock = threading.Lock()
        self._mss_instances: list[Any] = []
        self._logged_pw_fallback = False

    def _get_thread_mss(self) -> Any:
        inst = getattr(self._local, "mss", None)
        if inst is None:
            import mss

            inst = mss.mss()
            self._local.mss = inst
            with self._mss_lock:
                self._mss_instances.append(inst)
        return inst

    def _grab_mss(self, geom: WindowGeometry) -> np.ndarray | None:
        try:
            sct = self._get_thread_mss()
            monitor = {
                "left": geom.client_x,
                "top": geom.client_y,
                "width": geom.width,
                "height": geom.height,
            }
            shot = sct.grab(monitor)
            arr = np.asarray(shot, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] < 3:
                return None
            return np.ascontiguousarray(arr[:, :, :3])
        except Exception as exc:
            logger.warning("mss capture failed: %s", exc)
            stale = getattr(self._local, "mss", None)
            if stale is not None:
                self._local.mss = None
                with self._mss_lock:
                    if stale in self._mss_instances:
                        self._mss_instances.remove(stale)
                try:
                    stale.close()
                except Exception:
                    pass
            return None

    def grab(self) -> CapturedFrame | None:
        """Capture one client-area BGR frame, respecting target_fps pacing."""
        now = time.monotonic()
        fps = self.target_fps
        if self._last_grab_ts is not None and fps > 0:
            remaining = 1.0 / fps - (now - self._last_grab_ts)
            if remaining > 0:
                time.sleep(remaining)
                now = time.monotonic()

        self._last_grab_ts = now
        geom = self.window.geometry()
        if geom != self._last_geometry:
            self.reset_freeze()
            self._last_geometry = geom
        if geom is None or geom.minimized or geom.width <= 0 or geom.height <= 0:
            self.reset_freeze()
            return None

        if self._grabber is not None:
            frame = self._grabber(geom)
        elif self.capture_mode == "printwindow":
            frame = capture_printwindow_client(geom.hwnd, geom.width, geom.height)
            is_blank = frame is not None and _is_blank_frame(frame)
            if (frame is None or is_blank) and geom.foreground:
                if not self._logged_pw_fallback:
                    reason = "blank/black" if is_blank else "failed"
                    logger.info(
                        "PrintWindow %s for hwnd=%s; falling back to mss while foreground",
                        reason,
                        geom.hwnd,
                    )
                    self._logged_pw_fallback = True
                frame = self._grab_mss(geom)
        else:
            frame = self._grab_mss(geom)

        if (frame is None or frame.shape != (geom.height, geom.width, 3)
                or geom != self.window.geometry()
                or (self._grabber is None and _is_blank_frame(frame))):
            self.reset_freeze()
            return None

        captured_at = time.monotonic()
        thumb = FreezeDetector._thumb(frame)
        dhash = compute_dhash(thumb)
        with self._freeze_lock:
            frozen = self._freeze_detector.update(frame, captured_at, dhash=dhash, thumb=thumb)
        return CapturedFrame(image_bgr=frame, ts=now, geometry=geom, dhash=dhash, frozen=frozen)

    def is_frozen(self, ts: float | None = None) -> bool:
        with self._freeze_lock:
            return self._freeze_detector.is_frozen(ts=ts)

    def reset_freeze(self) -> None:
        with self._freeze_lock:
            self._freeze_detector.reset()

    def close(self) -> None:
        with self._mss_lock:
            instances = list(self._mss_instances)
            self._mss_instances.clear()
        self._local.mss = None
        for inst in instances:
            try:
                inst.close()
            except Exception:
                pass
