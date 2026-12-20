from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from farmbot.calibration import Box, CalibrationProfile, resolve_roi
from farmbot.vision.ocr import normalize_tr, parse_coordinates, parse_target_header

_RED_HUE_RANGES: list[tuple[int, int]] = [(0, 9), (168, 179)]
_BLUE_HUE_RANGES: list[tuple[int, int]] = [(95, 130)]

_TARGET_HP_ROWS: list[int] = [1, 2, 4, 5]
_PLAYER_HP_ROWS: list[int] = [1, 2, 3, 4, 6, 7, 8]
_PLAYER_SP_ROWS: list[int] = [1, 2, 3, 4, 6, 7, 8, 9]

_PCT_VALUE_RE = re.compile(r"(?:%\s*(\d{1,3}(?:[.,]\d+)?))|(?:(\d{1,3}(?:[.,]\d+)?)\s*%)")
_GM_TAG_RE = re.compile(r"\[\s*(?:gm|ga|sgm)\s*\]", re.IGNORECASE)

_CAPTCHA_KEYWORDS: tuple[str, ...] = (
    "captcha",
    "robot degil",
    "robot olmadig",
    "guvenlik kodu",
    "insan misin",
    "are you human",
    "verify human",
    "verify you",
)
_CAPTCHA_VERIFY_CONTEXT: tuple[str, ...] = (
    "captcha",
    "robot",
    "insan",
    "guvenlik",
    "kod",
    "hesap",
)
_DEATH_KEYWORDS: tuple[str, ...] = (
    "burada basla",
    "sehirde basla",
    "oldunuz",
    "karakterin oldu",
    "karakteriniz oldu",
)
_DISCONNECT_KEYWORDS: tuple[str, ...] = (
    "sunucuyla baglanti",
    "baglanti koptu",
    "baglanti kesildi",
    "yeniden baglan",
    "disconnect",
)
_WHISPER_KEYWORDS: tuple[str, ...] = ("fisilti", "whisper")
_INVENTORY_FULL_KEYWORDS: tuple[str, ...] = ("envanter dolu", "yer yok", "inventory full")

def has_options_menu(text: str) -> bool:
    normalized = normalize_tr(text)
    entries = (
        ("sistem secenekleri", "sistem ayarlari", "system options"),
        ("oyun secenekleri", "oyun ayarlari", "game options"),
        ("karakter sec", "select character"),
        ("oyuna don", "return to game"),
        ("oyundan cik", "exit game"),
    )
    return sum(any(label in normalized for label in group) for group in entries) >= 2


def dismissible_panel(text: str) -> str | None:
    if has_options_menu(text):
        return "options_menu"
    lines = [normalize_tr(line) for line in text.splitlines()]
    if any(re.search(r"\b(?:yukseltme esyalari|upgrade items)\b", line) for line in lines):
        return "upgrade_panel"
    if any(
        re.match(r"^(?:envanter|inventory)\b", line)
        and not any(warning in line for warning in _INVENTORY_FULL_KEYWORDS)
        for line in lines
    ):
        return "inventory_panel"
    return None


_MIN_OCR_STD = 2.0


@dataclass
class HudSnapshot:
    target_present: bool
    target_hp_pct: float | None
    target_raw_name: str
    player_hp_pct: float | None
    player_sp_pct: float | None
    coords: tuple[int, int] | None
    death_signal: bool
    disconnect_signal: bool
    captcha_signal: bool
    modal_text: str
    whisper_signal: bool = False
    gm_signal: bool = False
    inventory_full_signal: bool = False


def _has_captcha_signal(norm_text: str) -> bool:
    if not norm_text:
        return False
    if any(kw in norm_text for kw in _CAPTCHA_KEYWORDS):
        return True
    return "dogrula" in norm_text and any(ctx in norm_text for ctx in _CAPTCHA_VERIFY_CONTEXT)


def _crop_box(frame_bgr: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return frame_bgr[y1:y2, x1:x2]


def _select_rows(
    crop_bgr: np.ndarray,
    row_slice: slice | None = None,
    row_indices: list[int] | None = None,
) -> np.ndarray:
    height = crop_bgr.shape[0]
    if row_indices is not None:
        valid = [idx for idx in row_indices if 0 <= idx < height]
        if not valid:
            return crop_bgr[0:0, :, :]
        return crop_bgr[valid, :, :]
    if row_slice is not None:
        return crop_bgr[row_slice, :, :]
    return crop_bgr


def _contiguous_filled_cols(col_filled: np.ndarray, max_gap: int = 2) -> int:
    """Count filled columns scanning left-to-right, allowing brief gaps <= max_gap px."""
    total_cols = int(col_filled.size)
    if total_cols == 0:
        return 0
    # Require fill to start near the left edge of the track
    first_idx = -1
    for i in range(min(4, total_cols)):
        if col_filled[i]:
            first_idx = i
            break
    if first_idx < 0:
        return 0

    filled = 0
    gap = 0
    for i in range(first_idx, total_cols):
        if col_filled[i]:
            filled += 1
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return filled


def measure_bar_fill_pct(
    crop_bgr: np.ndarray,
    hue_ranges: list[tuple[int, int]],
    min_sat: int,
    min_val: int,
    row_slice: slice | None = None,
    row_indices: list[int] | None = None,
) -> float:
    """Measure horizontal fill percentage of a BGR bar crop using majority-vote HSV columns."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return 0.0

    sub = _select_rows(crop_bgr, row_slice=row_slice, row_indices=row_indices)
    if sub.size == 0:
        return 0.0

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    hue_mask = np.zeros(h_ch.shape, dtype=bool)
    for lo, hi in hue_ranges:
        hue_mask |= (h_ch >= lo) & (h_ch <= hi)

    mask = hue_mask & (s_ch >= min_sat) & (v_ch >= min_val)
    col_filled = np.mean(mask, axis=0) >= 0.45
    filled_count = _contiguous_filled_cols(col_filled, max_gap=2)
    return 100.0 * float(filled_count) / float(col_filled.size)


def _has_empty_bar_track(crop_bgr: np.ndarray, row_indices: list[int] | None = None) -> bool:
    """Return True iff crop resembles a dark, low-saturation empty HUD bar interior."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return False
    if int(crop_bgr.max()) == 0:
        return False

    sub = _select_rows(crop_bgr, row_indices=row_indices)
    if sub.size == 0:
        return False

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    if float(np.mean(v_ch)) >= 90.0:
        return False
    empty_px = (v_ch >= 10) & (v_ch <= 85) & (s_ch <= 65)
    return float(np.mean(empty_px)) >= 0.35


def _has_dark_neutral_track(crop_bgr: np.ndarray, row_indices: list[int] | None = None) -> bool:
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return False
    if int(crop_bgr.max()) == 0:
        return False
    if float(np.std(crop_bgr)) < 1.5:
        return False

    sub = _select_rows(crop_bgr, row_indices=row_indices)
    if sub.size == 0:
        return False

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    dark_neutral = (s_ch < 60) & (v_ch >= 10) & (v_ch <= 75)
    if float(np.mean(dark_neutral)) < 0.45 or not (10.0 <= float(np.mean(v_ch)) <= 75.0):
        return False
    if sub.shape[0] >= 2:
        v_diff = np.abs(np.diff(v_ch.astype(np.float32), axis=0))
        if float(np.mean(v_diff)) >= 18.0:
            return False
    return True


def _target_red_cols(crop_bgr: np.ndarray) -> np.ndarray:
    """Return boolean mask of columns filled with target HP red across body rows."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3 or int(crop_bgr.max()) == 0:
        return np.zeros((0,), dtype=bool)
    sub_t = _select_rows(crop_bgr, row_indices=_TARGET_HP_ROWS)
    if sub_t.size == 0:
        return np.zeros((0,), dtype=bool)
    hsv_t = cv2.cvtColor(sub_t, cv2.COLOR_BGR2HSV)
    h_t = hsv_t[:, :, 0]
    hue_t = np.zeros(h_t.shape, dtype=bool)
    for lo, hi in _RED_HUE_RANGES:
        hue_t |= (h_t >= lo) & (h_t <= hi)
    mask_t = hue_t & (hsv_t[:, :, 1] >= 100) & (hsv_t[:, :, 2] >= 80)
    return np.mean(mask_t, axis=0) >= 0.45


def _measure_target_hp(
    frame_bgr: np.ndarray,
    target_hp_box: Box | None,
    right_limit: int,
    has_white_name_text: bool,
) -> tuple[float, bool, bool]:
    """Measure target HP supporting Alfa2's rightward shift for long target names."""
    if target_hp_box is None:
        return (0.0, False, False)
    x1, y1, x2, y2 = target_hp_box
    track_w = max(1, x2 - x1)
    target_hp_crop = _crop_box(frame_bgr, target_hp_box)

    # Primary unshifted scan (preserves exact behavior for standard bars & unit tests)
    col_t = _target_red_cols(target_hp_crop)
    if col_t.size > 0:
        contiguous_target_cols = _contiguous_filled_cols(col_t, max_gap=2)
        raw_target_hp = 100.0 * float(contiguous_target_cols) / float(col_t.size)
        if contiguous_target_cols >= 2 and raw_target_hp >= 0.5:
            return (raw_target_hp, True, False)

    # Shifted scan strictly left of Çark exclusion (handles long Metin names)
    scan_x1 = max(0, x1 - 4)
    scan_x2 = max(x2, min(frame_bgr.shape[1], right_limit))
    if scan_x2 > scan_x1:
        col_s = _target_red_cols(frame_bgr[y1:y2, scan_x1:scan_x2])
        max_start_x = min(x1 + 60, scan_x2 - 2)
        n = int(col_s.size)
        i = 0
        while i < n:
            if not col_s[i]:
                i += 1
                continue
            start_x = scan_x1 + i
            if start_x > max_start_x:
                break
            filled = 0
            gap = 0
            j = i
            while j < n:
                if col_s[j]:
                    filled += 1
                    gap = 0
                else:
                    gap += 1
                    if gap > 2:
                        break
                j += 1
            valid_len = filled >= 4 or (filled >= 2 and has_white_name_text)
            not_wide_wash = not (filled > track_w + 15 and not has_white_name_text)
            if valid_len and not_wide_wash:
                raw_hp = min(100.0, 100.0 * float(min(filled, track_w)) / float(track_w))
                if raw_hp >= 0.5:
                    return (raw_hp, True, False)
            i = j

    has_empty_track = _has_dark_neutral_track(target_hp_crop, row_indices=_TARGET_HP_ROWS)
    if not has_empty_track and has_white_name_text:
        for off in (10, 20, 30):
            sx1 = x1 + off
            sx2 = sx1 + track_w
            if sx2 <= scan_x2 and _has_dark_neutral_track(
                frame_bgr[y1:y2, sx1:sx2], row_indices=_TARGET_HP_ROWS
            ):
                has_empty_track = True
                break
    return (0.0, False, has_empty_track)


def _has_white_hud_text(crop_bgr: np.ndarray) -> bool:
    """Detect crisp bright low-saturation HUD text against a darker backing."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return False
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    min_rgb = np.min(crop_bgr, axis=2)
    max_rgb = np.max(crop_bgr, axis=2)
    white_mask = ((hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 185)) | (
        (min_rgb >= 180) & ((max_rgb - min_rgb) <= 55)
    )
    white_frac = float(np.mean(white_mask))
    if white_frac < 0.01:
        return False
    dark_frac = float(np.mean(hsv[:, :, 2] <= 80))
    return dark_frac >= 0.25


def _parse_hp_pct_hint(raw: str) -> float | None:
    if not raw:
        return None
    m = _PCT_VALUE_RE.search(raw)
    if not m:
        return None
    num = m.group(1) or m.group(2)
    try:
        val = float(num.replace(",", "."))
    except ValueError:
        return None
    return val if 0.0 <= val <= 100.0 else None


def parse_coords_text(raw: str) -> tuple[int, int] | None:
    """Parse strict coordinate pairs such as '613;318', '613, 318', or '613 318'."""
    return parse_coordinates(raw)


class HudReader:
    def __init__(
        self,
        profile: CalibrationProfile,
        ocr_engine: Any = None,
        modal_ocr_interval_sec: float = 0.8,
        coords_ocr_interval_sec: float = 0.0,
        target_name_ocr_interval_sec: float = 0.0,
        chat_ocr_interval_sec: float = 0.0,
    ) -> None:
        self.profile = profile
        self.ocr_engine = ocr_engine
        self.modal_ocr_interval_sec = float(modal_ocr_interval_sec)
        self.coords_ocr_interval_sec = float(coords_ocr_interval_sec)
        self.target_name_ocr_interval_sec = float(target_name_ocr_interval_sec)
        self.chat_ocr_interval_sec = float(chat_ocr_interval_sec)
        self._last_modal_ocr_ts: float | None = None
        self._last_modal_text: str = ""
        self._last_coords_ocr_ts: float | None = None
        self._last_coords: tuple[int, int] | None = None
        self._last_target_name_ocr_ts: float | None = None
        self._last_target_name: str = ""
        self._last_chat_ocr_ts: float | None = None
        self._last_chat_text: str = ""

    def _box(self, name: str, width: int, height: int) -> Box | None:
        roi = self.profile.rois.get(name)
        if roi is None:
            return None
        return resolve_roi(
            roi,
            width,
            height,
            proportional=self.profile.use_proportional_fallback,
        )

    def _call_ocr(
        self,
        region_name: str,
        crop: np.ndarray,
        scale: int = 4,
        mode: str = "auto",
    ) -> str:
        if self.ocr_engine is None or crop.size == 0:
            return ""
        if hasattr(self.ocr_engine, "read_fast"):
            try:
                return str(self.ocr_engine.read_fast(crop, scale=scale, mode=mode) or "").strip()
            except TypeError:
                return str(self.ocr_engine.read_fast(crop, scale=scale) or "").strip()
        if hasattr(self.ocr_engine, "read_text"):
            return str(self.ocr_engine.read_text(region_name, crop) or "").strip()
        return ""

    def _has_visual_content(self, crop: np.ndarray) -> bool:
        return crop.size > 0 and float(np.std(crop)) >= _MIN_OCR_STD

    def _read_modal_text(self, frame_bgr: np.ndarray, width: int, height: int, now: float) -> str:
        if self.ocr_engine is None:
            return ""

        seen_boxes: set[Box] = set()
        candidates: list[tuple[str, np.ndarray]] = []
        for region_name in ("death_dialog", "captcha_region", "inventory_panel"):
            box = self._box(region_name, width, height)
            if box is None or box in seen_boxes:
                continue
            seen_boxes.add(box)
            crop = _crop_box(frame_bgr, box)
            if not self._has_visual_content(crop):
                continue
            candidates.append((region_name, crop))

        if not candidates:
            self._last_modal_text = ""
            return ""

        if (
            self.modal_ocr_interval_sec > 0.0
            and self._last_modal_ocr_ts is not None
            and (now - self._last_modal_ocr_ts) < self.modal_ocr_interval_sec
        ):
            return self._last_modal_text

        parts: list[str] = []
        for region_name, crop in candidates:
            text = self._call_ocr(region_name, crop, scale=1, mode="auto")
            if region_name == "inventory_panel" and dismissible_panel(text) not in (
                "inventory_panel", "upgrade_panel"
            ):
                continue
            if text:
                parts.append(text)
        result = "\n".join(parts)
        self._last_modal_ocr_ts = now
        self._last_modal_text = result
        return result

    def _read_chat_text(self, frame_bgr: np.ndarray, width: int, height: int, now: float) -> str:
        if self.ocr_engine is None or self.chat_ocr_interval_sec <= 0.0:
            return ""
        chat_box = self._box("chat_box", width, height)
        if chat_box is None:
            return ""
        crop = _crop_box(frame_bgr, chat_box)
        if not self._has_visual_content(crop):
            return ""
        if (
            self._last_chat_ocr_ts is not None
            and (now - self._last_chat_ocr_ts) < self.chat_ocr_interval_sec
        ):
            return self._last_chat_text
        text = self._call_ocr("chat_box", crop, scale=2, mode="white")
        self._last_chat_ocr_ts = now
        self._last_chat_text = text
        return text

    def read_coords_only(
        self,
        frame_bgr: np.ndarray | None,
    ) -> tuple[int, int] | None:
        """Fast path reading only minimap coordinates for live WASD route recording."""
        if (
            self.ocr_engine is None
            or frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim != 3
        ):
            return None
        height, width = frame_bgr.shape[:2]
        coords_box = self._box("coords", width, height)
        if coords_box is None:
            return None
        coords_crop = _crop_box(frame_bgr, coords_box)
        if not self._has_visual_content(coords_crop):
            return None
        return parse_coords_text(
            self._call_ocr("coords", coords_crop, scale=4, mode="white")
        )

    def read(
        self,
        frame_bgr: np.ndarray | None,
        read_text: bool = True,
        now: float | None = None,
        *,
        coords_ocr_interval_sec: float | None = None,
    ) -> HudSnapshot:
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim != 3
            or frame_bgr.shape[0] < 8
            or frame_bgr.shape[1] < 8
        ):
            return HudSnapshot(
                target_present=False,
                target_hp_pct=None,
                target_raw_name="",
                player_hp_pct=None,
                player_sp_pct=None,
                coords=None,
                death_signal=False,
                disconnect_signal=False,
                captcha_signal=False,
                modal_text="",
            )

        ts = float(now) if now is not None else time.monotonic()
        height, width = frame_bgr.shape[:2]

        # Target name gating & bounds (computed before HP scan to guard shifted runs)
        target_name_box = self._box("target_name", width, height)
        name_crop = (
            _crop_box(frame_bgr, target_name_box)
            if target_name_box is not None
            else np.empty((0, 0, 3), dtype=np.uint8)
        )
        has_white_name_text = (
            _has_white_hud_text(name_crop) if target_name_box is not None else False
        )
        cark_box = self._box("target_x_cark_exclusion", width, height)
        target_bar_box = self._box("target_bar", width, height)

        # Target HP track (supports shifted bars for long Metin names, left of Çark)
        target_hp_box = self._box("target_hp_track", width, height)
        if cark_box is not None:
            right_limit = cark_box[0]
        elif target_hp_box is not None:
            right_limit = min(width, target_hp_box[2] + 30)
        else:
            right_limit = width
        raw_target_hp, has_hp_fill, has_empty_track = _measure_target_hp(
            frame_bgr, target_hp_box, right_limit, has_white_name_text
        )

        # Target name OCR (gated on HP bar track OR crisp white HUD text inside target_name,
        # widened rightward to capture trailing %XX.X on long Metin names)
        target_raw_name = ""
        if read_text and self.ocr_engine is not None and target_name_box is not None:
            if has_hp_fill or has_empty_track or has_white_name_text:
                if (
                    self.target_name_ocr_interval_sec > 0.0
                    and self._last_target_name_ocr_ts is not None
                    and (ts - self._last_target_name_ocr_ts) < self.target_name_ocr_interval_sec
                ):
                    target_raw_name = self._last_target_name
                else:
                    ocr_x2 = target_name_box[2]
                    if cark_box is not None:
                        ocr_x2 = max(ocr_x2, min(width, cark_box[0]))
                    elif target_bar_box is not None:
                        ocr_x2 = max(ocr_x2, min(width, target_bar_box[2]))
                    elif target_hp_box is not None:
                        ocr_x2 = max(ocr_x2, min(width, target_hp_box[2] + 30))
                    ocr_name_crop = frame_bgr[
                        target_name_box[1] : target_name_box[3],
                        target_name_box[0] : ocr_x2,
                    ]
                    target_raw_name = self._call_ocr(
                        "target_name", ocr_name_crop, scale=3, mode="white"
                    )
                    self._last_target_name_ocr_ts = ts
                    self._last_target_name = target_raw_name

        norm_name = normalize_tr(target_raw_name)
        parsed_lvl, _ = parse_target_header(target_raw_name)
        parsed_hp_hint = _parse_hp_pct_hint(target_raw_name)
        has_name_hint = bool(target_raw_name) and (
            parsed_lvl is not None or parsed_hp_hint is not None or "metin" in norm_name
        )
        target_present = bool(has_hp_fill or has_empty_track or has_name_hint)
        target_hp_pct: float | None = (
            float(raw_target_hp) if (has_hp_fill or has_empty_track) else None
        )

        # Player HP / SP (0.0 only when dark low-sat empty track is visible; otherwise None)
        player_hp_box = self._box("player_hp", width, height)
        player_hp_pct: float | None = None
        if player_hp_box is not None:
            hp_crop = _crop_box(frame_bgr, player_hp_box)
            if hp_crop.size > 0 and int(hp_crop.max()) > 0:
                val = measure_bar_fill_pct(
                    hp_crop,
                    _RED_HUE_RANGES,
                    min_sat=100,
                    min_val=100,
                    row_indices=_PLAYER_HP_ROWS,
                )
                if val > 0.0 or _has_empty_bar_track(hp_crop, row_indices=_PLAYER_HP_ROWS):
                    player_hp_pct = val

        player_sp_box = self._box("player_sp", width, height)
        player_sp_pct: float | None = None
        if player_sp_box is not None:
            sp_crop = _crop_box(frame_bgr, player_sp_box)
            if sp_crop.size > 0 and int(sp_crop.max()) > 0:
                val = measure_bar_fill_pct(
                    sp_crop,
                    _BLUE_HUE_RANGES,
                    min_sat=100,
                    min_val=90,
                    row_indices=_PLAYER_SP_ROWS,
                )
                if val > 0.0 or _has_empty_bar_track(sp_crop, row_indices=_PLAYER_SP_ROWS):
                    player_sp_pct = val

        # Coordinates, modal, and optional chat OCR
        coords: tuple[int, int] | None = None
        modal_text = ""
        chat_text = ""
        if read_text and self.ocr_engine is not None:
            coords_box = self._box("coords", width, height)
            if coords_box is not None:
                coords_crop = _crop_box(frame_bgr, coords_box)
                if self._has_visual_content(coords_crop):
                    interval = self.coords_ocr_interval_sec if coords_ocr_interval_sec is None else coords_ocr_interval_sec
                    if (
                        interval > 0.0
                        and self._last_coords_ocr_ts is not None
                        and (ts - self._last_coords_ocr_ts) < interval
                    ):
                        coords = self._last_coords
                    else:
                        coords = parse_coords_text(
                            self._call_ocr("coords", coords_crop, scale=4, mode="white")
                        )
                        self._last_coords_ocr_ts = ts
                        self._last_coords = coords
            modal_text = self._read_modal_text(frame_bgr, width, height, ts)
            chat_text = self._read_chat_text(frame_bgr, width, height, ts)

        norm_modal = normalize_tr(modal_text)
        combined_raw = f"{modal_text} {chat_text}".strip()
        norm_combined = normalize_tr(combined_raw)

        captcha_signal = _has_captcha_signal(norm_modal)
        death_signal = any(kw in norm_modal for kw in _DEATH_KEYWORDS)
        disconnect_signal = any(kw in norm_modal for kw in _DISCONNECT_KEYWORDS)
        gm_signal = bool(_GM_TAG_RE.search(combined_raw))
        whisper_signal = any(kw in norm_combined for kw in _WHISPER_KEYWORDS)
        inventory_full_signal = any(kw in norm_combined for kw in _INVENTORY_FULL_KEYWORDS)

        return HudSnapshot(
            target_present=target_present,
            target_hp_pct=target_hp_pct,
            target_raw_name=target_raw_name,
            player_hp_pct=player_hp_pct,
            player_sp_pct=player_sp_pct,
            coords=coords,
            death_signal=death_signal,
            disconnect_signal=disconnect_signal,
            captcha_signal=captcha_signal,
            modal_text=modal_text,
            whisper_signal=whisper_signal,
            gm_signal=gm_signal,
            inventory_full_signal=inventory_full_signal,
        )
