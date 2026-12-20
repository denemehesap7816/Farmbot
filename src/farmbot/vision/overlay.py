from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from farmbot.calibration import Box
from farmbot.vision.detector import Detection
from farmbot.vision.device import DeviceDecision
from farmbot.vision.hud import HudSnapshot

try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL_AVAILABLE = True
except Exception:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    _PIL_AVAILABLE = False

_TR_ASCII_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "C",
        "ğ": "g",
        "Ğ": "G",
        "ı": "i",
        "İ": "I",
        "ö": "o",
        "Ö": "O",
        "ş": "s",
        "Ş": "S",
        "ü": "u",
        "Ü": "U",
    }
)

_WINDOWS_FONTS = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or "") / "Fonts"

_FONT_CANDIDATES: tuple[str, ...] = (
    str(_WINDOWS_FONTS / "seguisb.ttf"),
    str(_WINDOWS_FONTS / "segoeui.ttf"),
    str(_WINDOWS_FONTS / "arial.ttf"),
    str(_WINDOWS_FONTS / "tahoma.ttf"),
    "seguisb.ttf",
    "arial.ttf",
)

_FONT_CACHE: dict[int, Any] = {}

# BGR colors
_COLOR_ACCEPTED = (48, 220, 64)
_COLOR_REJECTED = (48, 120, 240)
_COLOR_EXCL_FILL = (20, 18, 95)
_COLOR_EXCL_BORDER = (50, 50, 185)
_COLOR_TOP_BAR_BG = (18, 20, 26)
_COLOR_TOP_BAR_BORDER = (60, 68, 82)
_COLOR_CAPTCHA_BG = (30, 30, 220)
_COLOR_CAPTCHA_BORDER = (90, 90, 255)
_COLOR_DEATH_BG = (24, 24, 155)
_COLOR_DEATH_BORDER = (70, 70, 225)
_COLOR_DISCONNECT_BG = (18, 92, 210)
_COLOR_DISCONNECT_BORDER = (60, 145, 255)
_COLOR_GM_BG = (150, 25, 165)
_COLOR_GM_BORDER = (220, 95, 235)
_COLOR_WHISPER_BG = (165, 95, 18)
_COLOR_WHISPER_BORDER = (235, 155, 70)
_COLOR_INVFULL_BG = (20, 125, 190)
_COLOR_INVFULL_BORDER = (60, 185, 245)
_COLOR_PLAYER_BOX = (220, 200, 50)
_COLOR_SAFE_RECT = (140, 190, 80)
_COLOR_BLACKLIST = (40, 40, 235)
_COLOR_TEXT_WHITE = (245, 245, 248)
_COLOR_TEXT_MUTED = (185, 195, 210)


def _to_ascii(text: str) -> str:
    return text.translate(_TR_ASCII_MAP)


def _load_pil_font(size: int) -> Any | None:
    if not _PIL_AVAILABLE or ImageFont is None:
        return None
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for candidate in _FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(candidate, size=size)
            _FONT_CACHE[size] = font
            return font
        except OSError:
            continue
    _FONT_CACHE[size] = None
    return None


def _draw_text_batch(
    canvas_bgr: np.ndarray,
    items: list[tuple[str, int, int, tuple[int, int, int], int]],
) -> None:
    """Draw (text, x, y, bgr_color, font_size) items using crop-scoped PIL UTF-8 when available."""
    if not items:
        return
    height, width = canvas_bgr.shape[:2]
    if height <= 0 or width <= 0:
        return

    if _PIL_AVAILABLE and Image is not None and ImageDraw is not None:
        font_probe = _load_pil_font(items[0][4])
        if font_probe is not None:
            # Compute bounding box covering all text draws so we only convert that slice.
            min_x = max(0, min(int(x) for _, x, _, _, _ in items))
            min_y = max(0, min(int(y) for _, _, y, _, _ in items))
            max_y = min(
                height,
                max(int(y) + int(size * 1.6) + 4 for _, _, y, _, size in items),
            )
            max_x = min(
                width,
                max(int(x) + len(t) * int(size * 0.75) + 12 for t, x, _, _, size in items),
            )
            if max_x > min_x and max_y > min_y:
                roi_bgr = canvas_bgr[min_y:max_y, min_x:max_x]
                rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                draw = ImageDraw.Draw(img)
                for text, x, y, bgr, size in items:
                    font = _load_pil_font(size) or font_probe
                    rgb_color = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
                    draw.text((int(x) - min_x, int(y) - min_y), text, fill=rgb_color, font=font)
                canvas_bgr[min_y:max_y, min_x:max_x] = cv2.cvtColor(
                    np.asarray(img), cv2.COLOR_RGB2BGR
                )
            return

    for text, x, y, bgr, size in items:
        scale = max(0.35, min(0.9, size / 30.0))
        thickness = 2 if size >= 18 else 1
        cv2.putText(
            canvas_bgr,
            _to_ascii(text),
            (int(x), int(y + size - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            bgr,
            thickness,
            cv2.LINE_AA,
        )


def _draw_exclusions(canvas: np.ndarray, exclusions: Sequence[Box]) -> None:
    if not exclusions:
        return
    h, w = canvas.shape[:2]
    fill_arr = np.array(_COLOR_EXCL_FILL, dtype=np.uint8)
    step = 18
    for ex1, ey1, ex2, ey2 in exclusions:
        x1 = max(0, min(w, int(ex1)))
        y1 = max(0, min(h, int(ey1)))
        x2 = max(x1, min(w, int(ex2)))
        y2 = max(y1, min(h, int(ey2)))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = canvas[y1:y2, x1:x2]
        roi[:] = cv2.addWeighted(
            np.full_like(roi, fill_arr),
            0.30,
            roi,
            0.70,
            0.0,
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _COLOR_EXCL_BORDER, 1)
        box_w = x2 - x1
        box_h = y2 - y1
        for offset in range(-box_h, box_w, step):
            lx1 = x1 + offset
            ly1 = y1
            lx2 = lx1 + box_h
            ly2 = y2
            if lx1 < x1:
                ly1 += x1 - lx1
                lx1 = x1
            if lx2 > x2:
                ly2 -= lx2 - x2
                lx2 = x2
            if lx1 <= lx2 and ly1 <= ly2:
                cv2.line(canvas, (lx1, ly1), (lx2, ly2), (38, 36, 130), 1)


def _fmt_pct(value: float | None) -> str:
    return f"{value:.0f}%" if value is not None else "--"


def _fmt_detection_label(det: Detection) -> str:
    parts: list[str] = []
    if det.label:
        parts.append(det.label)
    if det.track_id is not None:
        parts.append(f"#{det.track_id}")
    if det.level is not None:
        parts.append(f"Lv.{det.level}")
    if det.accepted and det.rule_priority is not None:
        parts.append(f"P{det.rule_priority}")
    parts.append(det.source)
    parts.append(f"{det.score:.2f}")
    if not det.accepted and det.reject_reason:
        parts.append(f"[{det.reject_reason}]")
    return " | ".join(parts)


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def render_overlay(
    frame_bgr: np.ndarray,
    hud: HudSnapshot,
    detections: list[Detection],
    state: str,
    planned_action: str,
    device: DeviceDecision | None,
    fps: float,
    exclusions: Sequence[Box] = (),
    *,
    blacklist_points: Sequence[tuple[int, int]] = (),
    player_exclusion_box: Box | None = None,
    safe_playfield_rect: Box | None = None,
    capture_ms: float | None = None,
    ocr_ms: float | None = None,
    detect_ms: float | None = None,
) -> np.ndarray:
    """Render an annotated diagnostic frame without mutating the source array."""
    canvas = frame_bgr.copy()
    if canvas.size == 0 or canvas.ndim != 3:
        return canvas
    height, width = canvas.shape[:2]
    is_tiny = height < 36 or width < 80
    text_items: list[tuple[str, int, int, tuple[int, int, int], int]] = []

    # 1. Exclusion zones & optional diagnostic rectangles
    _draw_exclusions(canvas, exclusions)
    if safe_playfield_rect is not None:
        sx1 = max(0, min(width - 1, int(safe_playfield_rect[0])))
        sy1 = max(0, min(height - 1, int(safe_playfield_rect[1])))
        sx2 = max(sx1, min(width - 1, int(safe_playfield_rect[2])))
        sy2 = max(sy1, min(height - 1, int(safe_playfield_rect[3])))
        if sx2 > sx1 and sy2 > sy1:
            cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), _COLOR_SAFE_RECT, 1)
    if player_exclusion_box is not None:
        px1 = max(0, min(width - 1, int(player_exclusion_box[0])))
        py1 = max(0, min(height - 1, int(player_exclusion_box[1])))
        px2 = max(px1, min(width - 1, int(player_exclusion_box[2])))
        py2 = max(py1, min(height - 1, int(player_exclusion_box[3])))
        if px2 > px1 and py2 > py1:
            cv2.rectangle(canvas, (px1, py1), (px2, py2), _COLOR_PLAYER_BOX, 1)

    for bx, by in blacklist_points:
        cx = max(0, min(width - 1, int(bx)))
        cy = max(0, min(height - 1, int(by)))
        cv2.line(canvas, (cx - 6, cy - 6), (cx + 6, cy + 6), _COLOR_BLACKLIST, 2)
        cv2.line(canvas, (cx - 6, cy + 6), (cx + 6, cy - 6), _COLOR_BLACKLIST, 2)

    # 2. Detections (rejected first so accepted boxes render cleanly on top)
    ordered = sorted(detections, key=lambda d: (1 if d.accepted else 0, d.score))
    for det in ordered:
        x1 = max(0, min(width - 1, int(det.box[0])))
        y1 = max(0, min(height - 1, int(det.box[1])))
        x2 = max(x1, min(width - 1, int(det.box[2])))
        y2 = max(y1, min(height - 1, int(det.box[3])))

        color = _COLOR_ACCEPTED if det.accepted else _COLOR_REJECTED
        thickness = 2 if det.accepted else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        if not is_tiny:
            max_chars = max(4, (width - x1 - 12) // 7)
            label_text = _truncate_text(_fmt_detection_label(det), max_chars)
            tag_h = min(18, height)
            est_w = min(width - x1, max(40, len(label_text) * 7 + 10))
            tag_y1 = max(0, y1 - tag_h) if y1 >= tag_h else min(max(0, height - tag_h), y2 + 1)
            tag_y2 = min(height, tag_y1 + tag_h)
            if tag_y2 > tag_y1 and est_w > 0:
                cv2.rectangle(canvas, (x1, tag_y1), (min(width - 1, x1 + est_w), tag_y2), (16, 18, 22), -1)
                cv2.rectangle(canvas, (x1, tag_y1), (min(width - 1, x1 + est_w), tag_y2), color, 1)
                text_items.append((label_text, x1 + 4, tag_y1 + 2, color, 12))

        if det.accepted:
            cx = max(0, min(width - 1, int(det.click_point[0])))
            cy = max(0, min(height - 1, int(det.click_point[1])))
            cv2.circle(canvas, (cx, cy), min(6, max(2, min(width, height) // 8)), color, 2)
            cv2.line(canvas, (cx - 12, cy), (cx + 12, cy), color, 1)
            cv2.line(canvas, (cx, cy - 12), (cx, cy + 12), color, 1)

    if is_tiny:
        return canvas

    # 3. Compact top status bar (ROI-only blend)
    bar_h = min(height, min(40, max(32, height // 10)))
    bar_roi = canvas[0:bar_h, 0:width]
    bar_roi[:] = cv2.addWeighted(
        np.full_like(bar_roi, np.array(_COLOR_TOP_BAR_BG, dtype=np.uint8)),
        0.85,
        bar_roi,
        0.15,
        0.0,
    )
    if bar_h < height:
        cv2.line(canvas, (0, bar_h), (width, bar_h), _COLOR_TOP_BAR_BORDER, 1)

    coords_str = f"{hud.coords[0]};{hud.coords[1]}" if hud.coords is not None else "--"
    target_str = (
        f"{hud.target_raw_name or 'Hedef'} ({_fmt_pct(hud.target_hp_pct)})"
        if hud.target_present
        else "--"
    )
    vram_str = (
        f"{device.free_vram_mb}/{device.total_vram_mb}MB [{device.mode}]"
        if device is not None
        else "--"
    )
    timing_parts: list[str] = []
    if capture_ms is not None:
        timing_parts.append(f"cap:{capture_ms:.0f}ms")
    if ocr_ms is not None:
        timing_parts.append(f"ocr:{ocr_ms:.0f}ms")
    if detect_ms is not None:
        timing_parts.append(f"det:{detect_ms:.0f}ms")
    timing_str = f" | {' '.join(timing_parts)}" if timing_parts else ""

    max_bar_chars = max(10, (width - 16) // 6)
    line1 = _truncate_text(
        f"Durum: {state} | FPS: {fps:.1f}{timing_str} | VRAM: {vram_str} | "
        f"Koord: {coords_str} | HP/SP: {_fmt_pct(hud.player_hp_pct)}/{_fmt_pct(hud.player_sp_pct)}",
        max_bar_chars,
    )
    line2 = _truncate_text(f"Hedef: {target_str} | Eylem: {planned_action}", max_bar_chars)
    text_items.append((line1, 8, 2, _COLOR_TEXT_WHITE, 12))
    text_items.append((line2, 8, 18, _COLOR_TEXT_MUTED, 12))

    # 4. Prominent alert banners across top center (stacked cleanly)
    banners: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = []
    if hud.captcha_signal:
        banners.append(("CAPTCHA ALGILANDI - DURAKLATILDI", _COLOR_CAPTCHA_BG, _COLOR_CAPTCHA_BORDER))
    if hud.death_signal:
        banners.append(("OLUM ALGILANDI", _COLOR_DEATH_BG, _COLOR_DEATH_BORDER))
    if hud.disconnect_signal:
        banners.append(("BAGLANTI KOPTU", _COLOR_DISCONNECT_BG, _COLOR_DISCONNECT_BORDER))
    if getattr(hud, "gm_signal", False):
        banners.append(("GM MESAJI ALGILANDI", _COLOR_GM_BG, _COLOR_GM_BORDER))
    if getattr(hud, "whisper_signal", False):
        banners.append(("FISILTI ALGILANDI", _COLOR_WHISPER_BG, _COLOR_WHISPER_BORDER))
    if getattr(hud, "inventory_full_signal", False):
        banners.append(("ENVANTER DOLU", _COLOR_INVFULL_BG, _COLOR_INVFULL_BORDER))

    cur_y = bar_h + 6
    banner_w = min(max(1, width - 20), max(min(width, 320), int(width * 0.62)))
    banner_h = min(44, max(28, height // 9))
    font_sz = 18 if width >= 600 else 14
    for banner_text, bg_color, border_color in banners:
        if cur_y + 12 >= height:
            break
        bx1 = max(0, (width - banner_w) // 2)
        bx2 = min(width - 1, bx1 + banner_w)
        by2 = min(height - 1, cur_y + banner_h)
        cv2.rectangle(canvas, (bx1, cur_y), (bx2, by2), bg_color, -1)
        cv2.rectangle(canvas, (bx1, cur_y), (bx2, by2), border_color, 2)
        text_x = bx1 + max(10, (banner_w - len(banner_text) * int(font_sz * 0.56)) // 2)
        text_y = cur_y + max(4, (by2 - cur_y - font_sz) // 2 - 2)
        text_items.append((banner_text, text_x, text_y, (255, 255, 255), font_sz))
        cur_y = by2 + 6

    _draw_text_batch(canvas, text_items)
    return canvas


def save_overlay_png(
    image_bgr: np.ndarray,
    out_dir: Path,
    prefix: str = "test_overlay",
) -> Path:
    """Write a Unicode-safe PNG snapshot into out_dir and return its path."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode overlay image as PNG")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out_path = target_dir / f"{prefix}_{stamp}.png"
    out_path.write_bytes(encoded.tobytes())
    return out_path
