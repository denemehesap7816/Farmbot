from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from farmbot.calibration import CalibrationProfile
from farmbot.config import FarmMode, GlowProfile, TargetRule
from farmbot.vision.device import DeviceManager
from farmbot.vision.ocr import match_target_pattern, parse_target_header

logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]
DetectionSource = Literal["ocr_plate", "glow", "yolo", "fused"]

_SOURCE_RANK: dict[str, int] = {
    "ocr_plate": 3,
    "yolo": 2,
    "glow": 1,
    "fused": 4,
}


@dataclass
class Detection:
    box: Box
    click_point: tuple[int, int]
    source: DetectionSource
    label: str
    level: int | None
    confidence: float
    score: float
    rule_priority: int | None
    accepted: bool
    reject_reason: str | None
    track_id: int | None = None
    track_hits: int = 0


def iou(a: Box, b: Box) -> float:
    """Compute intersection-over-union between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def _boxes_overlap(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _point_in_any_box(pt: tuple[int, int], boxes: Sequence[Box]) -> bool:
    px, py = int(pt[0]), int(pt[1])
    return any(ex1 <= px < ex2 and ey1 <= py < ey2 for ex1, ey1, ex2, ey2 in boxes)


def _is_distant_stone(det: Detection, height: int) -> bool:
    # shortcut: screen position and stone size estimate distance, until calibrated depth is available.
    return det.click_point[1] < height * 0.34 or (
        det.source != "ocr_plate"
        and det.click_point[1] < height * 0.45
        and det.box[3] - det.box[1] < height * 0.032
    )


def _apply_exclusions_to_mask(mask: np.ndarray, exclusions: Sequence[Box]) -> None:
    if not exclusions:
        return
    h, w = mask.shape[:2]
    for ex1, ey1, ex2, ey2 in exclusions:
        x1 = max(0, min(w, int(ex1)))
        y1 = max(0, min(h, int(ey1)))
        x2 = max(x1, min(w, int(ex2)))
        y2 = max(y1, min(h, int(ey2)))
        mask[y1:y2, x1:x2] = 0


def _in_hsv_range(
    hsv: np.ndarray,
    low: tuple[int, int, int],
    high: tuple[int, int, int],
) -> np.ndarray:
    """Apply HSV range threshold with OpenCV hue wrap-around support (low_h > high_h)."""
    lh, ls, lv = int(low[0]), int(low[1]), int(low[2])
    hh, hs, hv = int(high[0]), int(high[1]), int(high[2])
    if lh <= hh:
        return cv2.inRange(
            hsv,
            np.array([lh, ls, lv], dtype=np.uint8),
            np.array([hh, hs, hv], dtype=np.uint8),
        )
    part_hi = cv2.inRange(
        hsv,
        np.array([lh, ls, lv], dtype=np.uint8),
        np.array([179, hs, hv], dtype=np.uint8),
    )
    part_lo = cv2.inRange(
        hsv,
        np.array([0, ls, lv], dtype=np.uint8),
        np.array([hh, hs, hv], dtype=np.uint8),
    )
    return cv2.bitwise_or(part_hi, part_lo)


_NAMEPLATE_DARK_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
_NAMEPLATE_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (14, 3))
_PLAYER_LEVEL_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 3))


def _find_player_nameplates(hsv: np.ndarray, exclusions: Sequence[Box]) -> list[Box]:
    green = cv2.inRange(hsv, (54, 150, 185), (66, 255, 255))
    _apply_exclusions_to_mask(green, exclusions)
    if not cv2.countNonZero(green):
        return []
    dark = cv2.dilate((hsv[:, :, 2] < 75).astype(np.uint8), _NAMEPLATE_DARK_KERNEL)
    seed = cv2.bitwise_and(green, green, mask=dark)
    groups = cv2.dilate(seed, _PLAYER_LEVEL_DILATE_KERNEL)
    contours, _ = cv2.findContours(groups, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        strokes = seed[y:y + h, x:x + w] > 0
        rows, cols = np.nonzero(strokes)
        if rows.size < 16:
            continue
        left, top = x + int(cols.min()), y + int(rows.min())
        right, bottom = x + int(cols.max()) + 1, y + int(rows.max()) + 1
        if not (16 <= right - left <= 75 and 6 <= bottom - top <= 15):
            continue
        if np.count_nonzero(strokes[:, 1:] != strokes[:, :-1], axis=1).max() < 4:
            continue
        nearby = hsv[max(0, top - 3):bottom + 3, right + 2:right + 160]
        outline = dark[max(0, top - 3):bottom + 3, right + 2:right + 160]
        if nearby.shape[1] < 2:
            continue
        white = (nearby[:, :, 1] <= 65) & (nearby[:, :, 2] >= 195) & (outline > 0)
        if np.count_nonzero(white) < 18 or np.count_nonzero(white[:, 1:] != white[:, :-1], axis=1).max() < 4:
            continue
        last_white = int(np.nonzero(white)[1].max())
        plate = (left, top, right + 3 + last_white, bottom)
        if not any(_boxes_overlap(plate, exclusion) for exclusion in exclusions):
            plates.append(plate)
    return plates


def find_nameplate_candidates(
    frame_bgr: np.ndarray,
    exclusions: Sequence[Box] = (),
    max_candidates: int = 16,
    hsv: np.ndarray | None = None,
) -> list[Box]:
    """Find dark-outlined gold Alfa2 nameplate bounding boxes sorted by pixel hits descending."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return []

    hsv_img = hsv if hsv is not None else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    raw_mask = cv2.inRange(
        hsv_img,
        np.array([16, 80, 160], dtype=np.uint8),
        np.array([26, 185, 255], dtype=np.uint8),
    )
    _apply_exclusions_to_mask(raw_mask, exclusions)

    # Real Alfa2 nameplates have a crisp dark outline/shadow (V < 65) right around gold strokes.
    # Intersecting with dilated dark pixels drops flat grass/sand/leaf blobs and uncouples text from sand.
    dark_mask = (hsv_img[:, :, 2] < 65).astype(np.uint8)
    dark_near = cv2.dilate(dark_mask, _NAMEPLATE_DARK_KERNEL, iterations=1)
    seed_mask = cv2.bitwise_and(raw_mask, raw_mask, mask=dark_near)

    dilated = cv2.dilate(seed_mask, _NAMEPLATE_DILATE_KERNEL, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored: list[tuple[int, Box]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        sub_mask = seed_mask[y : y + h, x : x + w]
        ys, xs = np.nonzero(sub_mask)
        if ys.size < 25:
            continue
        tx1 = int(x + xs.min())
        ty1 = int(y + ys.min())
        tx2 = int(x + xs.max()) + 1
        ty2 = int(y + ys.max()) + 1
        tw = tx2 - tx1
        th = ty2 - ty1
        if tw < 28 or th < 9 or tw > 280 or th > 28:
            continue
        if (tw / float(th)) < 1.6:
            continue
        sub_bin = sub_mask > 0
        if sub_bin.shape[1] >= 2:
            row_transitions = np.count_nonzero(sub_bin[:, 1:] != sub_bin[:, :-1], axis=1)
            max_transitions = int(row_transitions.max()) if row_transitions.size else 0
        else:
            max_transitions = 0
        if max_transitions < 4:
            continue
        box: Box = (tx1, ty1, tx2, ty2)
        if any(_boxes_overlap(box, ex) for ex in exclusions):
            continue
        hit_px = int(ys.size)
        scored.append((hit_px, box))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in scored[: max(0, int(max_candidates))]]


class GlowCooccurrenceDetector:
    """Detect multi-color Metin stones by compact emissive-core + halo + lower-base geometry."""

    def __init__(
        self,
        profiles: list[GlowProfile],
        exclusions: Sequence[Box] = (),
        min_w: int = 14,
        min_h: int = 18,
        max_w: int = 160,
        max_h: int = 175,
        min_core_fill: float = 0.08,
        min_core_sat: float = 12.0,
        min_aspect_hw: float = 0.78,
        max_aspect_hw: float = 1.75,
        max_dark_frac: float = 0.12,
        min_v_lift_p90: float = 39.0,
        min_aura_frac: float = 0.05,
        use_rock_base: bool = False,
    ) -> None:
        self.profiles = list(profiles)
        self.exclusions = list(exclusions)
        self.min_w = int(min_w)
        self.min_h = int(min_h)
        self.max_w = int(max_w)
        self.max_h = int(max_h)
        self.min_core_fill = float(min_core_fill)
        self.min_core_sat = float(min_core_sat)
        self.min_aspect_hw = float(min_aspect_hw)
        self.max_aspect_hw = float(max_aspect_hw)
        self.max_dark_frac = float(max_dark_frac)
        self.min_v_lift_p90 = float(min_v_lift_p90)
        self.min_aura_frac = float(min_aura_frac)
        self.use_rock_base = bool(use_rock_base)
        self._seed_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def _passes_metin_physics(
        self,
        frame_bgr: np.ndarray,
        hsv: np.ndarray,
        box: Box,
    ) -> tuple[bool, float, float]:
        """Reject non-Metin monsters, beams, dark pillars, and flat grass false hits.

        Returns (accepted, physics_bonus_0_to_1, ring_v_med).
        """
        bx1, by1, bx2, by2 = box
        height, width = hsv.shape[:2]
        bw = bx2 - bx1
        bh = by2 - by1
        pad = max(12, min(28, int(max(bw, bh) * 0.4)))
        rx1 = max(0, bx1 - pad)
        ry1 = max(0, by1 - pad)
        rx2 = min(width, bx2 + pad)
        ry2 = min(height, by2 + pad)

        ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
        ring_mask[(by1 - ry1) : (by2 - ry1), (bx1 - rx1) : (bx2 - rx1)] = False
        # Ignore HUD exclusion pixels (e.g. dark bottom bar / chat) when estimating ambient ground.
        for ex1, ey1, ex2, ey2 in self.exclusions:
            ox1 = max(rx1, int(ex1)) - rx1
            oy1 = max(ry1, int(ey1)) - ry1
            ox2 = min(rx2, int(ex2)) - rx1
            oy2 = min(ry2, int(ey2)) - ry1
            if ox2 > ox1 and oy2 > oy1:
                ring_mask[oy1:oy2, ox1:ox2] = False
        ring_v = hsv[ry1:ry2, rx1:rx2, 2][ring_mask]
        if ring_v.size == 0:
            return (True, 0.5, 0.0)

        ring_v_med = float(np.median(ring_v))
        ring_v_p75 = float(np.percentile(ring_v, 75))
        # Bypass ambient physics only on pure-black synthetic canvases (keep dark caves checked).
        if ring_v_med < 5.0 and ring_v_p75 < 15.0:
            return (True, 0.5, ring_v_med)

        is_dark_cave = ring_v_med < 40.0
        inner_v = hsv[by1:by2, bx1:bx2, 2].astype(np.float32)
        inner_s = hsv[by1:by2, bx1:bx2, 1].astype(np.float32)

        # Reject dark wooden pillars, gate calligraphy, and dark brown/black bears.
        very_dark_frac = float(np.mean(inner_v < 55.0))
        max_dark = max(self.max_dark_frac, 0.25) if is_dark_cave else self.max_dark_frac
        if very_dark_frac > max_dark:
            return (False, 0.0, ring_v_med)

        # Real Metin stones emit a bright corona lifted sharply above local ground.
        v_p90_lift = float(np.percentile(inner_v, 90)) - ring_v_med
        req_lift = min(self.min_v_lift_p90, max(20.0, ring_v_med * 0.9)) if is_dark_cave else self.min_v_lift_p90
        if v_p90_lift < req_lift:
            return (False, 0.0, ring_v_med)

        # Ensure saturated aura pixels exist above ambient background brightness.
        aura_v_floor = max(120.0, ring_v_med + 25.0) if is_dark_cave else max(155.0, ring_v_med + 25.0)
        aura_mask = (inner_v >= aura_v_floor) & (inner_s >= 95.0)
        aura_frac = float(np.mean(aura_mask))
        if aura_frac < self.min_aura_frac:
            return (False, 0.0, ring_v_med)

        # Speckled volcanic rock texture rejects smooth level-up beams and crisp calligraphy.
        gray = cv2.cvtColor(frame_bgr[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
        gy1 = int(bh * 0.15)
        gy2 = max(gy1 + 1, int(bh * 0.85))
        gx1 = int(bw * 0.15)
        gx2 = max(gx1 + 1, int(bw * 0.85))
        g_core = gray[gy1:gy2, gx1:gx2]
        if g_core.size >= 16:
            lap_std = float(cv2.Laplacian(g_core, cv2.CV_64F).std())
            if bh >= 80 and lap_std < 26.0:
                return (False, 0.0, ring_v_med)
            if lap_std > 76.0:
                return (False, 0.0, ring_v_med)

        lift_norm = max(0.0, min(1.0, (v_p90_lift - 40.0) / 60.0))
        aura_norm = max(0.0, min(1.0, aura_frac / 0.20))
        bonus = 0.55 * lift_norm + 0.45 * aura_norm
        return (True, bonus, ring_v_med)

    def detect(
        self,
        frame_bgr: np.ndarray,
        hsv: np.ndarray | None = None,
    ) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return []

        height, width = frame_bgr.shape[:2]
        hsv_img = hsv if hsv is not None else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        seed_kernel = self._seed_kernel
        rock_base_mask = None
        if self.use_rock_base:
            rock_base_mask = _in_hsv_range(hsv_img, (0, 0, 45), (179, 65, 185))
            _apply_exclusions_to_mask(rock_base_mask, self.exclusions)

        raw_hits: list[Detection] = []
        for profile in self.profiles:
            if not profile.enabled:
                continue

            core_mask = _in_hsv_range(hsv_img, profile.core_hsv_low, profile.core_hsv_high)
            halo_mask = _in_hsv_range(hsv_img, profile.halo_hsv_low, profile.halo_hsv_high)
            base_mask = _in_hsv_range(hsv_img, profile.base_hsv_low, profile.base_hsv_high)

            _apply_exclusions_to_mask(core_mask, self.exclusions)
            _apply_exclusions_to_mask(halo_mask, self.exclusions)
            _apply_exclusions_to_mask(base_mask, self.exclusions)
            if rock_base_mask is not None:
                base_mask = cv2.bitwise_or(base_mask, rock_base_mask)

            if int(cv2.countNonZero(core_mask)) == 0:
                continue

            # Seed strictly from compact emissive cores so adjacent tigers/props never fuse.
            dilated = cv2.dilate(core_mask, seed_kernel, iterations=1)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                if cw > 140 or ch > 160:
                    continue

                core_tight = core_mask[y : y + ch, x : x + cw]
                core_px = int(cv2.countNonZero(core_tight))
                if core_px < profile.min_core_px:
                    continue

                core_fill = core_px / float(max(1, cw * ch))
                if core_fill < self.min_core_fill:
                    continue

                core_s_mean = float(hsv_img[y : y + ch, x : x + cw, 1][core_tight > 0].mean())
                if core_s_mean < self.min_core_sat:
                    continue

                # Search downward/around the glowing cap for the colored halo and stone body.
                pad_x = max(14, min(32, cw // 2 + 12))
                pad_top = 12
                pad_bot = max(24, min(68, ch + 26))
                wx1 = max(0, x - pad_x)
                wy1 = max(0, y - pad_top)
                wx2 = min(width, x + cw + pad_x)
                wy2 = min(height, y + ch + pad_bot)

                core_sub = core_mask[wy1:wy2, wx1:wx2]
                halo_sub = halo_mask[wy1:wy2, wx1:wx2]
                base_sub = base_mask[wy1:wy2, wx1:wx2]

                halo_px = int(cv2.countNonZero(halo_sub))
                base_px = int(cv2.countNonZero(base_sub))
                if halo_px < profile.min_halo_px or base_px < profile.min_base_px:
                    continue

                c_ys, c_xs = np.nonzero(core_tight)
                b_ys, b_xs = np.nonzero(base_sub)
                core_cy_abs = y + float(c_ys.mean())
                core_cx_abs = x + float(c_xs.mean())
                base_cy_abs = wy1 + float(b_ys.mean())
                base_cx_abs = wx1 + float(b_xs.mean())

                # Reject upside-down bright animal bellies under orange fur.
                if base_cy_abs < core_cy_abs - 1.0:
                    continue
                if abs(base_cx_abs - core_cx_abs) > max(28.0, cw * 1.1):
                    continue

                combined = cv2.bitwise_or(cv2.bitwise_or(core_sub, halo_sub), base_sub)
                ys, xs = np.nonzero(combined)
                if ys.size == 0:
                    continue

                bx1 = wx1 + int(xs.min())
                by1 = wy1 + int(ys.min())
                bx2 = wx1 + int(xs.max()) + 1
                by2 = wy1 + int(ys.max()) + 1
                bw = bx2 - bx1
                bh = by2 - by1
                if bw < self.min_w or bh < self.min_h or bw > self.max_w or bh > self.max_h:
                    continue
                aspect_hw = bh / float(max(1, bw))
                if aspect_hw < self.min_aspect_hw or aspect_hw > self.max_aspect_hw:
                    continue
                box: Box = (bx1, by1, bx2, by2)
                ok_physics, physics_bonus, ring_v_med = self._passes_metin_physics(frame_bgr, hsv_img, box)
                if not ok_physics:
                    continue
                # Verify local halo pixels are actually elevated above exclusion-aware ring_v_med.
                if ring_v_med >= 5.0:
                    halo_ys, halo_xs = np.nonzero(halo_sub)
                    if halo_ys.size > 0:
                        halo_v = hsv_img[wy1:wy2, wx1:wx2, 2][halo_ys, halo_xs]
                        halo_floor = max(130.0, ring_v_med + 25.0) if ring_v_med < 40.0 else max(170.0, ring_v_med + 25.0)
                        if float(np.percentile(halo_v, 75)) < halo_floor:
                            continue

                cx = max(0, min(width - 1, int(round(core_cx_abs))))
                cy = max(0, min(height - 1, int(round(base_cy_abs))))

                core_ratio = core_px / float(max(1, profile.min_core_px))
                halo_ratio = halo_px / float(max(1, profile.min_halo_px))
                base_ratio = base_px / float(max(1, profile.min_base_px))
                strength = min(1.0, (core_ratio + halo_ratio + base_ratio) / 6.0)
                conf = round(0.38 + 0.27 * strength + 0.28 * physics_bonus, 4)

                raw_hits.append(
                    Detection(
                        box=box,
                        click_point=(cx, cy),
                        source="glow",
                        label=profile.name,
                        level=None,
                        confidence=conf,
                        score=conf,
                        rule_priority=None,
                        accepted=True,
                        reject_reason=None,
                    )
                )

        # Deduplicate overlapping or nested hits across profiles
        raw_hits.sort(key=lambda d: d.confidence, reverse=True)
        deduped: list[Detection] = []
        for hit in raw_hits:
            dup = False
            for existing in deduped:
                if iou(hit.box, existing.box) >= 0.35:
                    dup = True
                    break
                ix1 = max(hit.box[0], existing.box[0])
                iy1 = max(hit.box[1], existing.box[1])
                ix2 = min(hit.box[2], existing.box[2])
                iy2 = min(hit.box[3], existing.box[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0:
                    area_a = max(1, (hit.box[2] - hit.box[0]) * (hit.box[3] - hit.box[1]))
                    area_b = max(1, (existing.box[2] - existing.box[0]) * (existing.box[3] - existing.box[1]))
                    if (inter / float(min(area_a, area_b))) >= 0.55:
                        dup = True
                        break
            if dup:
                continue
            deduped.append(hit)
        return deduped


class YoloMetinDetector:
    """Optional YOLO detector that cleanly disables itself when no weights exist."""

    def __init__(self, model_path: str | None, device: str = "cpu") -> None:
        self.model_path = model_path
        self.device = device
        self.model: Any = None
        self.enabled = False

        if not model_path:
            return

        resolved_path: str | None = None
        if os.path.isfile(model_path):
            resolved_path = model_path
        elif not os.path.isabs(model_path):
            candidate = Path(__file__).resolve().parents[3] / model_path
            if candidate.is_file():
                resolved_path = str(candidate)
        if not resolved_path:
            return

        try:
            from ultralytics import YOLO

            self.model_path = resolved_path
            self.model = YOLO(resolved_path)
            self.enabled = True
        except Exception as exc:
            logger.warning("Failed to load YOLO model %s: %s", resolved_path, exc)
            self.model = None
            self.enabled = False

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not self.enabled or self.model is None or frame_bgr is None or frame_bgr.size == 0:
            return []

        try:
            results = self.model.predict(
                source=frame_bgr,
                device=self.device,
                half=self.device.startswith("cuda"),
                verbose=False,
            )
        except Exception as exc:
            logger.warning("YOLO predict failed: %s", exc)
            return []

        detections: list[Detection] = []
        for res in results:
            boxes = getattr(res, "boxes", None)
            names = getattr(res, "names", {})
            if boxes is None:
                continue
            for b in boxes:
                xyxy = b.xyxy[0].tolist()
                x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
                conf = float(b.conf[0].item()) if hasattr(b, "conf") else 0.0
                cls_id = int(b.cls[0].item()) if hasattr(b, "cls") else 0
                label = str(names.get(cls_id, "Metin")) if isinstance(names, dict) else "Metin"
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                detections.append(
                    Detection(
                        box=(x1, y1, x2, y2),
                        click_point=(cx, cy),
                        source="yolo",
                        label=label,
                        level=None,
                        confidence=conf,
                        score=conf,
                        rule_priority=None,
                        accepted=True,
                        reject_reason=None,
                    )
                )
        return detections


class HybridMetinDetector:
    """Combines OCR nameplate reading, 3-layer glow co-occurrence, and optional YOLO."""

    def __init__(
        self,
        profile: CalibrationProfile,
        rules: list[TargetRule],
        glow_profiles: list[GlowProfile],
        ocr: Any,
        device_mgr: DeviceManager,
        yolo_model_path: str | None = None,
        allow_unlabeled_glow: bool = True,
        click_y_offset: int = 42,
        device_decision: Any = None,
        max_candidates: int = 10,
        farm_mode: FarmMode = "metin",
    ) -> None:
        self.profile = profile
        self.rules = list(rules)
        self.farm_mode: FarmMode = farm_mode
        self.glow_profiles = list(glow_profiles)
        self.ocr = ocr
        self.device_mgr = device_mgr
        self.device_decision = device_decision if device_decision is not None else device_mgr.select_device()
        self.yolo = YoloMetinDetector(
            model_path=yolo_model_path,
            device=self.device_decision.yolo_device,
        )
        self.allow_unlabeled_glow = bool(allow_unlabeled_glow)
        self.click_y_offset = int(click_y_offset)
        self.max_candidates = max(0, int(max_candidates))
        self._glow_detector: GlowCooccurrenceDetector | None = None
        self._glow_detector_dims: tuple[int, int] | None = None

    def _get_glow_detector(self, width: int, height: int, glow_exclusions: list[Box]) -> GlowCooccurrenceDetector:
        dims = (width, height)
        if self._glow_detector is None or self._glow_detector_dims != dims:
            self._glow_detector = GlowCooccurrenceDetector(self.glow_profiles, exclusions=glow_exclusions)
            self._glow_detector_dims = dims
        else:
            self._glow_detector.profiles = list(self.glow_profiles)
            self._glow_detector.exclusions = list(glow_exclusions)
        return self._glow_detector

    def _best_rule_similarity(self, raw_label: str) -> float:
        best = 0.0
        for rule in self.rules:
            if not rule.enabled:
                continue
            sim = match_target_pattern(raw_label, rule.name_pattern, farm_mode=self.farm_mode)
            if sim > best:
                best = sim
        return best

    def evaluate_ocr_label(
        self,
        raw_label: str,
        level: int | None,
        confidence: float,
    ) -> tuple[bool, int | None, str | None]:
        del confidence
        best_priority: int | None = None
        best_sim = -1.0
        saw_name_match_bad_level = False

        for rule in self.rules:
            if not rule.enabled:
                continue
            sim = match_target_pattern(raw_label, rule.name_pattern, farm_mode=self.farm_mode)
            if sim < 0.72:
                continue
            if level is not None and not (rule.min_level <= level <= rule.max_level):
                saw_name_match_bad_level = True
                continue
            if best_priority is None or rule.priority < best_priority or (
                rule.priority == best_priority and sim > best_sim
            ):
                best_priority = rule.priority
                best_sim = sim

        if best_priority is not None:
            return (True, best_priority, None)
        if saw_name_match_bad_level:
            return (False, None, "level_out_of_range")
        return (False, None, "label_mismatch")

    def _merge_detections(self, detections: list[Detection]) -> list[Detection]:
        if not detections:
            return []

        clusters: list[list[Detection]] = []
        for det in detections:
            placed = False
            for cluster in clusters:
                if any(iou(det.box, member.box) >= 0.45 for member in cluster):
                    cluster.append(det)
                    placed = True
                    break
            if not placed:
                clusters.append([det])

        merged: list[Detection] = []
        for cluster in clusters:
            if len(cluster) == 1:
                merged.append(cluster[0])
                continue

            cluster.sort(
                key=lambda d: (_SOURCE_RANK.get(d.source, 0), d.score, d.confidence),
                reverse=True,
            )
            primary = cluster[0]
            sources = {d.source for d in cluster}
            new_source: DetectionSource = "fused" if len(sources) > 1 else primary.source
            max_conf = max(d.confidence for d in cluster)
            max_score = min(1.0, max(d.score for d in cluster) + (0.1 if len(sources) > 1 else 0.0))

            merged.append(
                replace(
                    primary,
                    source=new_source,
                    confidence=round(max_conf, 4),
                    score=round(max_score, 4),
                )
            )
        return merged

    def _fuse_plates_with_glows(self, detections: list[Detection], height: int) -> list[Detection]:
        """Pair accepted ocr_plate detections with accepted glow stones directly below them."""
        plate_indices = [
            i for i, d in enumerate(detections) if d.source == "ocr_plate" and d.accepted
        ]
        glow_indices = [
            i for i, d in enumerate(detections) if d.source == "glow" and d.accepted
        ]
        if not plate_indices or not glow_indices:
            return detections

        used_glows: set[int] = set()
        replacements: dict[int, Detection] = {}
        for p_idx in plate_indices:
            plate = detections[p_idx]
            px1, py1, px2, py2 = plate.box
            plate_w = px2 - px1
            plate_cx = (px1 + px2) / 2.0
            best_g_idx: int | None = None
            best_dist = float("inf")
            for g_idx in glow_indices:
                if g_idx in used_glows:
                    continue
                glow = detections[g_idx]
                gx1, gy1, gx2, gy2 = glow.box
                glow_cx = (gx1 + gx2) / 2.0
                if abs(plate_cx - glow_cx) > max(70, plate_w):
                    continue
                if not (0 <= (gy1 - py1) <= 180):
                    continue
                if gy1 < (py2 - 25):
                    continue
                dist = math.hypot(plate_cx - glow_cx, gy1 - py2)
                if dist < best_dist:
                    best_dist = dist
                    best_g_idx = g_idx
            if best_g_idx is not None:
                used_glows.add(best_g_idx)
                glow = detections[best_g_idx]
                gx1, gy1, gx2, gy2 = glow.box
                distant = _is_distant_stone(glow, height)
                replacements[p_idx] = Detection(
                    box=(min(px1, gx1), min(py1, gy1), max(px2, gx2), max(py2, gy2)),
                    click_point=glow.click_point,
                    source="fused",
                    label=plate.label,
                    level=plate.level,
                    confidence=round(max(plate.confidence, glow.confidence), 4),
                    score=round(min(1.0, max(plate.score, glow.score) + 0.1), 4),
                    rule_priority=plate.rule_priority,
                    accepted=not distant,
                    reject_reason="distant_perspective" if distant else None,
                )

        if not used_glows:
            return detections
        out: list[Detection] = []
        for idx, det in enumerate(detections):
            if idx in used_glows:
                continue
            out.append(replacements.get(idx, det))
        return out

    def detect(
        self,
        frame_bgr: np.ndarray,
        blacklist_points: Sequence[tuple[int, int]] = (),
        blacklist_radius_px: int = 55,
        *,
        ocr_deadline: float | None = None,
    ) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return []

        height, width = frame_bgr.shape[:2]
        frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        exclusions = self.profile.resolved_exclusions(width, height)
        safe_x1, safe_y1, safe_x2, safe_y2 = self.profile.safe_playfield_rect(width, height)
        safe_right = max(safe_x1, safe_x2 - 1)
        safe_bottom = max(safe_y1, safe_y2 - 1)

        candidates: list[Detection] = []

        # 1. Primary: gold nameplate OCR
        plate_boxes = find_nameplate_candidates(
            frame_bgr,
            exclusions=exclusions,
            max_candidates=self.max_candidates,
            hsv=frame_hsv,
        )
        for x1, y1, x2, y2 in plate_boxes:
            if ocr_deadline is not None and time.monotonic() >= ocr_deadline:
                break
            pad = 2
            cx1 = max(0, x1 - pad)
            cy1 = max(0, y1 - pad)
            cx2 = min(width, x2 + pad)
            cy2 = min(height, y2 + pad)
            crop = frame_bgr[cy1:cy2, cx1:cx2]

            raw_text = ""
            if self.ocr is not None and crop.size > 0:
                raw_text = str(self.ocr.read_fast(crop, scale=4, mode="nameplate") or "").strip()

            level, label = parse_target_header(raw_text)
            eval_label = label or raw_text
            if not eval_label:
                continue
            best_sim = self._best_rule_similarity(eval_label)
            conf = max(0.0, min(1.0, best_sim))

            # Tie-break borderline matches with accurate OCR when available
            if (
                ocr_deadline is None
                and 0.55 <= best_sim < 0.72
                and self.ocr is not None
                and hasattr(self.ocr, "read_accurate")
                and crop.size > 0
            ):
                acc_text, _acc_conf = self.ocr.read_accurate(crop, scale=2)
                if acc_text:
                    acc_level, acc_label = parse_target_header(acc_text)
                    acc_eval = acc_label or acc_text
                    acc_sim = self._best_rule_similarity(acc_eval)
                    if acc_sim > best_sim:
                        raw_text = acc_text
                        level = acc_level
                        label = acc_label
                        eval_label = acc_eval
                        best_sim = acc_sim
                        conf = max(0.0, min(1.0, best_sim))

            accepted, rule_priority, reject_reason = self.evaluate_ocr_label(eval_label, level, conf)
            click_x = max(safe_x1, min(safe_right, (x1 + x2) // 2))
            click_y = max(safe_y1, min(safe_bottom, y2 + self.click_y_offset))
            overlapping = [
                (ex1, ey1, ex2, ey2)
                for ex1, ey1, ex2, ey2 in exclusions
                if ex1 <= click_x < ex2 and ey1 <= click_y < ey2
            ]
            if overlapping:
                adj_y = min(ey1 for _, ey1, _, _ in overlapping) - 1
                if adj_y >= max(safe_y1, y2) and not _point_in_any_box((click_x, adj_y), exclusions):
                    click_y = adj_y
            score = round(best_sim, 4)

            candidates.append(
                Detection(
                    box=(x1, y1, x2, y2),
                    click_point=(click_x, click_y),
                    source="ocr_plate",
                    label=eval_label,
                    level=level,
                    confidence=round(conf, 4),
                    score=score,
                    rule_priority=rule_priority,
                    accepted=accepted,
                    reject_reason=reject_reason,
                )
            )

        # 2. Secondary: compact multi-color Metin stone glow co-occurrence (Metin mode only).
        # Exclude player/mount/self-buff center box and reject glows under suppressed nameplates.
        pbox: Box | None = None
        player_box_fn = getattr(self.profile, "player_exclusion_box", None)
        if callable(player_box_fn):
            candidate_pbox = player_box_fn(width, height)
            if candidate_pbox[2] > candidate_pbox[0] and candidate_pbox[3] > candidate_pbox[1]:
                pbox = candidate_pbox

        suppressed_plate_boxes = [
            (d.box, d.reject_reason)
            for d in candidates
            if d.source == "ocr_plate"
            and d.reject_reason in ("label_mismatch", "level_out_of_range", "rule_disabled")
        ]

        if self.farm_mode == "metin":
            glow_exclusions = list(exclusions)
            if pbox is not None:
                glow_exclusions.append(pbox)

            glow_detector = self._get_glow_detector(width, height, glow_exclusions)
            buff_box = None
            if pbox is not None:
                # Masking can leave the outer edge of a character buff as a separate glow.
                margin = round(min(width, height) * 0.05)
                x1, y1, x2, y2 = pbox
                buff_box = (max(0, x1 - margin), max(0, y1 - margin),
                            min(width, x2 + margin), min(height, y2 + margin))
            for det in glow_detector.detect(frame_bgr, hsv=frame_hsv):
                gx = max(safe_x1, min(safe_right, int(det.click_point[0])))
                gy = max(safe_y1, min(safe_bottom, int(det.click_point[1])))
                det = replace(det, click_point=(gx, gy))
                bcx = (det.box[0] + det.box[2]) / 2.0
                bcy = (det.box[1] + det.box[3]) / 2.0
                suppressed_reason: str | None = None
                for (px1, py1, px2, py2), plate_reason in suppressed_plate_boxes:
                    if (px1 - 24) <= bcx <= (px2 + 24) and (py1 - 6) <= bcy <= (py2 + 125):
                        suppressed_reason = (
                            "mob_nameplate_overlap"
                            if plate_reason == "label_mismatch"
                            else "suppressed_nameplate_overlap"
                        )
                        break
                if buff_box is not None and (
                    _boxes_overlap(det.box, buff_box)
                    or (buff_box[0] <= gx < buff_box[2] and buff_box[1] <= gy < buff_box[3])
                ):
                    det = replace(det, accepted=False, reject_reason="player_buff_overlap")
                elif suppressed_reason is not None:
                    det = replace(det, accepted=False, reject_reason=suppressed_reason)
                elif not self.allow_unlabeled_glow:
                    det = replace(det, accepted=False, reject_reason="unlabeled_glow_disabled")
                candidates.append(det)

            # 3. Tertiary: optional YOLO (Metin weights only in Metin mode)
            yolo_exclusions = list(exclusions)
            if pbox is not None:
                yolo_exclusions.append(pbox)
            for det in self.yolo.detect(frame_bgr):
                if any(_boxes_overlap(det.box, ex) for ex in yolo_exclusions):
                    continue
                yx = max(safe_x1, min(safe_right, int(det.click_point[0])))
                yy = max(safe_y1, min(safe_bottom, int(det.click_point[1])))
                det = replace(det, click_point=(yx, yy))
                bcx = (det.box[0] + det.box[2]) / 2.0
                bcy = (det.box[1] + det.box[3]) / 2.0
                if any(
                    (px1 - 24) <= bcx <= (px2 + 24) and (py1 - 6) <= bcy <= (py2 + 125)
                    for (px1, py1, px2, py2), _ in suppressed_plate_boxes
                ):
                    det = replace(det, accepted=False, reject_reason="suppressed_nameplate_overlap")
                elif self.rules:
                    accepted, rule_priority, reject_reason = self.evaluate_ocr_label(
                        det.label, det.level, det.confidence
                    )
                    det = replace(
                        det,
                        accepted=accepted,
                        rule_priority=rule_priority,
                        reject_reason=reject_reason,
                    )
                candidates.append(det)

        # 3b. Spatial ocr_plate <-> glow fusion (nameplate label + stone-body click point)
        candidates = self._fuse_plates_with_glows(candidates, height)

        # 4. Merge overlapping detections (IoU >= 0.45)
        merged = self._merge_detections(candidates)

        merged = [
            replace(det, accepted=False, reject_reason="click_in_exclusion")
            if det.accepted and (
                _point_in_any_box(det.click_point, exclusions)
                or not (
                    safe_x1 <= det.click_point[0] < safe_x2
                    and safe_y1 <= det.click_point[1] < safe_y2
                )
            )
            else det
            for det in merged
        ]

        merged = [
            replace(det, accepted=False, reject_reason="distant_perspective")
            if det.accepted
            and (self.farm_mode == "metin" or "metin" in det.label.casefold())
            and _is_distant_stone(det, height)
            else det
            for det in merged
        ]

        if any(det.accepted and (self.farm_mode == "metin" or "metin" in det.label.casefold()) for det in merged):
            players = _find_player_nameplates(frame_hsv, [*exclusions, *([pbox] if pbox else [])])
            # shortcut: close player nameplates imply contested stones, until attack ownership is visible.
            margin_x = round(width * 0.03)
            above = round(height * 0.12)
            below = round(height * 0.035)
            merged = [
                replace(det, accepted=False, reject_reason="nearby_player")
                if det.accepted
                and (self.farm_mode == "metin" or "metin" in det.label.casefold())
                and any(
                    x1 - margin_x <= det.click_point[0] <= x2 + margin_x
                    and y1 - below <= det.click_point[1] <= y2 + above
                    for x1, y1, x2, y2 in players
                )
                else det
                for det in merged
            ]

        # 5. Blacklist proximity check
        if blacklist_points:
            checked: list[Detection] = []
            for det in merged:
                if det.accepted or det.reject_reason == "nearby_player":
                    dx_hit = any(
                        math.hypot(det.click_point[0] - bx, det.click_point[1] - by)
                        <= blacklist_radius_px
                        for bx, by in blacklist_points
                    )
                    if dx_hit:
                        det = replace(det, accepted=False, reject_reason="blacklisted")
                checked.append(det)
            merged = checked

        # 6. Rank accepted first, then keep rejected for Test Mode overlay
        center_x = width / 2.0
        center_y = height / 2.0

        def _dist(det: Detection) -> float:
            return math.hypot(det.click_point[0] - center_x, det.click_point[1] - center_y)

        accepted_list = [d for d in merged if d.accepted]
        rejected_list = [d for d in merged if not d.accepted]

        if self.farm_mode == "monster":
            accepted_list.sort(
                key=lambda d: (
                    _dist(d),
                    d.rule_priority if d.rule_priority is not None else 9999,
                    -d.score,
                )
            )
        else:
            accepted_list.sort(
                key=lambda d: (
                    d.rule_priority if d.rule_priority is not None else 9999,
                    -d.score,
                    _dist(d),
                )
            )
        rejected_list.sort(key=lambda d: (-d.score, _dist(d)))
        return accepted_list + rejected_list
