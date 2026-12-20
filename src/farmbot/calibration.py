from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from farmbot.config import AnchoredROI, AnchorType

Box = tuple[int, int, int, int]

REF_WIDTH = 1920
REF_HEIGHT = 1032

CAMERA_CHECKLIST: list[str] = [
    "Kamera eğimi: Üstten-açılı sabit eğimde bırakın.",
    "Kamera mesafesi: Orta-uzak zoom seviyesini kullanın.",
    "İsim etiketleri: Yaratık ve Metin isim etiketleri görünür olsun.",
    "Arayüz düzeni: Gereksiz oyun içi pencereleri kapatın.",
    "HUD bölgelerini ve tıklama sınırlarını geçerli oyun karesinde kontrol edin.",
]


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _anchor_origin(anchor: AnchorType, width: int, height: int) -> tuple[int, int]:
    if anchor == "top_left":
        return (0, 0)
    if anchor == "top_center":
        return (width // 2, 0)
    if anchor == "top_right":
        return (width, 0)
    if anchor == "bottom_left":
        return (0, height)
    if anchor == "bottom_center":
        return (width // 2, height)
    if anchor == "bottom_right":
        return (width, height)
    raise ValueError(f"Unsupported anchor type: {anchor!r}")


def resolve_roi(
    roi: AnchoredROI,
    width: int,
    height: int,
    proportional: bool = False,
) -> Box:
    """Resolve an anchor-relative ROI into a clamped pixel box (x1, y1, x2, y2)."""
    if width <= 0 or height <= 0:
        return (0, 0, 0, 0)

    if proportional and roi.norm_fallback is not None:
        nx1, ny1, nx2, ny2 = roi.norm_fallback
        raw_x1 = round(nx1 * width)
        raw_y1 = round(ny1 * height)
        raw_x2 = round(nx2 * width)
        raw_y2 = round(ny2 * height)
    else:
        ax, ay = _anchor_origin(roi.anchor, width, height)
        scale = min(width / max(1, roi.ref_w), height / max(1, roi.ref_h))
        raw_x1 = ax + round(roi.dx * scale)
        raw_y1 = ay + round(roi.dy * scale)
        roi_width = width if roi.w == roi.ref_w and roi.dx == 0 else max(1, round(roi.w * scale))
        raw_x2 = raw_x1 + roi_width
        raw_y2 = raw_y1 + max(1, round(roi.h * scale))

    x1 = _clamp(raw_x1, 0, width)
    y1 = _clamp(raw_y1, 0, height)
    x2 = _clamp(raw_x2, x1, width)
    y2 = _clamp(raw_y2, y1, height)
    return (x1, y1, x2, y2)


@dataclass
class CalibrationProfile:
    name: str
    ref_w: int
    ref_h: int
    rois: dict[str, AnchoredROI]
    exclusions: list[AnchoredROI]
    safe_zone_margins: dict[str, int]
    use_proportional_fallback: bool = False

    def apply_overrides(self, overrides: dict[str, dict[str, Any]]) -> CalibrationProfile:
        """Return a new CalibrationProfile with ROI overrides merged in."""
        if not overrides:
            return replace(
                self,
                rois=dict(self.rois),
                exclusions=list(self.exclusions),
                safe_zone_margins=dict(self.safe_zone_margins),
            )

        updated_rois = dict(self.rois)
        for name, patch in overrides.items():
            if not isinstance(patch, dict):
                raise TypeError(f"Override for ROI {name!r} must be a dict")
            if name in updated_rois:
                merged = updated_rois[name].to_dict()
                merged.update(patch)
                merged["name"] = name
                updated_rois[name] = AnchoredROI.from_dict(merged)
            else:
                merged = dict(patch)
                merged["name"] = name
                updated_rois[name] = AnchoredROI.from_dict(merged)

        updated_exclusions = [
            updated_rois[e.name] if e.name in overrides and e.name in updated_rois else e
            for e in self.exclusions
        ]

        return replace(
            self,
            rois=updated_rois,
            exclusions=updated_exclusions,
            safe_zone_margins=dict(self.safe_zone_margins),
        )

    def resolved_exclusions(self, width: int, height: int) -> list[Box]:
        return [
            resolve_roi(roi, width, height, proportional=self.use_proportional_fallback)
            for roi in self.exclusions
        ]

    def layout_scale(self, width: int, height: int) -> float:
        return min(width / self.ref_w, height / self.ref_h)

    def safe_playfield_rect(self, width: int, height: int) -> Box:
        scale = self.layout_scale(width, height)
        left, top, right, bottom = (round(self.safe_zone_margins.get(side, 0) * scale)
                                    for side in ("left", "top", "right", "bottom"))

        x1 = _clamp(left, 0, max(0, width))
        y1 = _clamp(top, 0, max(0, height))
        x2 = _clamp(width - right, x1, max(0, width))
        y2 = _clamp(height - bottom, y1, max(0, height))
        return (x1, y1, x2, y2)

    def player_exclusion_box(self, width: int, height: int) -> Box:
        """Return central box covering player, mount, self-buff aura, and melee sparks."""
        if width <= 0 or height <= 0:
            return (0, 0, 0, 0)
        x1 = _clamp(round(width * 0.415), 0, width)
        y1 = _clamp(round(height * 0.395), 0, height)
        x2 = _clamp(round(width * 0.585), x1, width)
        y2 = _clamp(round(height * 0.680), y1, height)
        return (x1, y1, x2, y2)


def _make_roi(
    name: str,
    anchor: AnchorType,
    dx: int,
    dy: int,
    w: int,
    h: int,
    ref_w: int = REF_WIDTH,
    ref_h: int = REF_HEIGHT,
) -> AnchoredROI:
    base = AnchoredROI(name=name, anchor=anchor, dx=dx, dy=dy, w=w, h=h, ref_w=ref_w, ref_h=ref_h)
    x1, y1, x2, y2 = resolve_roi(base, ref_w, ref_h, proportional=False)
    return replace(
        base,
        norm_fallback=(x1 / ref_w, y1 / ref_h, x2 / ref_w, y2 / ref_h),
    )


def default_alfa2_profile() -> CalibrationProfile:
    """Default HUD calibration profile measured on live maximized 1920x1032 Alfa2."""
    rois: dict[str, AnchoredROI] = {
        "titlebar": _make_roi("titlebar", "top_left", 0, 0, 1920, 26),
        "top_left_buffs": _make_roi("top_left_buffs", "top_left", 0, 26, 360, 62),
        "target_bar": _make_roi("target_bar", "top_center", -196, 26, 391, 50),
        "target_name": _make_roi("target_name", "top_center", -190, 38, 198, 30),
        # Live inner red track x=973..1083 inclusive (w=111), y=53..59 inclusive (h=7)
        "target_hp_track": _make_roi("target_hp_track", "top_center", 13, 53, 111, 7),
        # Covers target close X overlapping the Çark button
        "target_x_cark_exclusion": _make_roi(
            "target_x_cark_exclusion", "top_center", 154, 46, 41, 30
        ),
        "menu_strip": _make_roi("menu_strip", "top_right", -795, 26, 553, 78),
        "event_social_minimap": _make_roi("event_social_minimap", "top_right", -290, 26, 290, 206),
        "minimap": _make_roi("minimap", "top_right", -142, 46, 118, 118),
        "coords": _make_roi("coords", "top_right", -115, 205, 67, 20),
        "player_hp": _make_roi("player_hp", "bottom_left", 59, -33, 95, 9),
        "player_sp": _make_roi("player_sp", "bottom_left", 59, -23, 95, 10),
        "quickbar": _make_roi("quickbar", "bottom_center", -127, -34, 364, 32),
        "chat_box": _make_roi("chat_box", "bottom_center", -310, -205, 620, 168),
        "bottom_hud": _make_roi("bottom_hud", "bottom_left", 0, -47, 1920, 47),
        "skill_upgrade_btn": _make_roi("skill_upgrade_btn", "bottom_right", -106, -104, 102, 60),
        "death_dialog": _make_roi("death_dialog", "top_center", -350, 310, 700, 410),
        "captcha_region": _make_roi("captcha_region", "top_center", -350, 310, 700, 410),
        "inventory_panel": _make_roi("inventory_panel", "top_right", -360, 125, 360, 445),
    }

    exclusion_names = (
        "titlebar",
        "top_left_buffs",
        "target_x_cark_exclusion",
        "target_bar",
        "menu_strip",
        "event_social_minimap",
        "chat_box",
        "bottom_hud",
        "skill_upgrade_btn",
    )
    exclusions = [rois[name] for name in exclusion_names]

    return CalibrationProfile(
        name="alfa2_1920x1032",
        ref_w=REF_WIDTH,
        ref_h=REF_HEIGHT,
        rois=rois,
        exclusions=exclusions,
        safe_zone_margins={"left": 8, "top": 96, "right": 8, "bottom": 48},
        use_proportional_fallback=False,
    )
