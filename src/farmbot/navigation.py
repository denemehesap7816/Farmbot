from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

from farmbot.config import PatrolConfig

_HEADING_ERR_THRESHOLD_RAD = math.radians(25.0)
_MIN_MOVE_DELTA = 2.0
_MIN_WORLD_MOTION = 3.0
_CLICK_APPROACH_STUCK_SEC = 0.20
# shortcut: fixed progress thresholds, recalibrate if normal travel is flagged in live play.
_CLICK_APPROACH_MIN_MOVE_DELTA = 2.0
_CLICK_APPROACH_MIN_WORLD_MOTION = 1.5
_RELOCATE_AFTER_SEC = 18.0
_RELOCATE_SPRINT_SEC = 10.0
_RELOCATE_TURNS: tuple[tuple[int, float], ...] = (
    (1, 0.55),
    (-1, 0.85),
    (1, 1.10),
    (-1, 0.65),
)
_MAX_STUCK_ATTEMPTS = 2
_ESCAPE_STUCK_RESET_GRACE_SEC = 2.0
_SAVED_ROUTE_MAX_DIST = 500.0
_AUTO_CYCLE_ORDER: tuple[str, ...] = (
    "zigzag",
    "sector_sweep",
    "random_roam",
    "diamond",
    "spiral",
)
_SUPPORTED_PATTERNS: tuple[str, ...] = (
    "zigzag",
    "sector_sweep",
    "spiral",
    "diamond",
    "random_roam",
)
_MAX_VISITED_ANCHORS = 6


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _clamp_coord(val: float, low: int = 1, high: int = 9999) -> int:
    return max(low, min(high, int(round(val))))


def prepare_world_motion_thumb(
    frame_bgr: np.ndarray,
    exclusions: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
    size: tuple[int, int] = (160, 86),
) -> tuple[np.ndarray, np.ndarray]:
    """Return (grayscale_thumb, valid_mask) excluding HUD boxes and the top sky band."""
    h, w = frame_bgr.shape[:2]
    tw, th = int(size[0]), int(size[1])
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)
    mask = np.ones((th, tw), dtype=bool)
    # Exclude top sky/status strip where clouds/UI flicker without indicating travel.
    mask[: max(1, int(th * 0.16)), :] = False
    sx = tw / float(max(1, w))
    sy = th / float(max(1, h))
    for ex1, ey1, ex2, ey2 in exclusions:
        x1 = max(0, min(tw, int(ex1 * sx)))
        y1 = max(0, min(th, int(ey1 * sy)))
        x2 = max(x1, min(tw, int(math.ceil(ex2 * sx))))
        y2 = max(y1, min(th, int(math.ceil(ey2 * sy))))
        mask[y1:y2, x1:x2] = False
    return (thumb, mask)


def compute_world_motion_score(
    prev_thumb: np.ndarray,
    cur_thumb: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    """Mean grayscale absdiff across unmasked playfield pixels (0 = static/blocked)."""
    if (
        prev_thumb.shape != cur_thumb.shape
        or prev_thumb.shape != valid_mask.shape
        or not bool(np.any(valid_mask))
    ):
        return 0.0
    diff = cv2.absdiff(cur_thumb, prev_thumb)
    return float(np.mean(diff[valid_mask]))


def generate_exploration_route(
    pattern: str,
    anchor: tuple[int, int],
    radius: int = 160,
    rng: random.Random | None = None,
) -> list[tuple[int, int]]:
    """Generate a varied map-coordinate exploration route anchored near ``anchor``."""
    ax, ay = int(anchor[0]), int(anchor[1])
    r = max(20, int(radius))
    gen = rng if rng is not None else random.Random()

    pat = pattern if pattern in _SUPPORTED_PATTERNS else "zigzag"
    pts: list[tuple[float, float]] = []

    if pat == "zigzag":
        dx = r * 1.35
        dy = r * 0.55
        pts = [
            (ax - dx, ay - dy * 2.0),
            (ax + dx, ay - dy * 2.0),
            (ax + dx, ay - dy * 1.0),
            (ax - dx, ay - dy * 1.0),
            (ax - dx, ay),
            (ax + dx, ay),
            (ax + dx, ay + dy * 1.0),
            (ax - dx, ay + dy * 1.0),
            (ax - dx, ay + dy * 2.0),
            (ax + dx, ay + dy * 2.0),
        ]
    elif pat == "sector_sweep":
        # Wide cardinal + diagonal touring sweep covering distinct outer sectors.
        pts = [
            (ax + r * 0.85, ay - r * 0.75),
            (ax + r * 1.45, ay - r * 0.15),
            (ax + r * 1.15, ay + r * 0.95),
            (ax + r * 0.20, ay + r * 1.45),
            (ax - r * 0.90, ay + r * 1.25),
            (ax - r * 1.50, ay + r * 0.30),
            (ax - r * 1.20, ay - r * 0.85),
            (ax - r * 0.25, ay - r * 1.55),
            (ax + r * 0.70, ay - r * 1.30),
            (ax + r * 1.35, ay + r * 0.45),
        ]
    elif pat == "spiral":
        rings = (0.60, 1.00, 1.40, 1.80)
        for scale in rings:
            d = r * scale
            pts.extend(
                [
                    (ax + d, ay - d * 0.4),
                    (ax + d * 0.4, ay + d),
                    (ax - d, ay + d * 0.4),
                    (ax - d * 0.4, ay - d),
                ]
            )
    elif pat == "diamond":
        pts = [
            (ax, ay - r * 1.45),
            (ax + r * 1.35, ay),
            (ax, ay + r * 1.45),
            (ax - r * 1.35, ay),
            (ax + r * 1.05, ay - r * 1.05),
            (ax + r * 1.05, ay + r * 1.05),
            (ax - r * 1.05, ay + r * 1.05),
            (ax - r * 1.05, ay - r * 1.05),
        ]
    else:  # random_roam
        angle = gen.uniform(0.0, math.tau)
        for _ in range(12):
            dist = gen.uniform(r * 0.70, r * 1.60)
            pts.append((ax + math.cos(angle) * dist, ay + math.sin(angle) * dist))
            # Enforce >= 50 degree heading change so legs explore diverse directions.
            angle += gen.uniform(math.radians(50.0), math.radians(160.0)) * gen.choice((-1.0, 1.0))

    return [(_clamp_coord(px), _clamp_coord(py)) for px, py in pts]


class RouteRecorder:
    """Filters live minimap coordinates into a clean WASD-recorded waypoint path."""

    def __init__(self, min_step_dist: float = 18.0, max_jump_dist: float = 120.0) -> None:
        self.min_step_dist = max(2.0, float(min_step_dist))
        self.max_jump_dist = max(self.min_step_dist * 2.0, float(max_jump_dist))
        self._waypoints: list[tuple[int, int]] = []
        self._last_accepted: tuple[int, int] | None = None
        self._pending_jump: tuple[int, int] | None = None

    @property
    def waypoints(self) -> list[tuple[int, int]]:
        return list(self._waypoints)

    @property
    def last_accepted(self) -> tuple[int, int] | None:
        return self._last_accepted

    def reset(self, seed: list[tuple[int, int]] | None = None) -> None:
        self._waypoints = [(int(x), int(y)) for x, y in (seed or [])]
        self._last_accepted = self._waypoints[-1] if self._waypoints else None
        self._pending_jump = None

    def feed(self, coords: tuple[int, int] | None) -> tuple[int, int] | None:
        if coords is None:
            return None
        pt = (int(coords[0]), int(coords[1]))
        if self._last_accepted is not None:
            jump = math.hypot(pt[0] - self._last_accepted[0], pt[1] - self._last_accepted[1])
            if jump > self.max_jump_dist:
                if (
                    self._pending_jump is not None
                    and math.hypot(pt[0] - self._pending_jump[0], pt[1] - self._pending_jump[1]) <= 25.0
                ):
                    self._pending_jump = None
                else:
                    self._pending_jump = pt
                    return None
            else:
                self._pending_jump = None

        self._last_accepted = pt
        if not self._waypoints:
            self._waypoints.append(pt)
            return pt
        last_wp = self._waypoints[-1]
        if math.hypot(pt[0] - last_wp[0], pt[1] - last_wp[1]) >= self.min_step_dist:
            self._waypoints.append(pt)
            return pt
        return None


@dataclass(frozen=True)
class NavStep:
    phase: Literal["camera", "patrol", "done"]
    action: str
    stuck: bool


class SmartNavigator:
    """Discrete 360-degree camera sweep and waypoint/local patrol navigator."""

    def __init__(
        self,
        config: PatrolConfig,
        input_ctrl: Any,
        frame_size: tuple[int, int] = (1920, 1032),
    ) -> None:
        self.config = config
        self.input_ctrl = input_ctrl
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self._waypoints: list[tuple[int, int]] = []
        self._saved_waypoints: list[tuple[int, int]] = []
        self._using_generated: bool = False
        self._cycle_idx: int = 0
        self._active_pattern: str = config.route_pattern
        self._rng = random.Random()
        self._waypoint_idx: int = 0
        self._waypoint_dir: int = 1
        self._sweep_count: int = 0
        self._sweep_limit_override: int | None = None
        self._last_sweep_at: float | None = None
        self.last_camera_turn_at = 0.0
        self._last_move_coords: tuple[int, int] | None = None
        self._last_move_at: float | None = None
        self._last_visual_move_at: float | None = None
        self._last_approach_sample_at: float | None = None
        self._ignore_motion_until: float = 0.0
        self._last_heading_rad: float | None = None
        self._heading_needs_refresh: bool = False
        self._heading_measure_after: float = 0.0
        self._heading_anchor_coords: tuple[int, int] | None = None
        self._stuck_attempts: int = 0
        self._local_patrol_step: int = 0
        self._holding_walk: bool = False
        self._active_walk_key: str | None = None
        self._walk_started_at: float | None = None
        self._local_leg_started_at: float | None = None
        self._roam_leg_sec: float = 4.2
        self._roam_leg_idx: int = 0
        self._roam_turn_dir: float = 1.0
        self._roam_stuck_count: int = 0
        self._search_started_at: float | None = None
        self._relocating: bool = False
        self._relocate_until: float = 0.0
        self._relocate_idx: int = 0
        self._visited_anchors: list[tuple[int, int]] = []
        self._last_accepted_coords: tuple[int, int] | None = None
        self._last_accepted_coords_at: float | None = None
        self._pending_coords: tuple[int, int] | None = None
        self._pending_coords_count: int = 0
        self._saved_route_expired: bool = False
        self._last_approach_steer_at: float | None = None
        self._route_needs_reentry: bool = False
        self._reentry_point: tuple[int, int] | None = None
        self._sweep_turn_dir: Literal["left", "right"] = "right"
        self._last_escape_dir: Literal["left", "right"] | None = None
        self._escape_clear_until: float = 0.0

        add_cb = getattr(input_ctrl, "add_release_callback", None)
        if callable(add_cb):
            add_cb(self._on_input_released)

    @property
    def last_escape_dir(self) -> Literal["left", "right"] | None:
        return self._last_escape_dir

    def note_obstacle_escape(
        self,
        now: float,
        turn_dir: Literal["left", "right"],
        hold_sec: float,
        clearance_sec: float = 2.0,
    ) -> None:
        self._last_escape_dir = turn_dir
        self._note_turn(now, hold_sec)
        self._escape_clear_until = max(
            self._escape_clear_until,
            now + max(0.0, float(hold_sec)) + max(0.0, float(clearance_sec)),
        )
        self._last_heading_rad = None
        self._heading_needs_refresh = False
        self._heading_measure_after = 0.0
        self._heading_anchor_coords = None

    def _on_input_released(self) -> None:
        self._holding_walk = False
        self._active_walk_key = None
        self._walk_started_at = None
        self._local_leg_started_at = None

    @property
    def active_route_pattern(self) -> str:
        return self._active_pattern

    def set_waypoints(self, points: list[tuple[int, int]]) -> None:
        cleaned = [(int(x), int(y)) for x, y in points]
        self._saved_waypoints = list(cleaned)
        self._waypoints = list(cleaned)
        self._using_generated = False
        self._active_pattern = "saved"
        self._waypoint_idx = 0
        self._waypoint_dir = 1
        self._stuck_attempts = 0
        self._saved_route_expired = False
        self._heading_needs_refresh = False
        self._heading_measure_after = 0.0
        self._heading_anchor_coords = None
        self._route_needs_reentry = False
        self._reentry_point = None
        self._escape_clear_until = 0.0

    def _advance_waypoint(self) -> int:
        self._stuck_attempts = 0
        n = len(self._waypoints)
        if n <= 1:
            self._waypoint_idx = 0
            return 0
        if self.config.route_loop_mode == "ping_pong" and not self._using_generated:
            nxt = self._waypoint_idx + self._waypoint_dir
            if nxt >= n:
                self._waypoint_dir = -1
                nxt = n - 2
            elif nxt < 0:
                self._waypoint_dir = 1
                nxt = 1
            self._waypoint_idx = nxt
            return nxt
        self._waypoint_idx = (self._waypoint_idx + 1) % n
        return self._waypoint_idx

    def regenerate_route(
        self,
        anchor: tuple[int, int],
        pattern: str | None = None,
    ) -> list[tuple[int, int]]:
        chosen = pattern or self.config.route_pattern
        if chosen == "saved":
            if self._saved_waypoints:
                self._waypoints = list(self._saved_waypoints)
                self._using_generated = False
                self._active_pattern = "saved"
                self._waypoint_idx = 0
                self._waypoint_dir = 1
                self._stuck_attempts = 0
                self._saved_route_expired = False
                self._heading_needs_refresh = False
                self._heading_measure_after = 0.0
                self._heading_anchor_coords = None
                self._route_needs_reentry = False
                self._reentry_point = None
                self._escape_clear_until = 0.0
                return list(self._waypoints)
            chosen = _AUTO_CYCLE_ORDER[self._cycle_idx % len(_AUTO_CYCLE_ORDER)]
            self._cycle_idx += 1
        elif chosen == "auto_cycle":
            chosen = _AUTO_CYCLE_ORDER[self._cycle_idx % len(_AUTO_CYCLE_ORDER)]
            self._cycle_idx += 1

        generated = generate_exploration_route(
            chosen,
            anchor,
            radius=int(self.config.route_radius),
            rng=self._rng,
        )
        self._waypoints = generated
        self._using_generated = True
        self._active_pattern = chosen
        self._waypoint_idx = 0
        self._waypoint_dir = 1
        self._stuck_attempts = 0
        self._heading_needs_refresh = False
        self._heading_measure_after = 0.0
        self._heading_anchor_coords = None
        self._route_needs_reentry = False
        self._reentry_point = None
        self._escape_clear_until = 0.0
        self._record_anchor(anchor)
        return list(generated)

    def _record_anchor(self, anchor: tuple[int, int]) -> None:
        pt = (int(anchor[0]), int(anchor[1]))
        if not self._visited_anchors or self._visited_anchors[-1] != pt:
            self._visited_anchors.append(pt)
            if len(self._visited_anchors) > _MAX_VISITED_ANCHORS:
                self._visited_anchors = self._visited_anchors[-_MAX_VISITED_ANCHORS:]

    def _pick_next_anchor(self, current: tuple[int, int], scale: float = 0.85) -> tuple[int, int]:
        self._record_anchor(current)
        cx, cy = int(current[0]), int(current[1])
        shift = max(40.0, float(self.config.route_radius) * float(scale))
        best_pt = (cx, cy)
        best_score = -1.0
        for i in range(12):
            ang = (math.tau * i / 12.0) + self._rng.uniform(-0.18, 0.18)
            cand_x = _clamp_coord(cx + math.cos(ang) * shift, low=80, high=9900)
            cand_y = _clamp_coord(cy + math.sin(ang) * shift, low=80, high=9900)
            min_dist = min(
                math.hypot(cand_x - ax, cand_y - ay) for ax, ay in self._visited_anchors
            )
            if min_dist > best_score:
                best_score = min_dist
                best_pt = (cand_x, cand_y)
        return best_pt

    def _maybe_ensure_route_for_coords(self, coords: tuple[int, int]) -> None:
        pat = self.config.route_pattern
        if pat == "saved":
            if not self._waypoints and self._saved_waypoints:
                self._waypoints = list(self._saved_waypoints)
                self._using_generated = False
                self._active_pattern = "saved"
                self._waypoint_idx = 0
            return

        if pat in _SUPPORTED_PATTERNS:
            if not self._waypoints or (not self._using_generated) or self._active_pattern != pat:
                self.regenerate_route(coords, pattern=pat)
            return

        # auto_cycle: if a saved route exists AND the player is near it (and not yet expired),
        # honor it first; otherwise generate varied exploration routes right around current location.
        if not self._waypoints:
            if self._saved_waypoints and not self._saved_route_expired:
                px, py = coords
                nearest = min(
                    math.hypot(wx - px, wy - py) for wx, wy in self._saved_waypoints
                )
                if nearest <= _SAVED_ROUTE_MAX_DIST:
                    self._waypoints = list(self._saved_waypoints)
                    self._using_generated = False
                    self._active_pattern = "saved"
                    self._waypoint_idx = 0
                    return
            self.regenerate_route(coords, pattern="auto_cycle")
        elif not self._using_generated and self._saved_waypoints:
            px, py = coords
            nearest = min(math.hypot(wx - px, wy - py) for wx, wy in self._saved_waypoints)
            if nearest > _SAVED_ROUTE_MAX_DIST or self._saved_route_expired:
                self._saved_route_expired = True
                self.regenerate_route(coords, pattern="auto_cycle")

    def current_waypoint(self) -> tuple[int, int] | None:
        if not self._waypoints:
            return None
        return self._waypoints[self._waypoint_idx % len(self._waypoints)]

    def has_saved_route(self) -> bool:
        return bool(self.config.route_pattern == "saved" and (self._waypoints or self._saved_waypoints))

    def mark_route_detour(self) -> None:
        if not self._using_generated and (self._waypoints or self._saved_waypoints):
            self._route_needs_reentry = True
            self._reentry_point = None
            self._last_heading_rad = None
            self._heading_needs_refresh = False
            self._heading_anchor_coords = None

    def reenter_saved_route(self, coords: tuple[int, int]) -> tuple[int, int] | None:
        self._route_needs_reentry = False
        self._reentry_point = None
        self._last_heading_rad = None
        self._heading_needs_refresh = False
        self._heading_anchor_coords = None
        if self._using_generated or not self._waypoints:
            return None
        if len(self._waypoints) == 1:
            self._waypoint_idx = 0
            return self._waypoints[0]

        px, py = int(coords[0]), int(coords[1])
        best_i = 0
        best_qx = float(self._waypoints[0][0])
        best_qy = float(self._waypoints[0][1])
        best_key: tuple[float, int] | None = None
        for i in range(len(self._waypoints) - 1):
            ax, ay = self._waypoints[i]
            bx, by = self._waypoints[i + 1]
            vx, vy = bx - ax, by - ay
            seg_len_sq = vx * vx + vy * vy
            t = 0.0 if seg_len_sq <= 1e-6 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len_sq))
            qx, qy = ax + t * vx, ay + t * vy
            dist = math.hypot(px - qx, py - qy)
            cand_idx = i + (1 if self._waypoint_dir >= 0 else 0)
            key = (dist, abs(cand_idx - self._waypoint_idx))
            if best_key is None or key < best_key:
                best_key = key
                best_i = i
                best_qx = qx
                best_qy = qy
        best_dist = best_key[0] if best_key is not None else 0.0

        if self.config.route_loop_mode == "ping_pong":
            fwd_idx = (best_i + 1) if self._waypoint_dir >= 0 else best_i
            self._waypoint_idx = fwd_idx
            if math.hypot(self._waypoints[fwd_idx][0] - px, self._waypoints[fwd_idx][1] - py) <= self.config.arrival_radius:
                self._advance_waypoint()
        else:
            fwd_idx = (best_i + 1) % len(self._waypoints)
            self._waypoint_idx = fwd_idx
            if math.hypot(self._waypoints[fwd_idx][0] - px, self._waypoints[fwd_idx][1] - py) <= self.config.arrival_radius:
                self._advance_waypoint()

        wp_fwd = self._waypoints[self._waypoint_idx]
        dist_to_fwd = math.hypot(wp_fwd[0] - px, wp_fwd[1] - py)
        proj_to_fwd = math.hypot(best_qx - wp_fwd[0], best_qy - wp_fwd[1])
        if (
            best_dist > max(self.config.arrival_radius * 1.5, 25.0)
            and proj_to_fwd > self.config.arrival_radius * 1.2
            and (best_dist + 10.0) < dist_to_fwd
        ):
            self._reentry_point = (_clamp_coord(best_qx), _clamp_coord(best_qy))
            return self._reentry_point
        return wp_fwd

    def steer_toward_screen_point(
        self,
        point: tuple[int, int],
        frame_size: tuple[int, int],
        now: float,
        *,
        deadband_ratio: float = 0.08,
        steer_cooldown_sec: float = 0.65,
    ) -> NavStep:
        if frame_size[0] > 0 and frame_size[1] > 0:
            self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        fw = max(1, self.frame_size[0])
        cx = fw / 2.0
        dx = float(point[0]) - cx
        deadband = max(60.0, fw * float(deadband_ratio))
        if abs(dx) > deadband and (
            self._last_approach_steer_at is None
            or (now - self._last_approach_steer_at) >= steer_cooldown_sec
        ):
            direction: Literal["left", "right"] = "right" if dx > 0.0 else "left"
            err_ratio = min(1.0, abs(dx) / max(1.0, fw * 0.5))
            hold = max(0.08, min(0.32, err_ratio * 0.30))
            self.turn_camera(direction, hold, now)
            self._last_heading_rad = None
            self._heading_needs_refresh = False
            self._heading_anchor_coords = None
            self._last_approach_steer_at = now
            self._ensure_walk_held(now)
            return NavStep(phase="patrol", action=f"approach_turn_{direction}_and_walk", stuck=False)
        self._ensure_walk_held(now)
        return NavStep(phase="patrol", action="approach_walk_forward", stuck=False)

    def _filter_coords(
        self, coords: tuple[int, int] | None, now: float
    ) -> tuple[int, int] | None:
        if coords is None:
            return None
        pt = (int(coords[0]), int(coords[1]))
        if (
            self._last_accepted_coords is None
            or self._last_accepted_coords_at is None
            or (now - self._last_accepted_coords_at) >= 1.0
        ):
            self._last_accepted_coords = pt
            self._last_accepted_coords_at = now
            self._pending_coords = None
            self._pending_coords_count = 0
            return pt
        dist = math.hypot(
            pt[0] - self._last_accepted_coords[0],
            pt[1] - self._last_accepted_coords[1],
        )
        if dist > 120.0:
            if (
                self._pending_coords is not None
                and math.hypot(
                    pt[0] - self._pending_coords[0],
                    pt[1] - self._pending_coords[1],
                )
                <= 120.0
            ):
                self._pending_coords_count += 1
            else:
                self._pending_coords = pt
                self._pending_coords_count = 1
            if self._pending_coords_count >= 2:
                self._last_accepted_coords = pt
                self._last_accepted_coords_at = now
                self._pending_coords = None
                self._pending_coords_count = 0
                return pt
            return None
        self._last_accepted_coords = pt
        self._last_accepted_coords_at = now
        self._pending_coords = None
        self._pending_coords_count = 0
        return pt

    def stop_movement(self) -> None:
        self._last_move_at = None
        self._last_visual_move_at = None
        self._last_approach_sample_at = None
        self._last_move_coords = None
        self._last_accepted_coords = None
        self._last_accepted_coords_at = None
        self._pending_coords = None
        self._pending_coords_count = 0
        self._heading_needs_refresh = False
        self._heading_measure_after = 0.0
        self._heading_anchor_coords = None
        self._last_approach_steer_at = None
        if not self._holding_walk:
            return
        walk_key = self._active_walk_key or "w"
        self._holding_walk = False
        self._active_walk_key = None
        self._walk_started_at = None
        self._local_leg_started_at = None
        if getattr(self.input_ctrl, "dry_run", False):
            return
        try:
            self.input_ctrl.key_up(walk_key)
        except Exception:
            pass

    def _ensure_walk_held(self, now: float) -> str:
        if not self.config.continuous_walk:
            self.input_ctrl.tap_key("w", hold_sec=max(0.4, float(self.config.walk_hold_sec)))
            return "walk_forward"
        is_held_fn = getattr(self.input_ctrl, "is_key_held", None)
        actually_held = bool(is_held_fn("w")) if callable(is_held_fn) else self._holding_walk
        if not self._holding_walk or not actually_held:
            self.input_ctrl.key_down("w")
            self._holding_walk = True
            self._active_walk_key = "w"
            self._walk_started_at = now
            return "walk_hold_start"
        return "walk_hold"

    def _ensure_walk_held_nonblocking(self, now: float) -> str:
        is_held_fn = getattr(self.input_ctrl, "is_key_held", None)
        actually_held = bool(is_held_fn("w")) if callable(is_held_fn) else self._holding_walk
        if not self._holding_walk or not actually_held:
            self.input_ctrl.key_down("w")
            self._holding_walk = True
            self._active_walk_key = "w"
            self._walk_started_at = now
            return "walk_hold_start"
        return "walk_hold"

    def reset_sweep(
        self,
        quick: bool = False,
        *,
        steps_override: int | None = None,
        turn_dir: Literal["left", "right"] | None = None,
    ) -> None:
        self.stop_movement()
        self._last_move_at = None
        self._last_visual_move_at = None
        self._last_move_coords = None
        self._heading_needs_refresh = False
        self._heading_measure_after = 0.0
        self._heading_anchor_coords = None
        self._last_heading_rad = None
        self._last_approach_steer_at = None
        self._sweep_count = 0
        self._last_sweep_at = None
        self._sweep_turn_dir = turn_dir if turn_dir in ("left", "right") else "right"
        if steps_override is not None:
            self._sweep_limit_override = max(1, int(steps_override))
        elif quick:
            self._sweep_limit_override = min(2, max(1, int(self.config.sweep_steps)))
        else:
            self._sweep_limit_override = None
        if not quick and steps_override is None:
            self._search_started_at = None
            self._relocating = False
            self._relocate_until = 0.0
            self._escape_clear_until = 0.0

    def turn_camera(
        self,
        direction: Literal["left", "right"],
        hold_sec: float,
        now: float,
        *,
        drag_duration: float | None = None,
    ) -> str:
        hold = max(0.0, float(hold_sec))
        if self.config.camera_rotate_mode == "right_drag":
            cx = self.frame_size[0] // 2
            cy = self.frame_size[1] // 2
            base_dx = max(36, min(110, self.frame_size[0] // 18))
            scale = max(0.25, min(2.8, hold / 0.22))
            drag_dx = max(24, min(300, int(round(base_dx * scale))))
            signed_dx = drag_dx if direction == "right" else -drag_dx
            dur = (
                float(drag_duration)
                if drag_duration is not None
                else max(0.08, min(0.35, hold * 0.45))
            )
            self.input_ctrl.right_drag_client(
                cx, cy, cx + signed_dx, cy, duration=dur
            )
            self._note_turn(now, max(hold, dur))
            self.last_camera_turn_at = time.monotonic()
            return "camera_right_drag" if direction == "right" else "camera_left_drag"
        key = (
            self.config.camera_right_key
            if direction == "right"
            else self.config.camera_left_key
        )
        self.input_ctrl.tap_key(key, hold_sec=hold)
        self._note_turn(now, hold)
        self.last_camera_turn_at = time.monotonic()
        return f"camera_key:{key}"

    def rotate_camera_once(
        self,
        *,
        key_hold_sec: float = 0.22,
        drag_duration: float = 0.10,
        now: float | None = None,
        direction: Literal["left", "right"] = "right",
    ) -> str:
        if now is not None:
            return self.turn_camera(
                direction,
                key_hold_sec,
                now,
                drag_duration=drag_duration,
            )
        if self.config.camera_rotate_mode == "right_drag":
            cx = self.frame_size[0] // 2
            cy = self.frame_size[1] // 2
            drag_dx = max(36, min(110, self.frame_size[0] // 18))
            signed_dx = drag_dx if direction == "right" else -drag_dx
            self.input_ctrl.right_drag_client(
                cx, cy, cx + signed_dx, cy, duration=drag_duration
            )
            return "camera_right_drag" if direction == "right" else "camera_left_drag"
        key = (
            self.config.camera_right_key
            if direction == "right"
            else self.config.camera_left_key
        )
        self.input_ctrl.tap_key(key, hold_sec=key_hold_sec)
        return f"camera_key:{key}"

    def step_camera_sweep(self, now: float) -> NavStep:
        self.stop_movement()
        self._last_move_at = None
        self._last_visual_move_at = None
        self._last_move_coords = None
        if (
            self._last_sweep_at is not None
            and (now - self._last_sweep_at) < self.config.step_settle_sec
        ):
            return NavStep(phase="camera", action="settle", stuck=False)

        rotate_action = self.rotate_camera_once(now=now, direction=self._sweep_turn_dir)
        self._last_heading_rad = None
        self._heading_needs_refresh = False
        self._heading_anchor_coords = None

        self._last_sweep_at = now
        self._sweep_count += 1
        steps_needed = (
            self._sweep_limit_override
            if self._sweep_limit_override is not None
            else max(1, int(self.config.sweep_steps))
        )
        if self._sweep_count >= steps_needed:
            self._sweep_count = 0
            self._sweep_limit_override = None
            self._sweep_turn_dir = "right"
            return NavStep(phase="patrol", action="sweep_complete", stuck=False)

        return NavStep(phase="camera", action=rotate_action, stuck=False)

    def _step_local_patrol(self, now: float) -> NavStep:
        # Varied leg schedule (different lengths & turn angles) avoids circling one spot.
        schedule: tuple[tuple[float, Literal["left", "right"] | None, float], ...] = (
            (1.0, None, 0.0),
            (1.3, "right", 0.22),
            (1.6, None, 0.0),
            (1.1, "left", 0.34),
            (1.5, "right", 0.42),
            (1.2, None, 0.0),
        )
        if self.config.continuous_walk:
            if self._local_leg_started_at is None:
                self._local_leg_started_at = now
                self._ensure_walk_held(now)
                return NavStep(phase="patrol", action="local_patrol_walk", stuck=False)
            leg_mult, turn_dir, turn_hold = schedule[self._local_patrol_step % len(schedule)]
            leg_sec = max(0.5, float(self.config.local_leg_sec)) * leg_mult
            if (now - self._local_leg_started_at) >= leg_sec:
                self._local_patrol_step += 1
                self._local_leg_started_at = now
                if turn_dir is not None and turn_hold > 0.0:
                    self.turn_camera(turn_dir, turn_hold, now)
            self._ensure_walk_held(now)
            return NavStep(phase="patrol", action="local_patrol_walk", stuck=False)

        _, turn_dir, turn_hold = schedule[self._local_patrol_step % len(schedule)]
        self._local_patrol_step += 1
        hold = max(0.6, float(self.config.walk_hold_sec))
        if turn_dir is not None and turn_hold > 0.0:
            self.turn_camera(turn_dir, turn_hold, now)
        self.input_ctrl.tap_key("w", hold_sec=hold)
        return NavStep(phase="patrol", action="local_patrol_walk", stuck=False)

    def _note_turn(self, now: float, hold_sec: float) -> None:
        """Suppress visual-motion stuck baseline briefly while turning camera/character."""
        self._ignore_motion_until = max(self._ignore_motion_until, now + max(0.0, hold_sec) + 0.25)

    def _update_motion_and_check_stuck(
        self,
        coords: tuple[int, int] | None,
        motion_score: float | None,
        now: float,
        *,
        clicked_target: bool = False,
    ) -> tuple[bool, float | None]:
        """Track movement from coords and/or visual world motion.

        Returns (is_stuck, heading_rad_if_updated).
        """
        heading_update: float | None = None
        stuck_limit = float(self.config.patrol_stuck_sec)
        min_move_delta = _MIN_MOVE_DELTA
        min_world_motion = _MIN_WORLD_MOTION
        if clicked_target:
            stuck_limit = min(stuck_limit, _CLICK_APPROACH_STUCK_SEC)
            min_move_delta = _CLICK_APPROACH_MIN_MOVE_DELTA
            min_world_motion = _CLICK_APPROACH_MIN_WORLD_MOTION
        can_reset_stuck = (
            self._escape_clear_until <= 0.0
            or now >= self._escape_clear_until + _ESCAPE_STUCK_RESET_GRACE_SEC
        )
        visual_moving = (
            motion_score is not None
            and now >= self._ignore_motion_until
            and motion_score >= min_world_motion
        )
        if coords is not None:
            px, py = int(coords[0]), int(coords[1])
            if self._last_move_coords is None:
                self._last_move_coords = (px, py)
                self._last_move_at = now
                self._last_visual_move_at = now
                return (False, None)
            dx_move = px - self._last_move_coords[0]
            dy_move = py - self._last_move_coords[1]
            if math.hypot(dx_move, dy_move) >= min_move_delta:
                heading_update = math.atan2(dy_move, dx_move)
                self._last_move_coords = (px, py)
                self._last_move_at = now
                self._last_visual_move_at = now
                if can_reset_stuck:
                    self._stuck_attempts = 0
                    self._roam_stuck_count = 0
                return (False, heading_update)
            if visual_moving:
                self._last_visual_move_at = now
            elif self._last_visual_move_at is None:
                self._last_visual_move_at = now

            if self._last_move_at is not None and (now - self._last_move_at) >= stuck_limit:
                return (True, None)
            return (False, None)

        # Coords OCR missing: fall back to visual world motion while walking.
        if motion_score is None:
            return (False, None)
        if now < self._ignore_motion_until:
            self._last_visual_move_at = now
            return (False, None)
        if visual_moving:
            self._last_visual_move_at = now
            if can_reset_stuck:
                self._stuck_attempts = 0
                self._roam_stuck_count = 0
            return (False, None)
        if self._last_visual_move_at is None:
            self._last_visual_move_at = now
            return (False, None)
        if (now - self._last_visual_move_at) >= stuck_limit:
            return (True, None)
        return (False, None)

    def approach_is_blocked(
        self, coords: tuple[int, int] | None, motion_score: float | None, now: float,
        *, clicked_target: bool = False,
    ) -> bool | None:
        """Return None when there is no recent movement evidence."""
        coords = self._filter_coords(coords, now)
        if coords is None and (motion_score is None or now < self._ignore_motion_until):
            if self._last_approach_sample_at is not None and now - self._last_approach_sample_at <= 1.0:
                return False
            self._last_move_coords = None
            self._last_move_at = None
            self._last_visual_move_at = None
            return None
        self._last_approach_sample_at = now
        blocked, _ = self._update_motion_and_check_stuck(
            coords, motion_score, now, clicked_target=clicked_target
        )
        return blocked

    def _handle_stuck(self, now: float) -> NavStep:
        saved_coords = self._last_move_coords
        self.stop_movement()
        self._last_move_coords = saved_coords
        attempt = self._stuck_attempts
        sidestep_key = "a" if (attempt % 2 == 0) else "d"
        turn_dir: Literal["left", "right"] = "left" if sidestep_key == "a" else "right"
        if attempt == 0:
            back_hold, strafe_hold, turn_hold, run_hold, clearance_sec = (
                0.70,
                0.35,
                0.90,
                0.65,
                2.0,
            )
        else:
            back_hold, strafe_hold, turn_hold, run_hold, clearance_sec = (
                0.95,
                0.50,
                1.10,
                0.85,
                2.8,
            )
        self.input_ctrl.tap_key("s", hold_sec=back_hold)
        self.input_ctrl.tap_key(sidestep_key, hold_sec=strafe_hold)
        self.turn_camera(turn_dir, turn_hold, now)
        self.input_ctrl.tap_key("w", hold_sec=run_hold)
        self.note_obstacle_escape(
            now,
            turn_dir,
            back_hold + strafe_hold + turn_hold + run_hold,
            clearance_sec=clearance_sec,
        )
        if self._reentry_point is not None:
            self._reentry_point = None
        self._stuck_attempts += 1
        self._last_move_at = now
        self._last_visual_move_at = now
        if self._stuck_attempts >= _MAX_STUCK_ATTEMPTS:
            self._advance_waypoint()
            self._stuck_attempts = 0
        return NavStep(phase="patrol", action="sidestep_stuck", stuck=True)

    def _next_wide_orbit_leg(self) -> tuple[float, float]:
        """Return (leg_sec, turn_hold_sec) for wide expanding orbital sweeps around start."""
        # 3 expanding rings x 4 curved legs = 12 wide sweeping legs per side before reversing.
        ring_legs = (4.2, 6.0, 7.8)
        idx = self._roam_leg_idx
        ring_idx = (idx // 4) % len(ring_legs)
        leg_sec = ring_legs[ring_idx]
        turn_hold = 0.42
        self._roam_leg_idx = idx + 1
        if self._roam_leg_idx >= len(ring_legs) * 4:
            self._roam_leg_idx = 0
            self._roam_turn_dir = -self._roam_turn_dir
        return (leg_sec, turn_hold)

    def _handle_free_roam_stuck(self, now: float) -> NavStep:
        saved_coords = self._last_move_coords
        self.stop_movement()
        self._last_move_coords = saved_coords
        level = self._roam_stuck_count
        sidestep_key = "a" if (level % 2 == 0) else "d"
        turn_dir: Literal["left", "right"] = "left" if sidestep_key == "a" else "right"
        if level == 0:
            back_hold, strafe_hold, turn_hold, run_hold, clearance_sec = (
                0.70,
                0.35,
                0.90,
                0.60,
                2.0,
            )
        elif level == 1:
            back_hold, strafe_hold, turn_hold, run_hold, clearance_sec = (
                0.95,
                0.50,
                1.10,
                0.80,
                2.6,
            )
        else:
            # Deep trap / dead-end wall: back well out and turn ~180 degrees away.
            back_hold, strafe_hold, turn_hold, run_hold, clearance_sec = (
                1.15,
                0.60,
                1.30,
                1.00,
                3.2,
            )
        self.input_ctrl.tap_key("s", hold_sec=back_hold)
        self.input_ctrl.tap_key(sidestep_key, hold_sec=strafe_hold)
        self.turn_camera(turn_dir, turn_hold, now)
        self.input_ctrl.tap_key("w", hold_sec=run_hold)
        self.note_obstacle_escape(
            now,
            turn_dir,
            back_hold + strafe_hold + turn_hold + run_hold,
            clearance_sec=clearance_sec,
        )
        self._roam_stuck_count += 1
        self._roam_turn_dir = -self._roam_turn_dir
        self._relocating = False
        self._relocate_until = 0.0
        self._roam_leg_idx = 0
        self._roam_leg_sec, _ = self._next_wide_orbit_leg()
        if level >= 1:
            # Give a longer straight run after escaping a tough obstacle before curving again.
            self._roam_leg_sec = max(self._roam_leg_sec, 5.2)
        self._local_leg_started_at = now
        self._last_move_at = now
        self._last_visual_move_at = now
        return NavStep(phase="patrol", action="free_roam_unstuck", stuck=True)

    def _step_free_roam(
        self,
        coords: tuple[int, int] | None,
        now: float,
        motion_score: float | None = None,
    ) -> NavStep:
        if not self.config.local_patrol_enabled:
            self.stop_movement()
            return NavStep(phase="done", action="local_patrol_disabled", stuck=False)

        is_stuck, _ = self._update_motion_and_check_stuck(coords, motion_score, now)
        if is_stuck:
            return self._handle_free_roam_stuck(now)

        if self._search_started_at is None:
            self._search_started_at = now

        if self._relocating:
            if now < self._relocate_until:
                if self.config.continuous_walk:
                    self._ensure_walk_held(now)
                else:
                    self._ensure_walk_held_nonblocking(now)
                return NavStep(phase="patrol", action="free_roam_relocate", stuck=False)
            self._relocating = False
            if not self.config.continuous_walk and self._holding_walk:
                self.stop_movement()
            self._search_started_at = now
            self._roam_leg_idx = 0
            self._roam_leg_sec, _ = self._next_wide_orbit_leg()
            self._local_leg_started_at = now
        elif (now - self._search_started_at) >= _RELOCATE_AFTER_SEC:
            turn_sign, turn_hold = _RELOCATE_TURNS[self._relocate_idx % len(_RELOCATE_TURNS)]
            self._relocate_idx += 1
            turn_dir: Literal["left", "right"] = "right" if turn_sign > 0 else "left"
            self.turn_camera(turn_dir, turn_hold, now)
            self._relocating = True
            self._relocate_until = now + _RELOCATE_SPRINT_SEC
            if self.config.continuous_walk:
                self._ensure_walk_held(now)
            else:
                self._ensure_walk_held_nonblocking(now)
            return NavStep(phase="patrol", action="free_roam_relocate", stuck=False)

        if self.config.continuous_walk:
            if self._local_leg_started_at is None:
                self._local_leg_started_at = now
                self._roam_leg_sec, _ = self._next_wide_orbit_leg()
                self._ensure_walk_held(now)
                return NavStep(phase="patrol", action="free_roam_walk", stuck=False)
            if (now - self._local_leg_started_at) >= self._roam_leg_sec:
                turn_dir_str: Literal["left", "right"] = (
                    "right" if self._roam_turn_dir > 0.0 else "left"
                )
                leg_sec, turn_hold = self._next_wide_orbit_leg()
                self.turn_camera(turn_dir_str, turn_hold, now)
                self._local_leg_started_at = now
                self._roam_leg_sec = leg_sec
            self._ensure_walk_held(now)
            return NavStep(phase="patrol", action="free_roam_walk", stuck=False)

        if self._local_patrol_step > 0:
            turn_dir_str = "right" if self._roam_turn_dir > 0.0 else "left"
            _, turn_hold = self._next_wide_orbit_leg()
            self.turn_camera(turn_dir_str, turn_hold, now)
        self._local_patrol_step += 1
        self.input_ctrl.tap_key("w", hold_sec=max(1.2, float(self.config.walk_hold_sec)))
        return NavStep(phase="patrol", action="free_roam_walk", stuck=False)

    def step_patrol(
        self,
        coords: tuple[int, int] | None,
        now: float,
        motion_score: float | None = None,
    ) -> NavStep:
        filtered_coords = self._filter_coords(coords, now)
        if self.config.route_pattern == "free_roam":
            return self._step_free_roam(filtered_coords, now, motion_score=motion_score)

        if filtered_coords is not None:
            self._maybe_ensure_route_for_coords(filtered_coords)

        if not self._waypoints:
            if self.config.local_patrol_enabled:
                is_stuck, _ = self._update_motion_and_check_stuck(None, motion_score, now)
                if is_stuck:
                    return self._handle_free_roam_stuck(now)
                return self._step_local_patrol(now)
            self.stop_movement()
            return NavStep(phase="done", action="no_waypoints", stuck=False)

        if filtered_coords is None:
            is_stuck, _ = self._update_motion_and_check_stuck(None, motion_score, now)
            if is_stuck:
                return self._handle_free_roam_stuck(now)
            self._step_local_patrol(now)
            return NavStep(phase="patrol", action="blind_patrol_pulse", stuck=False)

        px, py = filtered_coords
        is_stuck, heading_update = self._update_motion_and_check_stuck(
            (px, py), motion_score, now
        )
        if self._heading_needs_refresh:
            if now >= self._heading_measure_after:
                if self._heading_anchor_coords is None:
                    self._heading_anchor_coords = (px, py)
                else:
                    dx_post = px - self._heading_anchor_coords[0]
                    dy_post = py - self._heading_anchor_coords[1]
                    if math.hypot(dx_post, dy_post) >= _MIN_MOVE_DELTA:
                        self._last_heading_rad = math.atan2(dy_post, dx_post)
                        self._heading_needs_refresh = False
                        self._heading_anchor_coords = None
        elif heading_update is not None:
            self._last_heading_rad = heading_update
        if is_stuck:
            return self._handle_stuck(now)

        if (
            now >= self._escape_clear_until
            and self._route_needs_reentry
            and not self._using_generated
            and self._waypoints
        ):
            self.reenter_saved_route((px, py))

        if self._search_started_at is None:
            self._search_started_at = now
        elif (
            self.config.route_pattern == "auto_cycle"
            and (now - self._search_started_at) >= _RELOCATE_AFTER_SEC
        ):
            self._saved_route_expired = True
            far_anchor = self._pick_next_anchor((px, py), scale=2.2)
            self.regenerate_route(far_anchor, pattern="auto_cycle")
            self._search_started_at = now
            return NavStep(
                phase="patrol",
                action=f"relocate_route:{self._active_pattern}",
                stuck=False,
            )

        if (
            self.config.local_patrol_enabled
            and self.config.route_pattern != "auto_cycle"
            and all(
                math.hypot(wx - px, wy - py) <= self.config.arrival_radius
                for wx, wy in self._waypoints
            )
        ):
            self._reentry_point = None
            return self._step_local_patrol(now)

        if self._reentry_point is not None:
            main_wp = self._waypoints[self._waypoint_idx % len(self._waypoints)]
            if (
                math.hypot(self._reentry_point[0] - px, self._reentry_point[1] - py)
                <= max(self.config.arrival_radius, 20.0)
                or math.hypot(main_wp[0] - px, main_wp[1] - py)
                <= math.hypot(self._reentry_point[0] - px, self._reentry_point[1] - py)
            ):
                self._reentry_point = None

        using_reentry = self._reentry_point is not None
        wp = self._reentry_point if using_reentry else self._waypoints[self._waypoint_idx % len(self._waypoints)]
        if not using_reentry and math.hypot(wp[0] - px, wp[1] - py) <= self.config.arrival_radius:
            next_idx = self._waypoint_idx + 1
            if next_idx >= len(self._waypoints) and self.config.route_pattern == "auto_cycle":
                self._saved_route_expired = True
                next_anchor = self._pick_next_anchor((px, py))
                self.regenerate_route(next_anchor, pattern="auto_cycle")
                return NavStep(
                    phase="patrol",
                    action=f"route_cycle:{self._active_pattern}",
                    stuck=False,
                )
            self._advance_waypoint()
            return NavStep(phase="patrol", action="waypoint_reached", stuck=False)

        target_angle = math.atan2(wp[1] - py, wp[0] - px)
        if (
            now >= self._escape_clear_until
            and self._last_heading_rad is not None
            and not self._heading_needs_refresh
        ):
            err = _wrap_angle(target_angle - self._last_heading_rad)
            if abs(err) > _HEADING_ERR_THRESHOLD_RAD:
                turn_dir_str = "right" if err > 0.0 else "left"
                turn_key = (
                    self.config.camera_right_key
                    if err > 0.0
                    else self.config.camera_left_key
                )
                if abs(err) >= math.radians(130.0):
                    hold = min(0.80, max(0.12, abs(err) / math.pi * 0.78))
                else:
                    hold = min(0.45, max(0.12, abs(err) / math.pi * 0.55))
                self.turn_camera(turn_dir_str, hold, now)
                self._heading_needs_refresh = True
                self._heading_anchor_coords = None
                self._heading_measure_after = now + max(hold, 0.20) + 0.35
                self._ensure_walk_held(now)
                return NavStep(
                    phase="patrol", action=f"turn_{turn_key}_and_walk", stuck=False
                )

        self._ensure_walk_held(now)
        return NavStep(phase="patrol", action="walk_forward", stuck=False)
