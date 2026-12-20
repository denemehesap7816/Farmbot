from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from farmbot.combat import CombatController
from farmbot.config import AppConfig
from farmbot.navigation import SmartNavigator
from farmbot.vision.detector import Detection
from farmbot.vision.hud import HudSnapshot, dismissible_panel
from farmbot.vision.ocr import fuzzy_matches_metin, match_target_pattern, parse_target_header

_VERIFY_TIMEOUT_SEC = 2.5
_LOOT_DURATION_SEC = 0.0
_KILL_HP_THRESHOLD_PCT = 15.0
_FAST_KILL_HP_THRESHOLD_PCT = 35.0
_FAST_KILL_RECENT_DAMAGE_SEC = 2.5
_TARGET_HUD_FLICKER_WINDOW_SEC = 0.25
_MIN_HP_DROP_PCT = 0.5
_CONTEST_SETTLE_SEC = 0.45
_CONTEST_CHECK_SEC = 0.95
_CONTEST_RECHECK_SEC = 3.0
_STALL_LABEL_SEC = 2.2
_VERIFY_FUZZY_THRESHOLD = 0.70
_VERIFY_OCR_PLATE_FUZZY_THRESHOLD = 0.64
_TARGET_IDENTITY_THRESHOLD = 0.72
_MISMATCH_CONFIRM_FRAMES = 3
_GLOW_MISMATCH_CONFIRM_FRAMES = 2
_ATTACK_MISMATCH_CONFIRM_FRAMES = 2
_MAX_STUCK_RETRIES = 2
_MAX_CLOSE_RECOVER_ATTEMPTS = 2
_REENGAGE_INTERVAL_SEC = 1.9
_CLOSE_SWITCH_COOLDOWN_SEC = 1.5
_SWITCH_GRACE_SEC = 0.35
_CLOSE_LOCK_RADIUS_RATIO = 0.22
_CLOSE_SWITCH_RADIUS_RATIO = 0.30
_CLOSE_SWITCH_MARGIN_RATIO = 0.11
_CLOSE_SWITCH_SOLO_SEP_RATIO = 0.22
_TRACK_MATCH_RADIUS_PX = 220.0
_DEFERRED_TARGET_TTL_SEC = 25.0
_DEFERRED_MATCH_RADIUS_PX = 240.0
_DEFERRED_MAX_MISS_FRAMES = 3
_SCOUT_INITIAL_DELAY_SEC = 0.40
_SCOUT_STEP_INTERVAL_SEC = 0.65
_SCOUT_KEY_HOLD_SEC = 0.24
_SCOUT_MAX_STEPS = 10
_SCOUT_RESCOUT_SEC = 12.0
_NEXT_TARGET_MIN_SEP_RATIO = 0.18
_APPROACH_CLICK_RADIUS_RATIO = 0.36
_APPROACH_LOST_GRACE_SEC = 1.2
_APPROACH_MAX_SEC = 8.0
_APPROACH_TRACK_RADIUS_PX = 260.0
_TARGET_PCT_RE = re.compile(r"%\s*(\d{1,3}(?:[.,]\d+)?)")


def _parse_ocr_target_hp_pct(raw_name: str) -> float | None:
    if not raw_name:
        return None
    match = _TARGET_PCT_RE.search(raw_name)
    if not match:
        return None
    try:
        val = float(match.group(1).replace(",", "."))
    except ValueError:
        return None
    if 0.0 <= val <= 100.0:
        return val
    return None


class BotState(Enum):
    IDLE = "idle"
    TEST_MODE = "test_mode"
    SEARCH_CAMERA = "search_camera"
    SEARCH_PATROL = "search_patrol"
    APPROACH_SELECT = "approach_select"
    VERIFY_TARGET = "verify_target"
    ATTACKING = "attacking"
    LOOTING = "looting"
    RECOVER_STUCK = "recover_stuck"
    RECOVER_TARGET_LOST = "recover_target_lost"
    PAUSED_SAFETY = "paused_safety"
    EMERGENCY_STOP = "emergency_stop"


@dataclass(frozen=True)
class _DeferredTarget:
    click_point: tuple[int, int]
    label: str
    level: int | None
    saved_at: float
    track_id: int | None = None
    match_radius_px: float = _DEFERRED_MATCH_RADIUS_PX


@dataclass(frozen=True)
class StepReport:
    state: BotState
    planned_action: str
    kills: int
    target_losses: int
    stuck_count: int
    safety_pauses: int
    reason: str | None
    outcome_event: dict | None = None


def _detection_meta(det: Detection | None, coords: tuple[int, int] | None = None) -> dict[str, Any]:
    if det is None:
        return {
            "source": "",
            "label": "",
            "level": None,
            "confidence": 0.0,
            "box": [],
            "coords_x": coords[0] if coords is not None else None,
            "coords_y": coords[1] if coords is not None else None,
        }
    return {
        "source": det.source,
        "label": det.label,
        "level": det.level,
        "confidence": float(det.confidence),
        "box": list(det.box),
        "coords_x": coords[0] if coords is not None else None,
        "coords_y": coords[1] if coords is not None else None,
    }


class FarmbotFSM:
    """Deterministic Metin farmbot state machine with safety gates and dry-run lock."""

    def __init__(
        self,
        config: AppConfig,
        combat: CombatController,
        navigator: SmartNavigator,
        input_ctrl: Any,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.combat = combat
        self.navigator = navigator
        self.input_ctrl = input_ctrl
        self.dry_run = bool(dry_run)

        self.state: BotState = BotState.TEST_MODE if self.dry_run else BotState.IDLE
        self.reason: str | None = None

        self.kills: int = 0
        self.target_losses: int = 0
        self.stuck_count: int = 0
        self.safety_pauses: int = 0

        self._blacklist: dict[tuple[int, int], float] = {}
        self._last_now: float | None = None
        self._last_candidate_wait: float | None = None
        self._closing_panel: str | None = None
        self._zero_hp_since: float | None = None
        self._critical_hp_since: float | None = None

        self._pending_target: Detection | None = None
        self._tracked_target_pt: tuple[int, int] | None = None
        self._deferred_target: _DeferredTarget | None = None
        self._deferred_miss_frames: int = 0
        self._scouted_next_target: _DeferredTarget | None = None
        self._last_switch_ts: float | None = None
        self._switch_prev_sig: tuple[str, float | None] | None = None
        self._switch_grace_until: float = 0.0
        self._verify_deadline: float | None = None
        self._mismatch_frames: int = 0
        self._attack_mismatch_frames: int = 0
        self._active_target_meta: dict[str, Any] = {}
        self._contest_check: tuple[float, float | None] | None = None
        self._next_contest_check_at = 0.0

        self._attack_start_ts: float | None = None
        self._last_hp_drop_ts: float | None = None
        self._last_target_seen_ts: float | None = None
        self._target_missing_frames: int = 0
        self._last_target_hp: float | None = None
        self._best_hp: float | None = None
        self._damage_confirmed: bool = False
        self._ever_damaged: bool = False
        self._ocr_best_hp: float | None = None
        self._pending_ocr_drop_val: float | None = None
        self._pending_ocr_drop_count: int = 0
        self._reclick_after_buff: bool = False
        self._last_reengage_at: float | None = None
        self._reengage_count: int = 0
        self._close_recover_attempts: int = 0
        self._scout_started_at: float | None = None
        self._last_scout_at: float | None = None
        self._scout_steps: int = 0
        self._next_target_spotted: bool = False
        self._stuck_retries: int = 0
        self._loot_until: float | None = None
        self._consecutive_losses: int = 0
        self._last_frame_size: tuple[int, int] = (1920, 1032)
        self._approach_target: Detection | None = None
        self._approach_started_at: float | None = None
        self._approach_last_seen_at: float | None = None
        self._approach_last_pt: tuple[int, int] | None = None
        self._approach_from_verify_retry: bool = False
        self._verify_approach_retried: bool = False
        self._approach_escape_count: int = 0

    def _clear_approach_state(self) -> None:
        self._approach_target = None
        self._approach_started_at = None
        self._approach_last_seen_at = None
        self._approach_last_pt = None
        self._approach_from_verify_retry = False

    def set_state(self, state: BotState, reason: str | None = None) -> None:
        prev = self.state
        if (
            (prev == BotState.SEARCH_PATROL and state not in (BotState.SEARCH_PATROL, BotState.APPROACH_SELECT))
            or (prev == BotState.APPROACH_SELECT and state not in (BotState.APPROACH_SELECT, BotState.SEARCH_PATROL))
        ) or state in (
            BotState.PAUSED_SAFETY,
            BotState.EMERGENCY_STOP,
            BotState.IDLE,
            BotState.TEST_MODE,
        ):
            stop_fn = getattr(self.navigator, "stop_movement", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception:
                    pass
        if (
            prev == BotState.ATTACKING and state != BotState.ATTACKING
        ) or state in (
            BotState.PAUSED_SAFETY,
            BotState.EMERGENCY_STOP,
            BotState.IDLE,
            BotState.TEST_MODE,
        ):
            sync_fn = getattr(self.combat, "sync_attack_hold", None)
            if callable(sync_fn):
                try:
                    sync_fn(False)
                except Exception:
                    pass
        if state != BotState.VERIFY_TARGET:
            self._mismatch_frames = 0
        if state != BotState.ATTACKING:
            self._contest_check = None
            self._next_contest_check_at = 0.0
            self._attack_mismatch_frames = 0
            self._target_missing_frames = 0
        if state != BotState.APPROACH_SELECT:
            self._clear_approach_state()
        self.state = state
        self.reason = reason

    def add_blacklist(self, pt: tuple[int, int], now: float) -> None:
        key = (int(pt[0]), int(pt[1]))
        self._blacklist[key] = float(now)
        self._last_now = float(now)

    def blacklist_points(self, now: float | None = None) -> list[tuple[int, int]]:
        ttl = float(self.config.safety.blacklist_ttl_sec)
        ref_now = self._last_now if now is None else float(now)
        if now is not None:
            self._last_now = ref_now
        if ref_now is not None:
            expired = [pt for pt, ts in self._blacklist.items() if (ref_now - ts) >= ttl]
            for pt in expired:
                del self._blacklist[pt]
        return list(self._blacklist.keys())

    def _report(
        self,
        planned_action: str,
        outcome_event: dict | None = None,
        reason_override: str | None = None,
    ) -> StepReport:
        reason = reason_override if reason_override is not None else self.reason
        return StepReport(
            state=self.state,
            planned_action=planned_action,
            kills=self.kills,
            target_losses=self.target_losses,
            stuck_count=self.stuck_count,
            safety_pauses=self.safety_pauses,
            reason=reason,
            outcome_event=outcome_event,
        )

    def _check_safety_reason(
        self, hud: HudSnapshot, now: float, frozen: bool
    ) -> str | None:
        safety = self.config.safety

        # Track sustained zero player HP for death detection.
        zero_hp_sustained = False
        if hud.player_hp_pct is not None and hud.player_hp_pct <= 0.0:
            if self._zero_hp_since is None:
                self._zero_hp_since = now
            zero_hp_sustained = (now - self._zero_hp_since) >= float(safety.death_zero_hp_sec)
        else:
            self._zero_hp_since = None

        # Track sustained critical player HP so a single occluded/flashed frame never pauses.
        critical_hp_sustained = False
        if (
            hud.player_hp_pct is not None
            and hud.player_hp_pct <= float(safety.critical_hp_pause_pct)
        ):
            if self._critical_hp_since is None:
                self._critical_hp_since = now
            critical_hp_sustained = (now - self._critical_hp_since) >= float(
                getattr(safety, "critical_hp_sec", 0.8)
            )
        else:
            self._critical_hp_since = None

        if hud.captcha_signal and safety.captcha_pause:
            return "captcha"
        if frozen:
            return "freeze"
        if hud.disconnect_signal:
            return "disconnect"
        if hud.death_signal or zero_hp_sustained:
            return "death"
        if critical_hp_sustained:
            return "critical_hp"
        if hud.gm_signal and safety.gm_alert_pause:
            return "gm_alert"
        if hud.whisper_signal and safety.whisper_alert_pause:
            return "whisper_alert"
        if getattr(self.combat, "pot_depletion_alert", False):
            return "potion_depleted"
        if hud.inventory_full_signal:
            return "inventory_full"
        return None

    def _has_specific_target_label(self, label: str) -> bool:
        if self.config.farm_mode == "monster":
            return self._has_readable_name(label)
        return fuzzy_matches_metin(label, "Metin") >= _TARGET_IDENTITY_THRESHOLD

    def _matches_target_rules(
        self,
        label: str,
        level: int | None,
        threshold: float = _VERIFY_FUZZY_THRESHOLD,
    ) -> bool:
        farm_mode = self.config.farm_mode
        for rule in self.config.active_target_rules():
            if not rule.enabled:
                continue
            if match_target_pattern(label, rule.name_pattern, farm_mode=farm_mode) < threshold:
                continue
            is_restricted = rule.min_level > 1 or rule.max_level < 120
            if level is None:
                if is_restricted:
                    continue
            elif not (rule.min_level <= level <= rule.max_level):
                continue
            return True
        return False

    @staticmethod
    def _has_confirmed_target_hud(hud: HudSnapshot) -> bool:
        if not hud.target_present:
            return False
        if (hud.target_raw_name or "").strip():
            return True
        return hud.target_hp_pct is not None and hud.target_hp_pct >= 1.0

    @staticmethod
    def _has_readable_name(text: str) -> bool:
        return sum(1 for ch in text if ch.isalpha()) >= 3

    def _deselect(
        self,
        frame_size: tuple[int, int],
        hud: HudSnapshot | None = None,
    ) -> str:
        mode = self.config.combat.deselect_mode
        if mode == "next_target":
            if hud is None or self._has_confirmed_target_hud(hud):
                self.input_ctrl.tap_key("tab")
                return "deselect:next_target"
            return "deselect:skipped_no_target"
        if hud is not None and not self._has_confirmed_target_hud(hud):
            return "deselect:skipped_no_target"
        self.input_ctrl.tap_key("esc")
        return "deselect:esc"

    def _turn_camera(self, direction: str, hold_sec: float, now: float) -> str:
        turn_fn = getattr(self.navigator, "turn_camera", None)
        if callable(turn_fn):
            return str(turn_fn(direction, hold_sec, now))
        if direction == "right":
            rot_fn = getattr(self.navigator, "rotate_camera_once", None)
            if callable(rot_fn):
                return str(rot_fn(key_hold_sec=hold_sec))
        key = (
            self.config.patrol.camera_right_key
            if direction == "right"
            else self.config.patrol.camera_left_key
        )
        self.input_ctrl.tap_key(key, hold_sec=hold_sec)
        return f"camera_key:{key}"

    def _pick_top_accepted(
        self,
        detections: list[Detection],
        frame_size: tuple[int, int] | None = None,
    ) -> Detection | None:
        accepted = [det for det in detections if det.accepted]
        if not accepted:
            return None
        if self.config.farm_mode == "monster":
            fw, fh = frame_size if frame_size is not None else self._last_frame_size
            cx, cy = float(fw) / 2.0, float(fh) / 2.0
            return min(
                accepted,
                key=lambda d: (
                    math.hypot(d.click_point[0] - cx, d.click_point[1] - cy),
                    d.rule_priority if d.rule_priority is not None else 9999,
                    -d.score,
                ),
            )
        return accepted[0]

    def _wait_for_candidate(self, detections: list[Detection], now: float) -> bool:
        if self._last_candidate_wait is not None and now - self._last_candidate_wait < 0.5:
            return False
        if any(det.reject_reason == "awaiting_second_frame" for det in detections):
            self._last_candidate_wait = now
            self.navigator.stop_movement()
            return True
        return False

    def _click_candidate(
        self,
        det: Detection,
        now: float,
        *,
        is_switch: bool = False,
        prev_hud: HudSnapshot | None = None,
    ) -> str:
        self._mark_route_detour()
        stop_fn = getattr(self.navigator, "stop_movement", None)
        if callable(stop_fn):
            stop_fn()
        x, y = int(det.click_point[0]), int(det.click_point[1])
        self._pending_target = det
        self._tracked_target_pt = (x, y)
        if is_switch:
            self._last_switch_ts = now
            self._switch_grace_until = now + _SWITCH_GRACE_SEC
            if prev_hud is not None:
                self._switch_prev_sig = (
                    (prev_hud.target_raw_name or "").strip(),
                    prev_hud.target_hp_pct,
                )
            else:
                self._switch_prev_sig = None
        else:
            self._last_switch_ts = None
            self._switch_prev_sig = None
            self._switch_grace_until = 0.0
        self._last_reengage_at = None
        self._reengage_count = 0
        self._close_recover_attempts = 0
        self._reset_combat_scout()
        self._scouted_next_target = None
        self._mismatch_frames = 0
        self._attack_mismatch_frames = 0
        self.input_ctrl.click_client(x, y)
        self._verify_deadline = now + _VERIFY_TIMEOUT_SEC
        self.set_state(
            BotState.VERIFY_TARGET,
            reason="switch_closer" if is_switch else "target_clicked",
        )
        return f"click({x},{y}) [{det.label}]"

    def _expire_deferred_target(self, now: float) -> None:
        if (
            self._deferred_target is not None
            and (now - self._deferred_target.saved_at) >= _DEFERRED_TARGET_TTL_SEC
        ):
            self._deferred_target = None
            self._deferred_miss_frames = 0
        if (
            self._scouted_next_target is not None
            and (now - self._scouted_next_target.saved_at) >= _DEFERRED_TARGET_TTL_SEC
        ):
            self._scouted_next_target = None

    def _remember_deferred_target(
        self, detections: list[Detection], now: float
    ) -> None:
        self._expire_deferred_target(now)
        # Keep the first remembered Metin if multiple closer switches happen before a kill.
        if self._deferred_target is not None:
            return
        cur_det = self._find_current_target_det(
            detections, update_track=True, frame_size=self._last_frame_size
        )
        pt = (
            cur_det.click_point
            if cur_det is not None
            else (
                self._tracked_target_pt
                if self._tracked_target_pt is not None
                else (
                    self._pending_target.click_point
                    if self._pending_target is not None
                    else None
                )
            )
        )
        if pt is None:
            return
        label = (
            cur_det.label
            if cur_det is not None
            else (
                self._pending_target.label
                if self._pending_target is not None
                else str(self._active_target_meta.get("label", ""))
            )
        )
        level = (
            cur_det.level
            if cur_det is not None
            else (
                self._pending_target.level
                if self._pending_target is not None
                else self._active_target_meta.get("level")
            )
        )
        self._deferred_target = _DeferredTarget(
            click_point=(int(pt[0]), int(pt[1])),
            label=label,
            level=level,
            saved_at=now,
        )

    def _match_saved_target(
        self,
        saved: _DeferredTarget | None,
        detections: list[Detection],
    ) -> Detection | None:
        if saved is None:
            return None
        has_specific_label = self._has_specific_target_label(saved.label)
        accepted = [
            d for d in detections
            if d.accepted
            and (saved.level is None or d.level is None or saved.level == d.level)
            and (not has_specific_label or fuzzy_matches_metin(d.label, saved.label) >= _TARGET_IDENTITY_THRESHOLD)
        ]
        if not accepted:
            return None
        if saved.track_id is not None:
            tracked = next((det for det in accepted if det.track_id == saved.track_id), None)
            if tracked is not None:
                return tracked
        tx, ty = saved.click_point
        nearby = [
            d
            for d in accepted
            if math.hypot(d.click_point[0] - tx, d.click_point[1] - ty)
            <= saved.match_radius_px
        ]
        if not nearby:
            return None
        nearby.sort(
            key=lambda d: (
                0 if not (d.source == "glow" and d.rule_priority is None) else 1,
                0 if (saved.label and d.label == saved.label) else 1,
                0 if (saved.level is not None and d.level == saved.level) else 1,
                math.hypot(d.click_point[0] - tx, d.click_point[1] - ty),
            )
        )
        return nearby[0]

    def _find_deferred_target(
        self,
        detections: list[Detection],
        now: float,
    ) -> Detection | None:
        self._expire_deferred_target(now)
        return self._match_saved_target(self._deferred_target, detections)

    def _has_saved_route(self) -> bool:
        if self.config.patrol.route_pattern != "saved":
            return False
        has_fn = getattr(self.navigator, "has_saved_route", None)
        if callable(has_fn):
            res = has_fn()
            if isinstance(res, bool):
                return res
        return bool(
            getattr(self.navigator, "_waypoints", None)
            or getattr(self.navigator, "_saved_waypoints", None)
        )

    def _mark_route_detour(self) -> None:
        mark_fn = getattr(self.navigator, "mark_route_detour", None)
        if callable(mark_fn):
            mark_fn()

    def _is_within_click_range(self, point: tuple[int, int], frame_size: tuple[int, int]) -> bool:
        fw, fh = int(frame_size[0]), int(frame_size[1])
        click_radius = float(max(1, min(fw, fh))) * _APPROACH_CLICK_RADIUS_RATIO
        return math.hypot(point[0] - fw / 2.0, point[1] - fh / 2.0) <= click_radius

    def _should_walk_approach(self, det: Detection, frame_size: tuple[int, int]) -> bool:
        return self.config.farm_mode == "monster" and not self._is_within_click_range(
            det.click_point, frame_size
        )

    def _call_steer_toward(
        self, point: tuple[int, int], frame_size: tuple[int, int], now: float
    ) -> str:
        steer_fn = getattr(self.navigator, "steer_toward_screen_point", None)
        if callable(steer_fn):
            nav_step = steer_fn(point, frame_size, now)
            action = getattr(nav_step, "action", None)
            return action if isinstance(action, str) else "approach_walk"
        return "approach_walk"

    def _find_approach_target_det(
        self, detections: list[Detection], frame_size: tuple[int, int]
    ) -> Detection | None:
        eligible = [
            d
            for d in detections
            if (d.accepted or d.reject_reason == "awaiting_second_frame")
        ]
        if self._approach_target is not None and self._approach_target.source != "glow":
            eligible = [
                d for d in eligible if not (d.source == "glow" and d.rule_priority is None)
            ]
        if not eligible:
            return None

        fw, fh = int(frame_size[0]), int(frame_size[1])
        cx, cy = fw / 2.0, fh / 2.0
        target = self._approach_target
        last_pt = self._approach_last_pt

        if self.config.farm_mode == "monster":
            accepted = [d for d in eligible if d.accepted]
            if accepted:
                return min(
                    accepted,
                    key=lambda d: (
                        math.hypot(d.click_point[0] - cx, d.click_point[1] - cy),
                        d.rule_priority if d.rule_priority is not None else 9999,
                        -d.score,
                    ),
                )
            if target is not None and last_pt is not None:
                label = target.label
                has_specific = self._has_specific_target_label(label)
                compat = [
                    d
                    for d in eligible
                    if (
                        not has_specific
                        or fuzzy_matches_metin(d.label, label) >= _TARGET_IDENTITY_THRESHOLD
                    )
                    and math.hypot(d.click_point[0] - last_pt[0], d.click_point[1] - last_pt[1])
                    <= _APPROACH_TRACK_RADIUS_PX
                ]
                if compat:
                    return min(
                        compat,
                        key=lambda d: math.hypot(
                            d.click_point[0] - last_pt[0], d.click_point[1] - last_pt[1]
                        ),
                    )
            pending = [d for d in eligible if d.reject_reason == "awaiting_second_frame"]
            if pending:
                return min(
                    pending,
                    key=lambda d: math.hypot(d.click_point[0] - cx, d.click_point[1] - cy),
                )
            return None

        if target is None or last_pt is None:
            return None
        has_specific = self._has_specific_target_label(target.label)
        compat = [
            d
            for d in eligible
            if (target.level is None or d.level is None or d.level == target.level)
            and (
                not has_specific
                or fuzzy_matches_metin(d.label, target.label) >= _TARGET_IDENTITY_THRESHOLD
            )
            and math.hypot(d.click_point[0] - last_pt[0], d.click_point[1] - last_pt[1])
            <= _APPROACH_TRACK_RADIUS_PX
        ]
        if not compat:
            return None
        compat.sort(
            key=lambda d: (
                0 if d.accepted else 1,
                math.hypot(d.click_point[0] - last_pt[0], d.click_point[1] - last_pt[1]),
            )
        )
        return compat[0]

    def _start_approach_target(
        self,
        det: Detection,
        frame_size: tuple[int, int],
        now: float,
        *,
        from_verify_retry: bool = False,
    ) -> str:
        self._mark_route_detour()
        self._pending_target = None
        self._tracked_target_pt = None
        self._verify_deadline = None
        self.set_state(BotState.APPROACH_SELECT, reason="approach_distant_target")
        self._approach_target = det
        self._approach_started_at = now
        self._approach_last_seen_at = now
        self._approach_last_pt = (int(det.click_point[0]), int(det.click_point[1]))
        self._approach_from_verify_retry = from_verify_retry
        action = self._call_steer_toward(det.click_point, frame_size, now)
        return f"approach({int(det.click_point[0])},{int(det.click_point[1])}) [{det.label}]:{action}"

    def _perform_obstacle_escape(
        self,
        now: float,
        *,
        strafe: bool = True,
    ) -> str:
        attempt = self._approach_escape_count
        self._approach_escape_count += 1
        turn_dir = "left" if (attempt % 2 == 0) else "right"
        sidestep_key = "a" if turn_dir == "left" else "d"
        back_hold = 0.70 if (attempt % 2 == 0) else 0.90
        strafe_hold = (0.35 if (attempt % 2 == 0) else 0.45) if strafe else 0.0
        turn_hold = 0.90 if (attempt % 2 == 0) else 1.05
        run_hold = 0.65 if (attempt % 2 == 0) else 0.80
        self.input_ctrl.tap_key("s", hold_sec=back_hold)
        if strafe and strafe_hold > 0.0:
            self.input_ctrl.tap_key(sidestep_key, hold_sec=strafe_hold)
        self._turn_camera(turn_dir, turn_hold, now)
        self.input_ctrl.tap_key("w", hold_sec=run_hold)
        note_fn = getattr(self.navigator, "note_obstacle_escape", None)
        if callable(note_fn):
            try:
                note_fn(
                    now,
                    turn_dir,
                    back_hold + strafe_hold + turn_hold + run_hold,
                    2.0,
                )
            except TypeError:
                pass
        return turn_dir

    def _escape_blocked_walk_approach(self, hud: HudSnapshot, now: float) -> StepReport:
        self.stuck_count += 1
        if self._approach_last_pt is not None:
            self.add_blacklist(self._approach_last_pt, now)
        self._verify_approach_retried = False
        self.navigator.stop_movement()
        escape_dir = self._perform_obstacle_escape(now, strafe=True)
        self._mark_route_detour()
        self._quick_reset_sweep(steps_override=1, turn_dir=escape_dir)
        self.set_state(BotState.SEARCH_CAMERA, reason="approach_blocked")
        return self._report("approach_blocked_turn")

    def _resume_search_after_detour(
        self, now: float, *, prefix: str, reason: str
    ) -> StepReport:
        self.navigator.stop_movement()
        self._mark_route_detour()
        self._verify_approach_retried = False
        self._quick_reset_sweep()
        if self._has_saved_route():
            self.set_state(BotState.SEARCH_PATROL, reason=reason)
            return self._report(f"{prefix}:resume_route")
        self.set_state(BotState.SEARCH_CAMERA, reason=reason)
        return self._report(f"{prefix}:search")

    def _pick_next_or_deferred(
        self, detections: list[Detection], now: float, *, prefix: str
    ) -> str | None:
        if self.config.farm_mode == "monster":
            nxt = self._pick_top_accepted(detections, self._last_frame_size)
            if nxt is not None:
                self._deferred_target = None
                self._deferred_miss_frames = 0
                self._verify_approach_retried = False
                if self._should_walk_approach(nxt, self._last_frame_size):
                    approached = self._start_approach_target(nxt, self._last_frame_size, now)
                    return f"{prefix}:{approached}" if prefix else approached
                clicked = self._click_candidate(nxt, now)
                return f"{prefix}:{clicked}" if prefix else clicked
            return None
        scouted = self._match_saved_target(self._scouted_next_target, detections)
        if scouted is not None:
            self._verify_approach_retried = False
            clicked = self._click_candidate(scouted, now)
            return f"{prefix}:{clicked}" if prefix else clicked
        deferred = self._find_deferred_target(detections, now)
        if deferred is not None:
            self._deferred_target = None
            self._deferred_miss_frames = 0
            self._verify_approach_retried = False
            return f"deferred_target:{self._click_candidate(deferred, now)}"
        nxt = self._pick_top_accepted(detections)
        if nxt is not None:
            if self._deferred_target is not None:
                self._deferred_miss_frames += 1
                if self._deferred_miss_frames >= _DEFERRED_MAX_MISS_FRAMES:
                    self._deferred_target = None
                    self._deferred_miss_frames = 0
            self._verify_approach_retried = False
            clicked = self._click_candidate(nxt, now)
            return f"{prefix}:{clicked}" if prefix else clicked
        return None

    def _reset_combat_scout(self) -> None:
        self._scout_started_at = None
        self._last_scout_at = None
        self._scout_steps = 0
        self._next_target_spotted = False

    def _find_next_target_during_combat(
        self,
        detections: list[Detection],
        frame_size: tuple[int, int],
        *,
        pending: bool = False,
    ) -> Detection | None:
        # Ignore unlabeled glow (mobs, corpses, damage numbers, rubble) while scouting.
        accepted = [
            d
            for d in detections
            if (d.reject_reason == "awaiting_second_frame" if pending else d.accepted)
            and not (d.source == "glow" and d.rule_priority is None)
        ]
        if not accepted:
            return None
        fw, fh = int(frame_size[0]), int(frame_size[1])
        cx, cy = fw / 2.0, fh / 2.0
        min_dim = float(max(1, min(fw, fh)))
        lock_radius = min_dim * _CLOSE_LOCK_RADIUS_RATIO
        min_sep = min_dim * _NEXT_TARGET_MIN_SEP_RATIO
        current_det = self._find_current_target_det(detections, frame_size=frame_size)

        candidates: list[Detection] = []
        for det in accepted:
            if current_det is not None:
                if det is current_det:
                    continue
                if (
                    math.hypot(
                        det.click_point[0] - current_det.click_point[0],
                        det.click_point[1] - current_det.click_point[1],
                    )
                    < min_sep
                ):
                    continue
            elif math.hypot(det.click_point[0] - cx, det.click_point[1] - cy) <= lock_radius:
                continue
            candidates.append(det)

        if not candidates:
            return None
        if self.config.farm_mode == "monster":
            candidates.sort(
                key=lambda d: (
                    math.hypot(d.click_point[0] - cx, d.click_point[1] - cy),
                    d.rule_priority if d.rule_priority is not None else 9999,
                )
            )
        else:
            candidates.sort(
                key=lambda d: (
                    d.rule_priority if d.rule_priority is not None else 9999,
                    math.hypot(d.click_point[0] - cx, d.click_point[1] - cy),
                )
            )
        return candidates[0]

    @staticmethod
    def _is_point_close(point: tuple[int, int], frame_size: tuple[int, int]) -> bool:
        fw, fh = int(frame_size[0]), int(frame_size[1])
        cx, cy = fw / 2.0, fh / 2.0
        close_radius = float(max(1, min(fw, fh))) * _CLOSE_SWITCH_RADIUS_RATIO
        return math.hypot(point[0] - cx, point[1] - cy) <= close_radius

    def _is_scouted_next_det(self, det: Detection) -> bool:
        scouted = self._scouted_next_target
        if scouted is None:
            return False
        if scouted.track_id is not None and det.track_id == scouted.track_id:
            return True
        return (
            math.hypot(
                det.click_point[0] - scouted.click_point[0],
                det.click_point[1] - scouted.click_point[1],
            )
            <= scouted.match_radius_px
        )

    def _find_current_target_det(
        self,
        detections: list[Detection],
        *,
        update_track: bool = False,
        frame_size: tuple[int, int] | None = None,
        include_nearby_player: bool = False,
    ) -> Detection | None:
        tracked_pt = self._tracked_target_pt
        use_melee_anchor = self._ever_damaged and frame_size is not None
        if tracked_pt is None and not use_melee_anchor:
            return None
        pending = self._pending_target
        label = self._active_target_meta.get("label") or (pending.label if pending else "")
        level = self._active_target_meta.get("level")
        if level is None and pending is not None:
            level = pending.level
        has_specific_label = self._has_specific_target_label(label)
        accepted = [
            d for d in detections
            if (d.accepted or (include_nearby_player and d.reject_reason == "nearby_player"))
            and not (d.source == "glow" and d.rule_priority is None)
            and not self._is_scouted_next_det(d)
            and (level is None or d.level is None or d.level == level)
            and (
                not has_specific_label
                or fuzzy_matches_metin(d.label, label) >= _TARGET_IDENTITY_THRESHOLD
            )
        ]
        if not accepted:
            return None
        if use_melee_anchor and frame_size is not None:
            fw, fh = int(frame_size[0]), int(frame_size[1])
            cx, cy = fw / 2.0, fh / 2.0
            lock_radius = float(max(1, min(fw, fh))) * _CLOSE_LOCK_RADIUS_RATIO
            close_accepted = [
                d
                for d in accepted
                if math.hypot(d.click_point[0] - cx, d.click_point[1] - cy) <= lock_radius
            ]
            if not close_accepted:
                return None
            anchor_x, anchor_y = (
                tracked_pt
                if (
                    tracked_pt is not None
                    and math.hypot(tracked_pt[0] - cx, tracked_pt[1] - cy) <= lock_radius
                )
                else (cx, cy)
            )
            best = min(
                close_accepted,
                key=lambda d: math.hypot(d.click_point[0] - anchor_x, d.click_point[1] - anchor_y),
            )
            if update_track:
                self._tracked_target_pt = best.click_point
            return best
        assert tracked_pt is not None
        tx, ty = tracked_pt
        best = min(
            accepted,
            key=lambda d: math.hypot(d.click_point[0] - tx, d.click_point[1] - ty),
        )
        if math.hypot(best.click_point[0] - tx, best.click_point[1] - ty) <= _TRACK_MATCH_RADIUS_PX:
            if update_track:
                self._tracked_target_pt = best.click_point
            return best
        return None

    def _reclick_target(self, det: Detection) -> None:
        self.input_ctrl.click_client(*det.click_point)
        self._pending_target = det
        self._tracked_target_pt = det.click_point

    def _mark_ever_damaged(
        self, cur_det: Detection | None, frame_size: tuple[int, int]
    ) -> None:
        self._ever_damaged = True
        if self._tracked_target_pt is None or not self._is_point_close(
            self._tracked_target_pt, frame_size
        ):
            self._tracked_target_pt = (
                cur_det.click_point
                if (
                    cur_det is not None
                    and not self._is_scouted_next_det(cur_det)
                    and self._is_point_close(cur_det.click_point, frame_size)
                )
                else (frame_size[0] // 2, frame_size[1] // 2)
            )

    def _check_contested_stone(
        self, hud: HudSnapshot, detections: list[Detection], frame_size: tuple[int, int], now: float
    ) -> StepReport | None:
        if self._contest_check is None and (
            now < self._next_contest_check_at
            or not any(det.reject_reason == "nearby_player" for det in detections)
        ):
            return None
        det = self._find_current_target_det(
            detections, frame_size=frame_size, include_nearby_player=True
        )
        nearby = det is not None and det.reject_reason == "nearby_player"
        _, label = parse_target_header(hud.target_raw_name)
        active_label = self._active_target_meta.get("label", "")
        hp = hud.target_hp_pct if (
            hud.target_present and label and active_label
            and fuzzy_matches_metin(label, active_label) >= _TARGET_IDENTITY_THRESHOLD
        ) else None
        if self._contest_check is None:
            if not nearby or hp is None or getattr(self.combat, "is_buff_sequence_active", False):
                return None
            self.navigator.stop_movement()
            self.combat.sync_attack_hold(False)
            # A short backstep interrupts click-to-attack while keeping the selected HUD visible.
            self.input_ctrl.tap_key("s", hold_sec=0.12)
            self._contest_check = (now, None)
            return self._report("check_contested_stone")

        started, baseline = self._contest_check
        if nearby and hp is not None:
            if now - started < _CONTEST_SETTLE_SEC:
                return self._report("check_contested_stone")
            if baseline is not None and baseline - hp >= 1.5 and det is not None:
                self.add_blacklist(det.click_point, now)
                self._deselect(frame_size, hud=hud)
                self._clear_attack_state()
                return self._resume_search_after_detour(
                    now, prefix="contested_stone", reason="contested_stone"
                )
            if now - started < _CONTEST_CHECK_SEC:
                if baseline is None:
                    self._contest_check = (started, hp)
                return self._report("check_contested_stone")

        self._contest_check = None
        self._next_contest_check_at = now + _CONTEST_RECHECK_SEC
        if hp is not None and det is not None:
            self._reclick_target(det)
            self.combat.sync_attack_hold(True)
            self._last_hp_drop_ts = now
            return self._report("resume_stone_attack")
        return None

    def _hold_visible_target(
        self,
        det: Detection | None,
        now: float,
        frame_size: tuple[int, int] | None = None,
    ) -> str | None:
        last_seen = self._last_target_seen_ts
        if (
            det is None or self._last_target_hp == 0.0 or last_seen is None
            or (now - last_seen) >= self.config.combat.stuck_sec
        ):
            return None
        eff_fs = frame_size if frame_size is not None else self._last_frame_size
        if self._is_scouted_next_det(det) or (
            self._ever_damaged
            and eff_fs is not None
            and not self._is_point_close(det.click_point, eff_fs)
        ):
            return "target_flicker_wait"
        last_attempt = self._last_reengage_at if self._last_reengage_at is not None else last_seen
        if (now - max(last_seen, last_attempt)) >= _REENGAGE_INTERVAL_SEC:
            self._reclick_target(det)
            self._last_reengage_at = now
            return "target_flicker_reengage"
        return "target_flicker_wait"

    def _escape_blocked_approach(
        self, hud: HudSnapshot, frame_size: tuple[int, int], now: float
    ) -> StepReport:
        self.stuck_count += 1
        if self._tracked_target_pt is not None:
            self.add_blacklist(self._tracked_target_pt, now)
        self.combat.sync_attack_hold(False)
        self._deselect(frame_size, hud=hud)
        self.navigator.stop_movement()
        escape_dir = self._perform_obstacle_escape(now, strafe=True)
        self._clear_attack_state()
        self._verify_approach_retried = False
        self._verify_deadline = None
        self._mark_route_detour()
        self._quick_reset_sweep(steps_override=1, turn_dir=escape_dir)
        self.set_state(BotState.SEARCH_CAMERA, reason="approach_blocked")
        return self._report("approach_blocked_turn")

    def _find_closer_target(
        self,
        detections: list[Detection],
        frame_size: tuple[int, int],
        now: float,
    ) -> Detection | None:
        accepted = [d for d in detections if d.accepted]
        if not accepted:
            return None

        fw, fh = int(frame_size[0]), int(frame_size[1])
        cx, cy = fw / 2.0, fh / 2.0
        min_dim = float(max(1, min(fw, fh)))
        close_radius = min_dim * _CLOSE_SWITCH_RADIUS_RATIO
        switch_margin = min_dim * _CLOSE_SWITCH_MARGIN_RATIO
        solo_sep = min_dim * _CLOSE_SWITCH_SOLO_SEP_RATIO

        def _center_dist(det: Detection) -> float:
            return math.hypot(det.click_point[0] - cx, det.click_point[1] - cy)

        tracked_pt = self._tracked_target_pt
        current_det = self._find_current_target_det(detections, frame_size=frame_size)

        # Never abandon a stone that is already right next to the character.
        lock_radius = min_dim * _CLOSE_LOCK_RADIUS_RATIO
        if current_det is not None and _center_dist(current_det) <= lock_radius:
            return None
        if (
            current_det is None
            and tracked_pt is not None
            and math.hypot(tracked_pt[0] - cx, tracked_pt[1] - cy) <= lock_radius
        ):
            return None

        if (
            self._last_switch_ts is not None
            and (now - self._last_switch_ts) < _CLOSE_SWITCH_COOLDOWN_SEC
        ):
            return None

        near_candidates = sorted(
            (
                d
                for d in accepted
                if (self.config.farm_mode == "monster" or self._is_point_close(d.click_point, frame_size))
                and not (d.source == "glow" and d.rule_priority is None)
                and d is not current_det
            ),
            key=_center_dist,
        )
        if not near_candidates:
            return None

        best = near_candidates[0]
        best_dist = _center_dist(best)
        if best_dist > close_radius:
            return None

        if current_det is not None:
            if (_center_dist(current_det) - best_dist) < switch_margin:
                return None
            return best

        if tracked_pt is None:
            return None
        sep = math.hypot(
            best.click_point[0] - tracked_pt[0],
            best.click_point[1] - tracked_pt[1],
        )
        if sep >= solo_sep and math.hypot(tracked_pt[0] - cx, tracked_pt[1] - cy) - best_dist >= switch_margin:
            return best
        return None

    def _switch_to_closer_target(
        self, hud: HudSnapshot, detections: list[Detection], frame_size: tuple[int, int], now: float
    ) -> StepReport | None:
        closer = self._find_closer_target(detections, frame_size, now)
        if closer is None:
            return None
        self._remember_deferred_target(detections, now)
        self.combat.sync_attack_hold(False)
        return self._report(
            f"switch_closer:{self._click_candidate(closer, now, is_switch=True, prev_hud=hud)}"
        )

    def _call_step_patrol(
        self,
        coords: tuple[int, int] | None,
        now: float,
        motion_score: float | None,
    ) -> Any:
        if motion_score is None:
            return self.navigator.step_patrol(coords, now)
        try:
            return self.navigator.step_patrol(coords, now, motion_score=motion_score)
        except TypeError:
            return self.navigator.step_patrol(coords, now)

    def _clear_attack_state(self) -> None:
        self._active_target_meta = {}
        self._pending_target = None
        self._tracked_target_pt = None
        self._last_switch_ts = None
        self._switch_prev_sig = None
        self._switch_grace_until = 0.0
        self._last_target_hp = None
        self._last_target_seen_ts = None
        self._target_missing_frames = 0
        self._best_hp = None
        self._damage_confirmed = False
        self._ever_damaged = False
        self._ocr_best_hp = None
        self._pending_ocr_drop_val = None
        self._pending_ocr_drop_count = 0
        self._reclick_after_buff = False
        self._last_reengage_at = None
        self._reengage_count = 0
        self._close_recover_attempts = 0
        self._reset_combat_scout()
        self._attack_start_ts = None
        self._last_hp_drop_ts = None
        self._attack_mismatch_frames = 0

    def _best_observed_hp(self) -> float | None:
        vals = [
            v
            for v in (self._best_hp, self._ocr_best_hp, self._last_target_hp)
            if v is not None
        ]
        return min(vals) if vals else None

    def _timeout_verify(
        self,
        now: float,
        *,
        hud: HudSnapshot | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> str:
        if hud is not None and hud.target_present and frame_size is not None:
            self._deselect(frame_size, hud=hud)
        if self._pending_target is not None:
            self.add_blacklist(self._pending_target.click_point, now)
        self._pending_target = None
        self._tracked_target_pt = None
        self._last_switch_ts = None
        self._switch_prev_sig = None
        self._switch_grace_until = 0.0
        self._last_reengage_at = None
        self._reengage_count = 0
        self._close_recover_attempts = 0
        self._verify_approach_retried = False
        self._verify_deadline = None
        self._mismatch_frames = 0
        self._quick_reset_sweep()
        self.set_state(BotState.SEARCH_CAMERA, reason="verify_timeout")
        return "verify_timeout"

    def _verify_target(
        self, hud: HudSnapshot, frame_size: tuple[int, int], now: float
    ) -> str:
        if hud.target_present:
            if (
                now < self._switch_grace_until
                and self._switch_prev_sig == (
                    (hud.target_raw_name or "").strip(), hud.target_hp_pct
                )
            ):
                return "wait_target_switch"
            level, parsed_name = parse_target_header(hud.target_raw_name)
            eval_name = (parsed_name or hud.target_raw_name or "").strip()
            threshold = (
                _VERIFY_OCR_PLATE_FUZZY_THRESHOLD
                if (
                    self._pending_target is not None
                    and self._pending_target.source == "ocr_plate"
                )
                else _VERIFY_FUZZY_THRESHOLD
            )
            pending = self._pending_target
            matches_candidate = pending is None or (
                (pending.level is None or level is None or pending.level == level)
                and (
                    not self._has_specific_target_label(pending.label)
                    or fuzzy_matches_metin(eval_name, pending.label) >= _TARGET_IDENTITY_THRESHOLD
                )
            )
            if matches_candidate and self._matches_target_rules(eval_name, level, threshold=threshold):
                self._mismatch_frames = 0
                self._attack_mismatch_frames = 0
                self._attack_start_ts = now
                self._last_hp_drop_ts = now
                self._last_target_seen_ts = now
                self._target_missing_frames = 0
                self._last_target_hp = hud.target_hp_pct
                self._best_hp = hud.target_hp_pct
                self._damage_confirmed = False
                self._ever_damaged = False
                self._ocr_best_hp = _parse_ocr_target_hp_pct(hud.target_raw_name)
                self._pending_ocr_drop_val = None
                self._pending_ocr_drop_count = 0
                self._reclick_after_buff = False
                self._last_reengage_at = None
                self._reengage_count = 0
                self._close_recover_attempts = 0
                self._stuck_retries = 0
                self._verify_approach_retried = False
                meta = _detection_meta(self._pending_target, hud.coords)
                if eval_name:
                    meta["label"] = eval_name
                if level is not None:
                    meta["level"] = level
                self._active_target_meta = meta
                if pending is not None and not self._is_point_close(pending.click_point, frame_size):
                    self.navigator.approach_is_blocked(hud.coords, None, now)
                self.set_state(BotState.ATTACKING, reason="approaching_no_damage")
                self.combat.sync_attack_hold(True)
                return f"verify_ok:{eval_name}"

            # Empty/garbled OCR flicker must never trigger an accidental Esc press
            # (in Alfa2, Esc without a real target opens the System Menu).
            if not self._has_readable_name(eval_name):
                self._mismatch_frames = 0
                if self._verify_deadline is not None and now >= self._verify_deadline:
                    return self._timeout_verify(now, hud=hud, frame_size=frame_size)
                return "wait_target_name"

            self._mismatch_frames += 1
            needed_confirm = (
                _GLOW_MISMATCH_CONFIRM_FRAMES
                if (
                    self._pending_target is not None
                    and self._pending_target.source == "glow"
                )
                else _MISMATCH_CONFIRM_FRAMES
            )
            if self._mismatch_frames < needed_confirm:
                if self._verify_deadline is not None and now >= self._verify_deadline:
                    return self._timeout_verify(now, hud=hud, frame_size=frame_size)
                return "confirm_mismatch"

            self._mismatch_frames = 0
            self.combat.sync_attack_hold(False)
            action = self._deselect(frame_size, hud=hud)
            if self._pending_target is not None:
                self.add_blacklist(self._pending_target.click_point, now)
            self._pending_target = None
            self._tracked_target_pt = None
            self._last_switch_ts = None
            self._switch_prev_sig = None
            self._switch_grace_until = 0.0
            self._last_reengage_at = None
            self._reengage_count = 0
            self._close_recover_attempts = 0
            self._verify_approach_retried = False
            self._verify_deadline = None
            self._quick_reset_sweep()
            self.set_state(BotState.SEARCH_CAMERA, reason="target_mismatch")
            return action

        self._mismatch_frames = 0
        if self._verify_deadline is not None and now >= self._verify_deadline:
            return self._timeout_verify(now, hud=hud, frame_size=frame_size)

        return "wait_target_bar"

    def _start_camera_sweep(self, now: float, *, prefix: str) -> str:
        self.set_state(BotState.SEARCH_CAMERA, reason=prefix)
        self._last_candidate_wait = None
        nav_step = self.navigator.step_camera_sweep(now)
        if nav_step.phase == "patrol":
            self.set_state(BotState.SEARCH_PATROL, reason="sweep_complete")
        return f"{prefix}:{nav_step.action}"

    def _quick_reset_sweep(
        self,
        *,
        steps_override: int | None = None,
        turn_dir: str | None = None,
    ) -> None:
        reset_fn = getattr(self.navigator, "reset_sweep", None)
        if not callable(reset_fn):
            return
        if steps_override is not None or turn_dir is not None:
            try:
                reset_fn(quick=True, steps_override=steps_override, turn_dir=turn_dir)
                return
            except TypeError:
                pass
        try:
            reset_fn(quick=True)
        except TypeError:
            reset_fn()

    def step(
        self,
        hud: HudSnapshot,
        detections: list[Detection],
        frame_size: tuple[int, int],
        now: float,
        frozen: bool = False,
        motion_score: float | None = None,
    ) -> StepReport:
        now = float(now)
        self._last_now = now
        self._last_frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.blacklist_points(now)
        self._expire_deferred_target(now)

        # Observational test / dry-run mode: never emit any input.
        if self.dry_run or self.state == BotState.TEST_MODE:
            safety_reason = self._check_safety_reason(hud, now, frozen)
            self.set_state(BotState.TEST_MODE, reason=safety_reason or "test_mode")
            top = self._pick_top_accepted(detections)
            if top is not None:
                x, y = int(top.click_point[0]), int(top.click_point[1])
                planned = f"click({x},{y}) [{top.label}]"
            elif hud.target_present:
                planned = "attacking_monitor"
            else:
                planned = "sweep_camera"
            return self._report(planned_action=planned, reason_override=safety_reason)

        # Stopped / paused / idle states emit zero input calls.
        if self.state in (BotState.EMERGENCY_STOP, BotState.PAUSED_SAFETY, BotState.IDLE):
            return self._report(planned_action="none")

        # Safety gates run before any active state transition or input.
        safety_reason = self._check_safety_reason(hud, now, frozen)
        if safety_reason is not None:
            self.safety_pauses += 1
            self.set_state(BotState.PAUSED_SAFETY, reason=safety_reason)
            return self._report(planned_action="pause_safety")

        panel = dismissible_panel(hud.modal_text)
        if panel is not None:
            self.navigator.stop_movement()
            self.combat.sync_attack_hold(False)
            if self._last_hp_drop_ts is not None:
                self._last_hp_drop_ts = now
            if self.state == BotState.VERIFY_TARGET:
                self._verify_deadline = now + _VERIFY_TIMEOUT_SEC
            if self._closing_panel != panel:
                self.input_ctrl.tap_key("esc")
                self._closing_panel = panel
                return self._report(f"close_{panel}")
            return self._report(f"wait_{panel}_closed")
        self._closing_panel = None

        if self.state == BotState.ATTACKING:
            contest = self._check_contested_stone(hud, detections, frame_size, now)
            if contest is not None:
                return contest

        # Drain any queued non-blocking post-kill loot pulses on active states.
        tick_loot_fn = getattr(self.combat, "tick_loot", None)
        if callable(tick_loot_fn):
            tick_loot_fn(now, dry_run=self.dry_run)

        tick_cape_fn = getattr(self.combat, "tick_cape", None)
        if callable(tick_cape_fn):
            tick_cape_fn(now, dry_run=self.dry_run)

        if self.state == BotState.SEARCH_CAMERA:
            buff_was_active = bool(getattr(self.combat, "is_buff_sequence_active", False))
            combat_actions = self.combat.tick(hud, in_combat=False, now=now)
            if getattr(self.combat, "pot_depletion_alert", False):
                self.safety_pauses += 1
                self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                return self._report("pause_safety")
            if bool(getattr(self.combat, "is_buff_sequence_active", False)) or (
                buff_was_active and not combat_actions
            ):
                if hasattr(self.navigator, "stop_movement"):
                    self.navigator.stop_movement()
                return self._report("buff_seq:" + (",".join(combat_actions) if combat_actions else "wait"))
            picked = self._pick_next_or_deferred(detections, now, prefix="")
            if picked is not None:
                return self._report(picked)
            if self._wait_for_candidate(detections, now):
                return self._report("confirm_candidate")
            nav_step = self.navigator.step_camera_sweep(now)
            if nav_step.action != "settle":
                self._last_candidate_wait = None
            if nav_step.phase == "patrol":
                self.set_state(BotState.SEARCH_PATROL, reason="sweep_complete")
            return self._report(nav_step.action)

        if self.state == BotState.SEARCH_PATROL:
            buff_was_active = bool(getattr(self.combat, "is_buff_sequence_active", False))
            combat_actions = self.combat.tick(hud, in_combat=False, now=now)
            if getattr(self.combat, "pot_depletion_alert", False):
                self.safety_pauses += 1
                self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                return self._report("pause_safety")
            if bool(getattr(self.combat, "is_buff_sequence_active", False)) or (
                buff_was_active and not combat_actions
            ):
                if hasattr(self.navigator, "stop_movement"):
                    self.navigator.stop_movement()
                return self._report("buff_seq:" + (",".join(combat_actions) if combat_actions else "wait"))
            picked = self._pick_next_or_deferred(detections, now, prefix="")
            if picked is not None:
                return self._report(picked)
            if self._wait_for_candidate(detections, now):
                return self._report("confirm_candidate")
            nav_step = self._call_step_patrol(hud.coords, now, motion_score)
            if nav_step.stuck:
                self.stuck_count += 1
                escape_dir = getattr(self.navigator, "last_escape_dir", None)
                self._quick_reset_sweep(steps_override=1, turn_dir=escape_dir)
                self.set_state(BotState.SEARCH_CAMERA, reason="patrol_blocked")
            return self._report(nav_step.action)

        if self.state == BotState.APPROACH_SELECT:
            if self._approach_target is None:
                if hud.target_present:
                    return self._report(self._verify_target(hud, frame_size, now))
                if self._verify_deadline is None:
                    self._verify_deadline = now + _VERIFY_TIMEOUT_SEC
                self.set_state(BotState.VERIFY_TARGET, reason="await_target")
                return self._report("await_target")

            buff_was_active = bool(getattr(self.combat, "is_buff_sequence_active", False))
            combat_actions = self.combat.tick(hud, in_combat=False, now=now)
            if getattr(self.combat, "pot_depletion_alert", False):
                self.safety_pauses += 1
                self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                return self._report("pause_safety")
            if bool(getattr(self.combat, "is_buff_sequence_active", False)) or (
                buff_was_active and not combat_actions
            ):
                if hasattr(self.navigator, "stop_movement"):
                    self.navigator.stop_movement()
                return self._report("buff_seq:" + (",".join(combat_actions) if combat_actions else "wait"))

            if hud.target_present:
                self.navigator.stop_movement()
                self._pending_target = self._approach_target
                self._tracked_target_pt = self._approach_last_pt
                self._verify_deadline = now + _VERIFY_TIMEOUT_SEC
                self.set_state(BotState.VERIFY_TARGET, reason="await_target")
                return self._report(self._verify_target(hud, frame_size, now))

            best = self._pick_top_accepted(detections, frame_size)
            if best is not None and self._is_within_click_range(best.click_point, frame_size):
                return self._report(f"approach_select:{self._click_candidate(best, now)}")

            started = self._approach_started_at if self._approach_started_at is not None else now
            target_det = self._find_approach_target_det(detections, frame_size)
            if target_det is not None:
                self._approach_target = target_det
                self._approach_last_seen_at = now
                self._approach_last_pt = (int(target_det.click_point[0]), int(target_det.click_point[1]))
                if self._is_within_click_range(target_det.click_point, frame_size):
                    if target_det.accepted:
                        return self._report(f"approach_select:{self._click_candidate(target_det, now)}")
                    self.navigator.stop_movement()
                    return self._report("approach_confirm_close")
                if (now - started) >= _APPROACH_MAX_SEC:
                    if self._approach_last_pt is not None:
                        self.add_blacklist(self._approach_last_pt, now)
                    return self._resume_search_after_detour(
                        now, prefix="approach_timeout", reason="approach_timeout"
                    )
                if self.navigator.approach_is_blocked(hud.coords, motion_score, now) is True:
                    return self._escape_blocked_walk_approach(hud, now)
                action = self._call_steer_toward(target_det.click_point, frame_size, now)
                return self._report(f"approach:{action}")

            last_seen = self._approach_last_seen_at if self._approach_last_seen_at is not None else started
            if (now - last_seen) < _APPROACH_LOST_GRACE_SEC and (now - started) < _APPROACH_MAX_SEC:
                if self.navigator.approach_is_blocked(hud.coords, motion_score, now) is True:
                    return self._escape_blocked_walk_approach(hud, now)
                self._call_steer_toward((frame_size[0] // 2, frame_size[1] // 2), frame_size, now)
                return self._report("approach_walk_grace")

            if (now - started) >= _APPROACH_MAX_SEC and self._approach_last_pt is not None:
                self.add_blacklist(self._approach_last_pt, now)
            return self._resume_search_after_detour(
                now, prefix="approach_lost", reason="approach_lost"
            )

        if self.state == BotState.VERIFY_TARGET:
            tick_pot_fn = getattr(self.combat, "tick_potions", None)
            if callable(tick_pot_fn):
                tick_pot_fn(hud, now, dry_run=self.dry_run)
                if getattr(self.combat, "pot_depletion_alert", False):
                    self.safety_pauses += 1
                    self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                    return self._report("pause_safety")
            tick_buff_fn = getattr(self.combat, "tick_pending_buff", None)
            if callable(tick_buff_fn):
                tick_buff_fn(now, dry_run=self.dry_run)
            if not hud.target_present and not getattr(self.combat, "is_buff_sequence_active", False):
                fresh = self._find_current_target_det(
                    detections, update_track=True, frame_size=frame_size
                )
                point = fresh.click_point if fresh is not None else self._tracked_target_pt
                if point is not None and not self._is_point_close(point, frame_size):
                    switched = self._switch_to_closer_target(hud, detections, frame_size, now)
                    if switched is not None:
                        return switched
                    if self.navigator.approach_is_blocked(
                        hud.coords, motion_score, now, clicked_target=True
                    ) is True:
                        return self._escape_blocked_approach(hud, frame_size, now)
                if fresh is not None and not self._is_point_close(fresh.click_point, frame_size):
                    if (
                        self._verify_deadline is not None
                        and now < self._verify_deadline + self.config.patrol.patrol_stuck_sec
                    ):
                        return self._report("wait_target_bar")
                    if (
                        self._verify_deadline is not None
                        and not self._is_within_click_range(fresh.click_point, frame_size)
                        and not self._verify_approach_retried
                    ):
                        self._verify_approach_retried = True
                        return self._report(
                            self._start_approach_target(fresh, frame_size, now, from_verify_retry=True)
                        )
            return self._report(self._verify_target(hud, frame_size, now))

        if self.state == BotState.ATTACKING:
            cur_det = self._find_current_target_det(
                detections, update_track=True, frame_size=frame_size
            )
            if not hud.target_present:
                if (
                    not self._ever_damaged and self._tracked_target_pt is not None
                    and not self._is_point_close(self._tracked_target_pt, frame_size)
                    and not getattr(self.combat, "is_buff_sequence_active", False)
                ):
                    switched = self._switch_to_closer_target(hud, detections, frame_size, now)
                    if switched is not None:
                        return switched
                    if self.navigator.approach_is_blocked(
                        hud.coords, motion_score, now, clicked_target=True
                    ):
                        return self._escape_blocked_approach(hud, frame_size, now)
                last_bar_hp = self._last_target_hp
                last_seen = self._last_target_seen_ts
                pending_action = self._hold_visible_target(cur_det, now, frame_size=frame_size)
                if pending_action is not None:
                    return self._report(pending_action)
                if (
                    (last_bar_hp is None or last_bar_hp > _FAST_KILL_HP_THRESHOLD_PCT)
                    and last_seen is not None
                    and (now - last_seen) < _TARGET_HUD_FLICKER_WINDOW_SEC
                    and self._target_missing_frames < 1
                ):
                    self._target_missing_frames += 1
                    return self._report("target_flicker_wait")

                self.combat.sync_attack_hold(False)
                target_meta = dict(self._active_target_meta)
                best_hp = self._best_observed_hp()
                recent_damage = (
                    self._ever_damaged
                    and self._last_hp_drop_ts is not None
                    and (now - self._last_hp_drop_ts) <= _FAST_KILL_RECENT_DAMAGE_SEC
                )
                is_kill = (cur_det is None or last_bar_hp == 0.0) and best_hp is not None and (
                    best_hp <= _KILL_HP_THRESHOLD_PCT
                    or (recent_damage and best_hp <= _FAST_KILL_HP_THRESHOLD_PCT)
                )
                self._clear_attack_state()

                if is_kill:
                    self.kills += 1
                    self._approach_escape_count = 0
                    self._consecutive_losses = 0
                    self.combat.on_kill(now)
                    post_delay = float(self.config.combat.loot_post_kill_delay_sec)
                    self._loot_until = now + post_delay
                    self.set_state(BotState.LOOTING, reason="kill")
                    event = {"outcome": "kill", "verified": True, "target": target_meta}
                    return self._report("kill_loot", outcome_event=event)

                self.target_losses += 1
                self._consecutive_losses += 1
                event = {"outcome": "target_loss", "verified": True, "target": target_meta}
                if self._consecutive_losses >= int(self.config.safety.max_consecutive_losses):
                    self.safety_pauses += 1
                    self.set_state(BotState.PAUSED_SAFETY, reason="anomaly_losses")
                    return self._report("pause_safety", outcome_event=event)
                self.set_state(BotState.RECOVER_TARGET_LOST, reason="target_lost")
                return self._report("target_lost", outcome_event=event)

            # Mid-fight target identity re-validation catches wrong clicks or mob hijacks.
            raw_name = (hud.target_raw_name or "").strip()
            if raw_name:
                level, parsed_name = parse_target_header(raw_name)
                eval_name = (parsed_name or raw_name).strip()
                if self._has_readable_name(eval_name):
                    active_label = self._active_target_meta.get("label", "")
                    active_level = self._active_target_meta.get("level")
                    name_matches_active = bool(
                        active_label
                        and fuzzy_matches_metin(eval_name, active_label) >= _TARGET_IDENTITY_THRESHOLD
                    )
                    ignore_level_typo = (
                        self.config.farm_mode == "metin"
                        and self._has_specific_target_label(active_label)
                        and name_matches_active
                    )
                    rule_level = (
                        active_level
                        if (ignore_level_typo and active_level is not None)
                        else (level if level is not None else active_level)
                    )
                    if self._matches_target_rules(
                        eval_name,
                        rule_level,
                        threshold=_VERIFY_OCR_PLATE_FUZZY_THRESHOLD,
                    ) and (
                        not active_label or name_matches_active
                    ) and (
                        ignore_level_typo
                        or level is None
                        or active_level is None
                        or level == active_level
                    ):
                        self._attack_mismatch_frames = 0
                    else:
                        self._attack_mismatch_frames += 1
                        if self._attack_mismatch_frames < _ATTACK_MISMATCH_CONFIRM_FRAMES:
                            return self._report("confirm_attack_target")
                        pending_action = self._hold_visible_target(
                            cur_det, now, frame_size=frame_size
                        )
                        if pending_action is not None:
                            return self._report(pending_action)
                        target_meta = dict(self._active_target_meta)
                        self.combat.sync_attack_hold(False)
                        self._deselect(frame_size, hud=hud)
                        self._clear_attack_state()
                        self.target_losses += 1
                        self._consecutive_losses += 1
                        event = {
                            "outcome": "target_loss",
                            "verified": True,
                            "target": target_meta,
                        }
                        if self._consecutive_losses >= int(
                            self.config.safety.max_consecutive_losses
                        ):
                            self.safety_pauses += 1
                            self.set_state(BotState.PAUSED_SAFETY, reason="anomaly_losses")
                            return self._report("pause_safety", outcome_event=event)
                        self.set_state(
                            BotState.RECOVER_TARGET_LOST,
                            reason="attack_target_mismatch",
                        )
                        return self._report("attack_target_mismatch", outcome_event=event)

            self._target_missing_frames = 0
            self._last_target_seen_ts = now

            cur_hp = hud.target_hp_pct
            if cur_hp is not None:
                self._last_target_hp = cur_hp
                if self._best_hp is None:
                    self._best_hp = cur_hp
                elif not self._damage_confirmed and cur_hp > (self._best_hp + 2.0):
                    self._best_hp = cur_hp
                elif cur_hp <= (self._best_hp - _MIN_HP_DROP_PCT):
                    self._best_hp = cur_hp
                    self._last_hp_drop_ts = now
                    self._damage_confirmed = True
                    self._mark_ever_damaged(cur_det, frame_size)
                    self._last_reengage_at = None
                    self._reengage_count = 0
                    self._close_recover_attempts = 0

            ocr_hp = _parse_ocr_target_hp_pct(hud.target_raw_name)
            if ocr_hp is not None:
                if self._ocr_best_hp is None:
                    self._ocr_best_hp = ocr_hp
                    self._pending_ocr_drop_val = None
                    self._pending_ocr_drop_count = 0
                elif ocr_hp >= (self._ocr_best_hp - 0.1):
                    self._pending_ocr_drop_val = None
                    self._pending_ocr_drop_count = 0
                    if not self._damage_confirmed and ocr_hp > (self._ocr_best_hp + 2.0):
                        self._ocr_best_hp = ocr_hp
                elif (self._ocr_best_hp - ocr_hp) <= 25.0:
                    self._ocr_best_hp = ocr_hp
                    self._pending_ocr_drop_val = None
                    self._pending_ocr_drop_count = 0
                    self._last_hp_drop_ts = now
                    self._damage_confirmed = True
                    self._mark_ever_damaged(cur_det, frame_size)
                    self._last_reengage_at = None
                    self._reengage_count = 0
                    self._close_recover_attempts = 0
                else:
                    bar_corroborates = cur_hp is not None and cur_hp <= (ocr_hp + 10.0)
                    if (
                        self._pending_ocr_drop_val is not None
                        and abs(ocr_hp - self._pending_ocr_drop_val) <= 10.0
                    ):
                        self._pending_ocr_drop_count += 1
                    else:
                        self._pending_ocr_drop_val = ocr_hp
                        self._pending_ocr_drop_count = 1
                    if bar_corroborates or self._pending_ocr_drop_count >= 2:
                        self._ocr_best_hp = ocr_hp
                        self._pending_ocr_drop_val = None
                        self._pending_ocr_drop_count = 0
                        self._last_hp_drop_ts = now
                        self._damage_confirmed = True
                        self._mark_ever_damaged(cur_det, frame_size)
                        self._last_reengage_at = None
                        self._reengage_count = 0
                        self._close_recover_attempts = 0

            buff_was_active = bool(getattr(self.combat, "is_buff_sequence_active", False))
            try:
                actions = self.combat.tick(
                    hud, in_combat=True, now=now, in_melee=self._damage_confirmed
                )
            except TypeError:
                actions = self.combat.tick(hud, in_combat=True, now=now)
            if getattr(self.combat, "pot_depletion_alert", False):
                self.safety_pauses += 1
                self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                return self._report("pause_safety")
            buff_now_active = bool(getattr(self.combat, "is_buff_sequence_active", False))
            if buff_now_active:
                self.combat.sync_attack_hold(False)
                self._reclick_after_buff = True
                self.reason = "buff_paused_attack"
                return self._report("buff_seq:" + (",".join(actions) if actions else "wait"))
            can_reclick = (
                cur_det is not None
                and not self._is_scouted_next_det(cur_det)
                and (
                    not self._ever_damaged
                    or self._is_point_close(cur_det.click_point, frame_size)
                )
            )
            resuming_after_buff = buff_was_active or self._reclick_after_buff
            if resuming_after_buff:
                self.navigator.stop_movement()
                self._reclick_after_buff = False
                self._last_hp_drop_ts = now
                if can_reclick and (
                    self.config.combat.attack_mode == "click_only"
                    or (
                        self.config.combat.attack_mode == "click_then_space_hold"
                        and not self._damage_confirmed
                    )
                ):
                    self._reclick_target(cur_det)
                    actions.append("reclick_after_buff")
                self.combat.sync_attack_hold(True)

            approach_blocked = None
            if not self._ever_damaged:
                pt = self._tracked_target_pt
                target_is_far = pt is not None and not self._is_point_close(pt, frame_size)
                if target_is_far or self.config.farm_mode == "monster":
                    switched = self._switch_to_closer_target(hud, detections, frame_size, now)
                    if switched is not None:
                        return switched
                if target_is_far:
                    approach_blocked = self.navigator.approach_is_blocked(
                        hud.coords, motion_score, now, clicked_target=True
                    )
                    if approach_blocked:
                        return self._escape_blocked_approach(hud, frame_size, now)
                else:
                    self.navigator.stop_movement()

            attack_start = self._attack_start_ts if self._attack_start_ts is not None else now
            last_drop = self._last_hp_drop_ts if self._last_hp_drop_ts is not None else now
            elapsed_attack = now - attack_start
            elapsed_no_drop = now - last_drop

            if (
                approach_blocked is None
                and elapsed_attack >= float(self.config.combat.approach_grace_sec)
                and elapsed_no_drop >= float(self.config.combat.stuck_sec)
            ):
                self.stuck_count += 1
                self.set_state(BotState.RECOVER_STUCK, reason="hp_not_dropping")
                return self._report("stuck_detected")

            # Proactive in-place re-engage when target HUD is open but no damage is landing yet
            # (fixes click_only selections that never started swinging without leaving the stone).
            if (
                elapsed_no_drop >= _REENGAGE_INTERVAL_SEC
                and (
                    self._last_reengage_at is None
                    or (now - self._last_reengage_at) >= _REENGAGE_INTERVAL_SEC
                )
            ):
                if can_reclick:
                    self._reclick_target(cur_det)
                    actions.append("reengage_click")
                    self._last_reengage_at = now
                    self._reengage_count += 1

            saved_scout = self._scouted_next_target
            next_spotted = self._match_saved_target(saved_scout, detections)
            if saved_scout is not None and next_spotted is None:
                if now - saved_scout.saved_at >= _SCOUT_STEP_INTERVAL_SEC:
                    self._scouted_next_target = None
                    self._next_target_spotted = False

            deferred_visible = self._find_deferred_target(detections, now) is not None
            if (
                self._damage_confirmed
                and elapsed_no_drop < _REENGAGE_INTERVAL_SEC
                and not deferred_visible
            ):
                if self._scout_started_at is None:
                    self._scout_started_at = now
                if next_spotted is None and self._scouted_next_target is None:
                    next_spotted = self._find_next_target_during_combat(detections, frame_size)
                if next_spotted is not None:
                    self._next_target_spotted = True
                    self._scouted_next_target = _DeferredTarget(
                        click_point=(
                            int(next_spotted.click_point[0]),
                            int(next_spotted.click_point[1]),
                        ),
                        label=next_spotted.label,
                        level=next_spotted.level,
                        saved_at=now,
                        track_id=next_spotted.track_id,
                        match_radius_px=64.0,
                    )
                    actions.append("scout_next_ready")
                elif self._scouted_next_target is not None or (
                    (pending := self._find_next_target_during_combat(detections, frame_size, pending=True))
                    is not None and self._wait_for_candidate([pending], now)
                ):
                    actions.append("scout_wait_confirmation")
                else:
                    self._next_target_spotted = False
                    if (
                        self._scout_steps >= _SCOUT_MAX_STEPS
                        and self._last_scout_at is not None
                        and (now - self._last_scout_at) >= _SCOUT_RESCOUT_SEC
                    ):
                        self._scout_steps = 0
                    if (
                        (now - self._scout_started_at) >= _SCOUT_INITIAL_DELAY_SEC
                        and self._scout_steps < _SCOUT_MAX_STEPS
                        and (
                            self._last_scout_at is None
                            or (now - self._last_scout_at) >= _SCOUT_STEP_INTERVAL_SEC
                        )
                    ):
                        self._turn_camera("right", _SCOUT_KEY_HOLD_SEC, now)
                        self._last_scout_at = now
                        self._scout_steps += 1
                        actions.append("scout_camera")

            if not self._damage_confirmed:
                self.reason = "approaching_no_damage"
                planned = "approach_no_hit:" + (",".join(actions) if actions else "wait")
            elif elapsed_no_drop >= _STALL_LABEL_SEC:
                self.reason = "attack_stalled"
                planned = "attack_stalled:" + (",".join(actions) if actions else "wait")
            else:
                self.reason = "hitting_confirmed"
                planned = "attack:" + (",".join(actions) if actions else "hold")
            return self._report(planned)

        if self.state == BotState.LOOTING:
            actions = self.combat.tick(hud, in_combat=False, now=now)
            if getattr(self.combat, "pot_depletion_alert", False):
                self.safety_pauses += 1
                self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                return self._report("pause_safety")
            if self._loot_until is None or now >= self._loot_until:
                if (
                    self._scouted_next_target is not None
                    and now - self._scouted_next_target.saved_at < _SCOUT_STEP_INTERVAL_SEC
                    and self._match_saved_target(self._scouted_next_target, detections) is None
                ):
                    return self._report("scout_wait_confirmation")
                self._loot_until = None
                if self._has_saved_route():
                    self._mark_route_detour()
                    self._quick_reset_sweep()
                else:
                    self.navigator.reset_sweep()
                # Debris can still glow in the kill frame. Recheck unnamed stones after the turn.
                named = [det for det in detections if det.rule_priority is not None]
                picked = self._pick_next_or_deferred(named, now, prefix="next_target")
                if picked is not None:
                    return self._report(picked)
                return self._report(self._start_camera_sweep(now, prefix="loot_done"))
            planned = "looting:" + (",".join(actions) if actions else "wait")
            return self._report(planned)

        if self.state == BotState.RECOVER_STUCK:
            tick_pot_fn = getattr(self.combat, "tick_potions", None)
            if callable(tick_pot_fn):
                tick_pot_fn(hud, now, dry_run=self.dry_run)
                if getattr(self.combat, "pot_depletion_alert", False):
                    self.safety_pauses += 1
                    self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                    return self._report("pause_safety")

            self._stuck_retries += 1
            if self._stuck_retries <= _MAX_STUCK_RETRIES:
                self.combat.sync_attack_hold(False)
                fresh = self._find_current_target_det(detections, frame_size=frame_size)
                sidestep_key = "a" if (self._stuck_retries % 2 == 1) else "d"
                self.navigator.stop_movement()
                if self.config.combat.attack_mode == "click_only" and not self._ever_damaged:
                    # Still walking to a clicked Metin: never press WASD (cancels click-to-walk).
                    if fresh is not None:
                        self._reclick_target(fresh)
                elif self._stuck_retries == 1:
                    self.input_ctrl.tap_key("s", hold_sec=0.30)
                    self.input_ctrl.tap_key(sidestep_key, hold_sec=0.40)
                    fresh = None
                else:
                    # Escalate on second retry: back out further, opposite strafe, turn camera.
                    self.input_ctrl.tap_key("s", hold_sec=0.55)
                    self.input_ctrl.tap_key(sidestep_key, hold_sec=0.55)
                    self._turn_camera("right", 0.40, now)
                    fresh = None
                self._damage_confirmed = False
                self._best_hp = hud.target_hp_pct
                self._ocr_best_hp = _parse_ocr_target_hp_pct(hud.target_raw_name)
                self._pending_ocr_drop_val = None
                self._pending_ocr_drop_count = 0
                self._last_hp_drop_ts = now
                if fresh is not None:
                    self.combat.sync_attack_hold(True)
                self.set_state(BotState.ATTACKING, reason=f"stuck_retry_{self._stuck_retries}")
                return self._report(f"recover_stuck_retry_{self._stuck_retries}")

            # Before giving up on a selected stone, never abandon it if it is still right next to us.
            if hud.target_present and self._close_recover_attempts < _MAX_CLOSE_RECOVER_ATTEMPTS:
                cur_det = self._find_current_target_det(detections, frame_size=frame_size)
                if cur_det is not None and self._is_point_close(cur_det.click_point, frame_size):
                    self.combat.sync_attack_hold(False)
                    self._reclick_target(cur_det)
                    self._damage_confirmed = False
                    self._best_hp = hud.target_hp_pct
                    self._ocr_best_hp = _parse_ocr_target_hp_pct(hud.target_raw_name)
                    self._pending_ocr_drop_val = None
                    self._pending_ocr_drop_count = 0
                    self._last_hp_drop_ts = now
                    self._last_reengage_at = now
                    self._close_recover_attempts += 1
                    self._stuck_retries = _MAX_STUCK_RETRIES
                    self.combat.sync_attack_hold(True)
                    self.set_state(BotState.ATTACKING, reason="close_target_reengage")
                    return self._report("recover_close_reengage")

            self.combat.sync_attack_hold(False)
            if self._pending_target is not None:
                self.add_blacklist(self._pending_target.click_point, now)
            self._deselect(frame_size, hud=hud)
            # Clear any obstacle in front before starting a new search sweep.
            escape_dir = self._perform_obstacle_escape(now, strafe=False)
            self._clear_attack_state()
            self._stuck_retries = 0
            self._mark_route_detour()
            self._quick_reset_sweep(steps_override=1, turn_dir=escape_dir)
            self.set_state(BotState.SEARCH_CAMERA, reason="stuck_blacklisted")
            return self._report("stuck_blacklist_deselect")

        if self.state == BotState.RECOVER_TARGET_LOST:
            tick_pot_fn = getattr(self.combat, "tick_potions", None)
            if callable(tick_pot_fn):
                tick_pot_fn(hud, now, dry_run=self.dry_run)
                if getattr(self.combat, "pot_depletion_alert", False):
                    self.safety_pauses += 1
                    self.set_state(BotState.PAUSED_SAFETY, reason="potion_depleted")
                    return self._report("pause_safety")
            if self._has_saved_route():
                self._mark_route_detour()
                self._quick_reset_sweep()
            else:
                self.navigator.reset_sweep()
            picked = self._pick_next_or_deferred(
                detections, now, prefix="recover_target_lost"
            )
            if picked is not None:
                return self._report(picked)
            return self._report(
                self._start_camera_sweep(now, prefix="recover_target_lost")
            )

        return self._report("none")
