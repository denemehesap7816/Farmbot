from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any, Literal

AnchorType = Literal[
    "top_left",
    "top_center",
    "top_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
]
AttackMode = Literal["click_only", "click_then_space_hold", "click_then_space_tap"]
DeselectMode = Literal["esc", "ground_click", "next_target"]
MoveMode = Literal["wasd", "ground_click"]
CameraRotateMode = Literal["keys", "right_drag"]
CaptureMode = Literal["printwindow", "mss"]
FarmMode = Literal["metin", "monster"]
RouteLoopMode = Literal["ping_pong", "loop"]
RoutePattern = Literal[
    "free_roam",
    "auto_cycle",
    "saved",
    "zigzag",
    "sector_sweep",
    "spiral",
    "diamond",
    "random_roam",
]

_ATTACK_MODES = ("click_only", "click_then_space_hold", "click_then_space_tap")
_DESELECT_MODES = ("esc", "ground_click", "next_target")
_MOVE_MODES = ("wasd", "ground_click")
_CAMERA_ROTATE_MODES = ("keys", "right_drag")
_CAPTURE_MODES = ("printwindow", "mss")
_FARM_MODES = ("metin", "monster")
_ROUTE_LOOP_MODES = ("ping_pong", "loop")
_ROUTE_PATTERNS = (
    "free_roam",
    "auto_cycle",
    "saved",
    "zigzag",
    "sector_sweep",
    "spiral",
    "diamond",
    "random_roam",
)

HSVTriple = tuple[int, int, int]


def _require_literal(name: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def _require_int_min(name: str, value: Any, min_val: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {value!r}")


def _require_float_min(name: str, value: Any, min_val: float, *, strict: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict:
        if not (fval > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {value!r}")
    else:
        if not (fval >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {value!r}")


def _require_pct(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [0, 100], got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 100.0:
        raise ValueError(f"{name} must be in [0.0, 100.0], got {value!r}")


def _to_int_triple(value: Any, field_name: str) -> HSVTriple:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field_name} must be a 3-element tuple/list")
    return (int(value[0]), int(value[1]), int(value[2]))


def _filter_dataclass_kwargs(cls: type[Any], data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict for {cls.__name__}, got {type(data).__name__}")
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in allowed}


@dataclass
class AnchoredROI:
    name: str
    anchor: AnchorType
    dx: int
    dy: int
    w: int
    h: int
    ref_w: int = 1920
    ref_h: int = 1032
    norm_fallback: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnchoredROI:
        kwargs = _filter_dataclass_kwargs(cls, data)
        if kwargs.get("norm_fallback") is not None:
            nf = kwargs["norm_fallback"]
            if not isinstance(nf, (list, tuple)) or len(nf) != 4:
                raise ValueError("norm_fallback must be a 4-element tuple/list or None")
            kwargs["norm_fallback"] = (float(nf[0]), float(nf[1]), float(nf[2]), float(nf[3]))
        return cls(**kwargs)


@dataclass
class TargetRule:
    name_pattern: str
    min_level: int = 1
    max_level: int = 120
    priority: int = 10
    enabled: bool = True

    def __post_init__(self) -> None:
        _require_int_min("min_level", self.min_level, 1)
        _require_int_min("max_level", self.max_level, self.min_level)
        _require_int_min("priority", self.priority, 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TargetRule:
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class GlowProfile:
    name: str
    core_hsv_low: HSVTriple
    core_hsv_high: HSVTriple
    halo_hsv_low: HSVTriple
    halo_hsv_high: HSVTriple
    base_hsv_low: HSVTriple
    base_hsv_high: HSVTriple
    min_core_px: int = 20
    min_halo_px: int = 20
    min_base_px: int = 40
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GlowProfile:
        kwargs = _filter_dataclass_kwargs(cls, data)
        for key in (
            "core_hsv_low",
            "core_hsv_high",
            "halo_hsv_low",
            "halo_hsv_high",
            "base_hsv_low",
            "base_hsv_high",
        ):
            if key not in kwargs:
                raise KeyError(f"GlowProfile missing required field: {key}")
            kwargs[key] = _to_int_triple(kwargs[key], key)
        return cls(**kwargs)


@dataclass
class CombatConfig:
    attack_mode: AttackMode = "click_only"
    mounted: bool = False
    approach_grace_sec: float = 4.0
    stuck_sec: float = 5.5
    hp_pot_enabled: bool = True
    hp_pot_key: str = "1"
    hp_pot_threshold: float = 65.0
    hp_pot_cooldown: float = 1.0
    sp_pot_enabled: bool = False
    sp_pot_key: str = "2"
    sp_pot_threshold: float = 35.0
    sp_pot_cooldown: float = 1.5
    skills_enabled: bool = False
    skill_keys: list[str] = field(default_factory=lambda: ["F1", "F2", "F3", "F4"])
    skill_interval_sec: float = 8.0
    skill_combat_only: bool = True
    buffs_enabled: bool = False
    buff_keys: list[str] = field(default_factory=lambda: ["3", "4"])
    buff_interval_sec: float = 60.0
    buff_dismount_required: bool = False
    mount_toggle_key: str = "ctrl+h"
    loot_enabled: bool = True
    loot_key: str = "z"
    loot_burst_count: int = 4
    loot_periodic_sec: float = 0.0
    loot_post_kill_delay_sec: float = 0.0
    loot_pulse_interval_sec: float = 0.12
    buff_cast_gap_sec: float = 0.55
    cape_enabled: bool = False
    cape_key: str = "F4"
    cape_interval_sec: float = 10.0
    pot_no_recovery_limit: int = 4
    hp_pot_backup_key: str | None = None
    deselect_mode: DeselectMode = "esc"

    def __post_init__(self) -> None:
        _require_literal("attack_mode", self.attack_mode, _ATTACK_MODES)
        _require_literal("deselect_mode", self.deselect_mode, _DESELECT_MODES)
        if self.deselect_mode == "ground_click":
            self.deselect_mode = "esc"
        _require_pct("hp_pot_threshold", self.hp_pot_threshold)
        _require_pct("sp_pot_threshold", self.sp_pot_threshold)
        _require_float_min("hp_pot_cooldown", self.hp_pot_cooldown, 0.0)
        _require_float_min("sp_pot_cooldown", self.sp_pot_cooldown, 0.0)
        _require_float_min("approach_grace_sec", self.approach_grace_sec, 0.0)
        _require_float_min("stuck_sec", self.stuck_sec, 0.0, strict=True)
        _require_float_min("skill_interval_sec", self.skill_interval_sec, 0.0, strict=True)
        _require_float_min("buff_interval_sec", self.buff_interval_sec, 0.0, strict=True)
        _require_int_min("loot_burst_count", self.loot_burst_count, 0)
        _require_float_min("loot_periodic_sec", self.loot_periodic_sec, 0.0)
        _require_float_min("loot_post_kill_delay_sec", self.loot_post_kill_delay_sec, 0.0)
        _require_float_min("loot_pulse_interval_sec", self.loot_pulse_interval_sec, 0.0)
        _require_float_min("buff_cast_gap_sec", self.buff_cast_gap_sec, 0.0)
        _require_float_min("cape_interval_sec", self.cape_interval_sec, 0.0, strict=True)
        _require_int_min("pot_no_recovery_limit", self.pot_no_recovery_limit, 1)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CombatConfig:
        kwargs = _filter_dataclass_kwargs(cls, data)
        if "skill_keys" in kwargs:
            if not isinstance(kwargs["skill_keys"], list):
                raise TypeError("skill_keys must be a list")
            kwargs["skill_keys"] = [str(k) for k in kwargs["skill_keys"]]
        if "buff_keys" in kwargs:
            if not isinstance(kwargs["buff_keys"], list):
                raise TypeError("buff_keys must be a list")
            kwargs["buff_keys"] = [str(k) for k in kwargs["buff_keys"]]
        return cls(**kwargs)


@dataclass
class PatrolConfig:
    move_mode: MoveMode = "wasd"
    camera_rotate_mode: CameraRotateMode = "keys"
    camera_left_key: str = "q"
    camera_right_key: str = "e"
    sweep_steps: int = 8
    step_settle_sec: float = 0.03
    active_route_id: int | None = None
    arrival_radius: float = 18.0
    patrol_stuck_sec: float = 1.5
    local_patrol_enabled: bool = True
    nameplate_hold_key: str | None = None
    continuous_walk: bool = True
    walk_hold_sec: float = 1.6
    local_leg_sec: float = 2.2
    route_pattern: RoutePattern = "free_roam"
    route_loop_mode: RouteLoopMode = "ping_pong"
    route_radius: int = 160

    def __post_init__(self) -> None:
        _require_literal("move_mode", self.move_mode, _MOVE_MODES)
        self.move_mode = "wasd"
        _require_literal("camera_rotate_mode", self.camera_rotate_mode, _CAMERA_ROTATE_MODES)
        _require_literal("route_pattern", self.route_pattern, _ROUTE_PATTERNS)
        _require_literal("route_loop_mode", self.route_loop_mode, _ROUTE_LOOP_MODES)
        _require_int_min("sweep_steps", self.sweep_steps, 1)
        _require_float_min("step_settle_sec", self.step_settle_sec, 0.0)
        _require_float_min("arrival_radius", self.arrival_radius, 0.0, strict=True)
        _require_float_min("patrol_stuck_sec", self.patrol_stuck_sec, 0.0, strict=True)
        _require_float_min("walk_hold_sec", self.walk_hold_sec, 0.0, strict=True)
        _require_float_min("local_leg_sec", self.local_leg_sec, 0.0, strict=True)
        _require_int_min("route_radius", self.route_radius, 20)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PatrolConfig:
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class SafetyConfig:
    emergency_stop_key: str = "F9"
    pause_key: str = "F8"
    mouse_takeover_px: int = 0
    freeze_sec: float = 15.0
    death_zero_hp_sec: float = 1.5
    critical_hp_pause_pct: float = 20.0
    critical_hp_sec: float = 0.8
    captcha_pause: bool = True
    beep_on_alert: bool = True
    allow_unlabeled_glow: bool = True
    blacklist_ttl_sec: float = 20.0
    max_consecutive_losses: int = 6
    max_capture_miss_sec: float = 6.0
    whisper_alert_pause: bool = False
    gm_alert_pause: bool = True

    def __post_init__(self) -> None:
        _require_int_min("mouse_takeover_px", self.mouse_takeover_px, 0)
        _require_float_min("freeze_sec", self.freeze_sec, 0.0, strict=True)
        _require_float_min("death_zero_hp_sec", self.death_zero_hp_sec, 0.0, strict=True)
        _require_pct("critical_hp_pause_pct", self.critical_hp_pause_pct)
        _require_float_min("critical_hp_sec", self.critical_hp_sec, 0.0, strict=True)
        _require_float_min("blacklist_ttl_sec", self.blacklist_ttl_sec, 0.0)
        _require_int_min("max_consecutive_losses", self.max_consecutive_losses, 1)
        _require_float_min("max_capture_miss_sec", self.max_capture_miss_sec, 0.0, strict=True)
        stop_key = str(self.emergency_stop_key).strip().upper()
        pause_key = str(self.pause_key).strip().upper()
        if not stop_key or not pause_key:
            raise ValueError("emergency_stop_key and pause_key must be non-empty")
        if stop_key == pause_key:
            raise ValueError(
                f"emergency_stop_key and pause_key must differ (both {stop_key!r})"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SafetyConfig:
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class AppConfig:
    window_title: str = "Alfa2"
    capture_mode: CaptureMode = "printwindow"
    active_map: str = "map1"
    farm_mode: FarmMode = "metin"
    yolo_model_path: str | None = None
    lightweight_model_path: str | None = None
    min_target_confidence: float = 0.0
    dataset_harvest_enabled: bool = True
    dataset_min_interval_sec: float = 10.0
    dataset_max_samples: int = 500
    target_rules: list[TargetRule] = field(default_factory=list)
    monster_rules: list[TargetRule] = field(default_factory=list)
    glow_profiles: list[GlowProfile] = field(default_factory=list)
    combat: CombatConfig = field(default_factory=CombatConfig)
    patrol: PatrolConfig = field(default_factory=PatrolConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    roi_overrides: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_literal("capture_mode", self.capture_mode, _CAPTURE_MODES)
        _require_literal("farm_mode", self.farm_mode, _FARM_MODES)
        self.min_target_confidence = float(self.min_target_confidence)
        if not 0.0 <= self.min_target_confidence <= 1.0:
            raise ValueError("min_target_confidence must be between 0 and 1")
        _require_float_min("dataset_min_interval_sec", self.dataset_min_interval_sec, 0.0)
        _require_int_min("dataset_max_samples", self.dataset_max_samples, 1)

    def active_target_rules(self) -> list[TargetRule]:
        return self.monster_rules if self.farm_mode == "monster" else self.target_rules

    @classmethod
    def default(cls) -> AppConfig:
        return cls(
            farm_mode="metin",
            target_rules=[TargetRule("Metin", 1, 120, priority=10, enabled=True)],
            monster_rules=[TargetRule("*", 1, 120, priority=10, enabled=True)],
            glow_profiles=[
                GlowProfile(
                    name="warm_orange",
                    core_hsv_low=(0, 0, 225),
                    core_hsv_high=(30, 100, 255),
                    halo_hsv_low=(18, 110, 180),
                    halo_hsv_high=(27, 211, 255),
                    base_hsv_low=(3, 100, 150),
                    base_hsv_high=(15, 200, 255),
                ),
                GlowProfile(
                    name="ice_blue",
                    core_hsv_low=(85, 0, 220),
                    core_hsv_high=(115, 90, 255),
                    halo_hsv_low=(90, 90, 170),
                    halo_hsv_high=(120, 220, 255),
                    base_hsv_low=(95, 120, 120),
                    base_hsv_high=(130, 255, 255),
                    enabled=True,
                ),
                GlowProfile(
                    name="shadow_purple",
                    core_hsv_low=(125, 0, 210),
                    core_hsv_high=(160, 110, 255),
                    halo_hsv_low=(125, 80, 150),
                    halo_hsv_high=(160, 220, 255),
                    base_hsv_low=(125, 110, 90),
                    base_hsv_high=(165, 255, 220),
                    enabled=True,
                ),
                GlowProfile(
                    name="crimson_red",
                    core_hsv_low=(165, 0, 220),
                    core_hsv_high=(18, 110, 255),
                    halo_hsv_low=(168, 110, 170),
                    halo_hsv_high=(10, 255, 255),
                    base_hsv_low=(165, 120, 110),
                    base_hsv_high=(12, 255, 235),
                    enabled=True,
                ),
                GlowProfile(
                    name="emerald_green",
                    core_hsv_low=(0, 0, 205),
                    core_hsv_high=(95, 95, 255),
                    halo_hsv_low=(42, 120, 165),
                    halo_hsv_high=(88, 255, 255),
                    base_hsv_low=(42, 95, 120),
                    base_hsv_high=(85, 255, 235),
                    min_core_px=16,
                    min_halo_px=28,
                    min_base_px=45,
                    enabled=True,
                ),
                GlowProfile(
                    name="lime_green",
                    core_hsv_low=(0, 0, 210),
                    core_hsv_high=(48, 95, 255),
                    halo_hsv_low=(28, 130, 165),
                    halo_hsv_high=(48, 255, 255),
                    base_hsv_low=(0, 0, 45),
                    base_hsv_high=(179, 65, 185),
                    min_core_px=18,
                    min_halo_px=30,
                    min_base_px=50,
                    enabled=True,
                ),
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        kwargs = _filter_dataclass_kwargs(cls, data)

        if "target_rules" in kwargs:
            if not isinstance(kwargs["target_rules"], list):
                raise TypeError("target_rules must be a list")
            kwargs["target_rules"] = [TargetRule.from_dict(r) for r in kwargs["target_rules"]]
        else:
            kwargs["target_rules"] = cls.default().target_rules

        if "monster_rules" in kwargs:
            if not isinstance(kwargs["monster_rules"], list):
                raise TypeError("monster_rules must be a list")
            kwargs["monster_rules"] = [TargetRule.from_dict(r) for r in kwargs["monster_rules"]]
        else:
            kwargs["monster_rules"] = cls.default().monster_rules

        if "glow_profiles" in kwargs:
            if not isinstance(kwargs["glow_profiles"], list):
                raise TypeError("glow_profiles must be a list")
            kwargs["glow_profiles"] = [GlowProfile.from_dict(p) for p in kwargs["glow_profiles"]]
        else:
            kwargs["glow_profiles"] = cls.default().glow_profiles

        kwargs["combat"] = (
            CombatConfig.from_dict(kwargs["combat"]) if "combat" in kwargs else CombatConfig()
        )
        kwargs["patrol"] = (
            PatrolConfig.from_dict(kwargs["patrol"]) if "patrol" in kwargs else PatrolConfig()
        )
        kwargs["safety"] = (
            SafetyConfig.from_dict(kwargs["safety"]) if "safety" in kwargs else SafetyConfig()
        )

        if "roi_overrides" in kwargs:
            if not isinstance(kwargs["roi_overrides"], dict):
                raise TypeError("roi_overrides must be a dict")
            kwargs["roi_overrides"] = {
                str(k): dict(v) for k, v in kwargs["roi_overrides"].items()
            }

        return cls(**kwargs)
