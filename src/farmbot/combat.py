from __future__ import annotations

from typing import Any

from farmbot.config import CombatConfig
from farmbot.vision.hud import HudSnapshot

_SPACE_TAP_COOLDOWN_SEC = 0.45
_DISMOUNT_SETTLE_SEC = 0.45
_BUFF_CAST_SEC = 0.90
_REMOUNT_SETTLE_SEC = 0.35


def _cooldown_elapsed(last_at: float | None, now: float, interval_sec: float) -> bool:
    return last_at is None or (now - last_at) >= interval_sec


def _tap_combo(input_ctrl: Any, combo: str) -> None:
    fn = getattr(input_ctrl, "tap_combo", None)
    if callable(fn) and "+" in combo:
        fn(combo)
    else:
        input_ctrl.tap_key(combo)


class CombatController:
    """Toggleable auto-combat helper for potions, buffs, skills, loot, and attack input."""

    def __init__(self, config: CombatConfig, input_ctrl: Any) -> None:
        self.config = config
        self.input_ctrl = input_ctrl
        self._last_hp_pot_at: float | None = None
        self._last_sp_pot_at: float | None = None
        self._last_buff_at: dict[str, float] = {}
        self._buff_phase: str | None = None
        self._buff_phase_until: float = 0.0
        self._buff_pending_keys: list[str] = []
        self._last_skill_at: float | None = None
        self._skill_index: int = 0
        self._last_loot_periodic_at: float | None = None
        self._last_cape_at: float | None = None
        self._last_attack_tap_at: float | None = None
        self._space_held: bool = False
        self._buff_needs_remount: bool = False
        self._pending_loot_pulses: int = 0
        self._next_loot_pulse_at: float | None = None
        self._loot_pulse_sent: int = 0
        self.pot_depletion_alert: bool = False
        self._last_hp_pot_level: float | None = None
        self._hp_pot_no_recovery_count: int = 0
        self._using_backup_hp_pot: bool = False

        add_cb = getattr(input_ctrl, "add_release_callback", None)
        if callable(add_cb):
            add_cb(self._on_input_released)

    def _on_input_released(self) -> None:
        self._space_held = False

    def reset_pot_alert(self) -> None:
        self.pot_depletion_alert = False
        self._last_hp_pot_level = None
        self._hp_pot_no_recovery_count = 0
        self._using_backup_hp_pot = False

    @property
    def is_buff_sequence_active(self) -> bool:
        return self._buff_phase is not None

    def _due_buff_keys(self, now: float) -> list[str]:
        cfg = self.config
        if not cfg.buffs_enabled:
            return []
        return [
            key
            for key in cfg.buff_keys
            if key and _cooldown_elapsed(self._last_buff_at.get(key), now, cfg.buff_interval_sec)
        ]

    def _step_buff_sequence(self, now: float) -> list[str]:
        cfg = self.config
        if self._buff_phase == "wait_dismount":
            if now < self._buff_phase_until:
                return ["buff_wait_dismount"]
            if not self._buff_pending_keys:
                self._buff_phase = "wait_cast"
                self._buff_phase_until = now + _BUFF_CAST_SEC
                return ["buff_wait_cast"]
            gap = max(0.0, float(cfg.buff_cast_gap_sec))
            if len(self._buff_pending_keys) > 1 and gap > 0.0:
                key = self._buff_pending_keys.pop(0)
                self.input_ctrl.tap_key(key)
                self._last_buff_at[key] = now
                self._buff_phase = "casting_buffs"
                self._buff_phase_until = now + gap
                return [f"buff:{key}"]
            actions: list[str] = []
            for key in self._buff_pending_keys:
                self.input_ctrl.tap_key(key)
                self._last_buff_at[key] = now
                actions.append(f"buff:{key}")
            self._buff_pending_keys = []
            self._buff_phase = "wait_cast"
            self._buff_phase_until = now + _BUFF_CAST_SEC
            return actions or ["buff_wait_cast"]

        if self._buff_phase == "casting_buffs":
            if now < self._buff_phase_until:
                return ["buff_wait_cast"]
            if not self._buff_pending_keys:
                self._buff_phase = "wait_cast"
                self._buff_phase_until = now + _BUFF_CAST_SEC
                return ["buff_wait_cast"]
            key = self._buff_pending_keys.pop(0)
            self.input_ctrl.tap_key(key)
            self._last_buff_at[key] = now
            gap = max(0.0, float(cfg.buff_cast_gap_sec))
            if self._buff_pending_keys and gap > 0.0:
                self._buff_phase_until = now + gap
            else:
                self._buff_pending_keys = []
                self._buff_phase = "wait_cast"
                self._buff_phase_until = now + _BUFF_CAST_SEC
            return [f"buff:{key}"]

        if self._buff_phase == "wait_cast":
            if now < self._buff_phase_until:
                return ["buff_wait_cast"]
            self._buff_pending_keys = []
            if self._buff_needs_remount:
                _tap_combo(self.input_ctrl, cfg.mount_toggle_key)
                self._buff_needs_remount = False
                self._buff_phase = "wait_remount"
                self._buff_phase_until = now + _REMOUNT_SETTLE_SEC
                return ["buff_remount"]
            self._buff_phase = None
            self._buff_phase_until = 0.0
            return []

        if self._buff_phase == "wait_remount":
            if now < self._buff_phase_until:
                return ["buff_wait_remount"]
            self._buff_phase = None
            self._buff_phase_until = 0.0
            return []

        return []

    def tick_potions(
        self, hud: HudSnapshot, now: float, dry_run: bool = False
    ) -> list[str]:
        if dry_run or getattr(self.input_ctrl, "dry_run", False):
            return []
        actions: list[str] = []
        cfg = self.config

        if hud.player_hp_pct is not None:
            if hud.player_hp_pct > cfg.hp_pot_threshold:
                self._hp_pot_no_recovery_count = 0
                self._last_hp_pot_level = None
            elif (
                self._last_hp_pot_level is not None
                and (hud.player_hp_pct - self._last_hp_pot_level) >= 2.0
            ):
                self._hp_pot_no_recovery_count = 0
                self._last_hp_pot_level = hud.player_hp_pct

        if (
            cfg.hp_pot_enabled
            and hud.player_hp_pct is not None
            and hud.player_hp_pct <= cfg.hp_pot_threshold
            and _cooldown_elapsed(self._last_hp_pot_at, now, cfg.hp_pot_cooldown)
        ):
            if (
                self._last_hp_pot_level is not None
                and (hud.player_hp_pct - self._last_hp_pot_level) < 2.0
            ):
                self._hp_pot_no_recovery_count += 1
            else:
                self._hp_pot_no_recovery_count = 1

            limit = max(1, int(cfg.pot_no_recovery_limit))
            if self._hp_pot_no_recovery_count >= limit:
                backup = (cfg.hp_pot_backup_key or "").strip()
                if backup and not self._using_backup_hp_pot:
                    self._using_backup_hp_pot = True
                    self._hp_pot_no_recovery_count = 1
                    self._last_hp_pot_level = hud.player_hp_pct
                    self.input_ctrl.tap_key(backup)
                    self._last_hp_pot_at = now
                    actions.append("hp_pot_backup")
                else:
                    self.pot_depletion_alert = True
                    self._last_hp_pot_at = now
                    actions.append("hp_pot_depleted")
            else:
                active_key = (
                    (cfg.hp_pot_backup_key or cfg.hp_pot_key)
                    if self._using_backup_hp_pot
                    else cfg.hp_pot_key
                )
                self._last_hp_pot_level = hud.player_hp_pct
                self.input_ctrl.tap_key(active_key)
                self._last_hp_pot_at = now
                actions.append("hp_pot_backup" if self._using_backup_hp_pot else "hp_pot")

        if (
            cfg.sp_pot_enabled
            and hud.player_sp_pct is not None
            and hud.player_sp_pct <= cfg.sp_pot_threshold
            and _cooldown_elapsed(self._last_sp_pot_at, now, cfg.sp_pot_cooldown)
        ):
            self.input_ctrl.tap_key(cfg.sp_pot_key)
            self._last_sp_pot_at = now
            actions.append("sp_pot")

        return actions

    def tick_pending_buff(self, now: float, dry_run: bool = False) -> list[str]:
        if dry_run or getattr(self.input_ctrl, "dry_run", False):
            return []
        if self._buff_phase is None:
            return []
        return self._step_buff_sequence(now)

    def tick_cape(self, now: float, dry_run: bool = False) -> list[str]:
        if dry_run or getattr(self.input_ctrl, "dry_run", False):
            return []
        cfg = self.config
        if not cfg.cape_enabled:
            self._last_cape_at = None
            return []
        key = (cfg.cape_key or "").strip()
        if not key or self._buff_phase is not None:
            return []
        if _cooldown_elapsed(self._last_cape_at, now, cfg.cape_interval_sec):
            _tap_combo(self.input_ctrl, key)
            self._last_cape_at = now
            return [f"cape:{key}"]
        return []

    def tick_loot(self, now: float, dry_run: bool = False) -> list[str]:
        if dry_run or getattr(self.input_ctrl, "dry_run", False):
            return []
        if not self.config.loot_enabled:
            self._pending_loot_pulses = 0
            self._next_loot_pulse_at = None
            self._loot_pulse_sent = 0
            return []
        if self._pending_loot_pulses <= 0 or self._next_loot_pulse_at is None:
            return []
        if now < self._next_loot_pulse_at:
            return []
        self.input_ctrl.tap_key(self.config.loot_key)
        self._pending_loot_pulses -= 1
        self._loot_pulse_sent += 1
        action = f"loot:{self._loot_pulse_sent}"
        if self._pending_loot_pulses > 0:
            self._next_loot_pulse_at = now + max(
                0.0, float(self.config.loot_pulse_interval_sec)
            )
        else:
            self._next_loot_pulse_at = None
            self._loot_pulse_sent = 0
        return [action]

    def tick(
        self,
        hud: HudSnapshot,
        in_combat: bool,
        now: float,
        *,
        in_melee: bool | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        if dry_run or getattr(self.input_ctrl, "dry_run", False):
            return []
        actions: list[str] = []
        cfg = self.config

        actions.extend(self.tick_potions(hud, now, dry_run=dry_run))

        if self._buff_phase is not None:
            actions.extend(self._step_buff_sequence(now))
            if self._buff_phase is not None:
                return actions
        elif cfg.buffs_enabled:
            due = self._due_buff_keys(now)
            if due:
                if cfg.buff_dismount_required and cfg.mounted:
                    _tap_combo(self.input_ctrl, cfg.mount_toggle_key)
                    self._buff_pending_keys = list(due)
                    self._buff_needs_remount = True
                    self._buff_phase = "wait_dismount"
                    self._buff_phase_until = now + _DISMOUNT_SETTLE_SEC
                    actions.append("buff_dismount")
                    return actions
                gap = max(0.0, float(cfg.buff_cast_gap_sec))
                if len(due) > 1 and gap > 0.0:
                    key = due[0]
                    self.input_ctrl.tap_key(key)
                    self._last_buff_at[key] = now
                    self._buff_pending_keys = list(due[1:])
                    self._buff_needs_remount = False
                    self._buff_phase = "casting_buffs"
                    self._buff_phase_until = now + gap
                    actions.append(f"buff:{key}")
                    return actions
                for key in due:
                    self.input_ctrl.tap_key(key)
                    self._last_buff_at[key] = now
                    actions.append(f"buff:{key}")

        can_skill = (not cfg.skill_combat_only) or (
            in_combat if in_melee is None else (in_combat and in_melee)
        )
        if (
            cfg.skills_enabled
            and cfg.skill_keys
            and can_skill
            and _cooldown_elapsed(self._last_skill_at, now, cfg.skill_interval_sec)
        ):
            key = cfg.skill_keys[self._skill_index % len(cfg.skill_keys)]
            self._skill_index = (self._skill_index + 1) % len(cfg.skill_keys)
            if key:
                self.input_ctrl.tap_key(key)
                self._last_skill_at = now
                actions.append(f"skill:{key}")

        actions.extend(self.tick_cape(now, dry_run=dry_run))

        if (
            cfg.loot_enabled
            and cfg.loot_periodic_sec > 0.0
            and _cooldown_elapsed(self._last_loot_periodic_at, now, cfg.loot_periodic_sec)
        ):
            self.input_ctrl.tap_key(cfg.loot_key)
            self._last_loot_periodic_at = now
            actions.append("loot_periodic")

        if (
            in_combat
            and cfg.attack_mode == "click_then_space_tap"
            and _cooldown_elapsed(self._last_attack_tap_at, now, _SPACE_TAP_COOLDOWN_SEC)
        ):
            self.input_ctrl.tap_key("space")
            self._last_attack_tap_at = now
            actions.append("attack_space_tap")

        return actions

    def on_kill(self, now: float) -> list[str]:
        if (
            not self.config.loot_enabled
            or self.config.loot_burst_count <= 0
            or getattr(self.input_ctrl, "dry_run", False)
        ):
            return []
        delay = max(0.0, float(self.config.loot_post_kill_delay_sec))
        interval = max(0.0, float(self.config.loot_pulse_interval_sec))
        burst = int(self.config.loot_burst_count)
        if delay <= 0.0:
            self.input_ctrl.tap_key(self.config.loot_key)
            self._loot_pulse_sent = 1
            remaining = burst - 1
            if remaining > 0:
                self._pending_loot_pulses = remaining
                self._next_loot_pulse_at = now + interval
            else:
                self._pending_loot_pulses = 0
                self._next_loot_pulse_at = None
                self._loot_pulse_sent = 0
            return ["loot:1"]
        self._loot_pulse_sent = 0
        self._pending_loot_pulses = burst
        self._next_loot_pulse_at = now + delay
        return []

    def sync_attack_hold(self, active: bool) -> None:
        dry_run = bool(getattr(self.input_ctrl, "dry_run", False))
        if self.config.attack_mode != "click_then_space_hold":
            if self._space_held:
                if not dry_run:
                    self.input_ctrl.key_up("space")
                self._space_held = False
            return

        if active:
            is_held_fn = getattr(self.input_ctrl, "is_key_held", None)
            actually_held = bool(is_held_fn("space")) if callable(is_held_fn) else self._space_held
            if not self._space_held or not actually_held:
                if not dry_run:
                    self.input_ctrl.key_down("space")
                    self._space_held = True
        elif self._space_held:
            if not dry_run:
                self.input_ctrl.key_up("space")
            self._space_held = False

    def reset(self) -> None:
        if self._space_held:
            if not getattr(self.input_ctrl, "dry_run", False):
                self.input_ctrl.key_up("space")
            self._space_held = False
        self._last_hp_pot_at = None
        self._last_sp_pot_at = None
        self._last_buff_at.clear()
        self._buff_phase = None
        self._buff_phase_until = 0.0
        self._buff_pending_keys.clear()
        self._buff_needs_remount = False
        self._last_skill_at = None
        self._skill_index = 0
        self._last_loot_periodic_at = None
        self._last_cape_at = None
        self._last_attack_tap_at = None
        self._pending_loot_pulses = 0
        self._next_loot_pulse_at = None
        self._loot_pulse_sent = 0
        self.reset_pot_alert()
