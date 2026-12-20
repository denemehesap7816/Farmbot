from __future__ import annotations

import collections
from dataclasses import dataclass
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Literal

from farmbot import __version__
from farmbot.calibration import CalibrationProfile, default_alfa2_profile
from farmbot.capture import CapturedFrame, FrameCapture
from farmbot.combat import CombatController
from farmbot.config import AppConfig
from farmbot.input_ctrl import GuardedInputController
from farmbot.navigation import (
    SmartNavigator,
    compute_world_motion_score,
    prepare_world_motion_thumb,
)
from farmbot.safety import (
    DryRunViolationError,
    SafetyBlockError,
    SafetyEvent,
    SafetyEventKind,
    SafetyWatchdog,
)
from farmbot.state_machine import BotState, FarmbotFSM
from farmbot.storage import FarmbotStorage
from farmbot.vision.detector import Detection, HybridMetinDetector
from farmbot.vision.device import HardwareCompatibilityManager, resolve_model_path
from farmbot.vision.hud import HudReader, HudSnapshot
from farmbot.vision.ocr import DualOCREngine
from farmbot.vision.tracking import TargetTracker
from farmbot.window import Alfa2Window

logger = logging.getLogger("farmbot.runner")

_FSM_PAUSE_TO_WATCHDOG_KIND: dict[str, SafetyEventKind] = {
    "captcha": "captcha",
    "freeze": "freeze",
    "disconnect": "disconnect",
    "death": "death",
    "critical_hp": "critical_hp",
    "anomaly_losses": "pause_toggle",
    "potion_depleted": "pause_toggle",
    "inventory_full": "pause_toggle",
    "gm_alert": "pause_toggle",
    "whisper_alert": "pause_toggle",
}
_MAX_CONSECUTIVE_RUNNER_ERRORS = 5
_MAX_FRAME_AGE_SEC = 0.50
_FIRST_ANALYSIS_TIMEOUT_SEC = 8.0
_FIRST_YOLO_ANALYSIS_TIMEOUT_SEC = 20.0


@dataclass(frozen=True)
class AnalyzedFrame:
    captured: CapturedFrame
    capture_ms: float
    hud: HudSnapshot
    ocr_ms: float
    detections: list[Detection]
    detect_ms: float
    generation: int
    blacklist: tuple[tuple[int, int], ...]


def _publish_latest(mailbox: queue.Queue, item: Any) -> None:
    try:
        mailbox.get_nowait()
    except queue.Empty:
        pass
    mailbox.put_nowait(item)


class BotRunner:
    """Orchestrates capture, HUD reading, detection, watchdog, and FarmbotFSM."""

    def __init__(
        self,
        config: AppConfig,
        storage: FarmbotStorage,
        mode: Literal["run", "test"] = "test",
        on_update: Callable[[dict], None] | None = None,
        profile: CalibrationProfile | None = None,
    ) -> None:
        if mode not in ("run", "test"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        self.config = config
        self.storage = storage
        self.mode: Literal["run", "test"] = mode
        self.dry_run: bool = mode == "test"
        self.on_update = on_update

        machine = storage.load_machine_settings()
        base_profile = profile if profile is not None else default_alfa2_profile()
        overrides = machine.get("roi_overrides", config.roi_overrides)
        self.profile = base_profile.apply_overrides(overrides)

        self.window = Alfa2Window(title_substring=config.window_title)
        self.device_mgr = HardwareCompatibilityManager(machine.get("profile", "auto"))
        weights = resolve_model_path(config.yolo_model_path, storage.data_dir)
        lightweight = resolve_model_path(config.lightweight_model_path, storage.data_dir)
        self.device_mgr.prepare(weights, lightweight, missing_model=bool(config.yolo_model_path and not weights))
        performance = self.device_mgr.profile
        self.capture = FrameCapture(
            self.window,
            capture_mode=config.capture_mode,
            freeze_sec=config.safety.freeze_sec,
            target_fps=performance.fps,
        )
        self.ocr = DualOCREngine(use_gpu=False, weights_dir=storage.data_dir / "ocr_models")
        self.hud_reader = self._build_hud_reader()
        self._hud_geometry = None
        self._control_geometry = None
        self._analysis_ms = 0.0
        self.detector = HybridMetinDetector(
            profile=self.profile,
            rules=config.active_target_rules(),
            glow_profiles=config.glow_profiles,
            ocr=self.ocr,
            device_mgr=self.device_mgr,
            allow_unlabeled_glow=config.safety.allow_unlabeled_glow,
            farm_mode=config.farm_mode,
        )
        self.watchdog = SafetyWatchdog(
            config.safety,
            self.window,
            on_event=self._on_safety_event,
        )
        self.input_ctrl = GuardedInputController(
            self.window,
            self.profile,
            self.watchdog,
            dry_run=self.dry_run,
        )
        self.combat = CombatController(config.combat, self.input_ctrl)
        self.navigator = SmartNavigator(config.patrol, self.input_ctrl)
        self._load_active_route()

        self.fsm = FarmbotFSM(
            config,
            self.combat,
            self.navigator,
            self.input_ctrl,
            dry_run=self.dry_run,
        )

        self._lock = threading.Lock()
        self._fsm_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._waiting_for_initial_focus = False
        self._initial_focus_at: float | None = None
        self.input_ctrl.stop_requested = self._stop_event.is_set
        self._thread: threading.Thread | None = None
        self._capture_thread: threading.Thread | None = None
        self._last_captured_ts: float | None = None
        self._received_analysis = False
        self._analysis_thread: threading.Thread | None = None
        self._latest_frame: queue.Queue[tuple[CapturedFrame | None, float]] = queue.Queue(maxsize=1)
        self._latest_analysis: queue.Queue[AnalyzedFrame | None] = queue.Queue(maxsize=1)
        self._analysis_lock = threading.Lock()
        self._analysis_generation = 0
        self._live_blacklist: tuple[tuple[int, int], ...] = ()
        self._tracker = TargetTracker()
        self._tracking_geometry = None
        self._tracking_view_change = 0.0
        self._session_id: int | None = None
        self._safety_log: collections.deque[str] = collections.deque(maxlen=100)
        self._prekill_frames: collections.deque[tuple[Any, list[Any]]] = collections.deque(maxlen=performance.history_frames)
        self._last_loop_ts: float | None = None
        self._fps: float = 0.0
        self._motion_ref_thumb: Any = None
        self._motion_ref_ts: float | None = None
        self._capture_miss_since: float | None = None
        self._last_error: str | None = None
        self._consecutive_errors: int = 0
        self._pause_sync_local = threading.local()

    @property
    def device_decision(self):
        return self.device_mgr.decision

    def _build_hud_reader(self) -> HudReader:
        performance = self.device_mgr.profile
        return HudReader(
            self.profile, ocr_engine=self.ocr,
            coords_ocr_interval_sec=performance.coords_interval,
            chat_ocr_interval_sec=performance.chat_interval,
        )

    @property
    def _syncing_fsm_pause(self) -> bool:
        return bool(getattr(self._pause_sync_local, "active", False))

    @_syncing_fsm_pause.setter
    def _syncing_fsm_pause(self, value: bool) -> None:
        self._pause_sync_local.active = bool(value)

    def apply_live_config(self, new_config: AppConfig) -> None:
        """Hot-reload runtime config across detector, combat, navigator, FSM, and watchdog."""
        with self._fsm_lock:
            old_route_id = self.config.patrol.active_route_id
            self.config = new_config
            with self._analysis_lock:
                self.detector.farm_mode = new_config.farm_mode
                self.detector.rules = list(new_config.active_target_rules())
                self.detector.glow_profiles = list(new_config.glow_profiles)
                self.detector.allow_unlabeled_glow = bool(new_config.safety.allow_unlabeled_glow)
                self._analysis_generation += 1
            self.combat.config = new_config.combat
            self.navigator.config = new_config.patrol
            self.fsm.config = new_config
            if new_config.patrol.active_route_id != old_route_id:
                if new_config.patrol.active_route_id is None:
                    self.navigator.set_waypoints([])
                else:
                    self._load_active_route()
        self.watchdog.update_config(new_config.safety)

    def regenerate_route(
        self,
        anchor: tuple[int, int] | None,
        pattern: str | None = None,
    ) -> list[tuple[int, int]]:
        """Thread-safely regenerate the active patrol route under _fsm_lock."""
        with self._fsm_lock:
            if anchor is None:
                return []
            return self.navigator.regenerate_route(anchor, pattern=pattern)

    def _load_active_route(self) -> None:
        route_id = self.config.patrol.active_route_id
        if route_id is None:
            return
        try:
            for route in self.storage.list_routes(self.config.active_map):
                if route.get("id") == route_id:
                    wps = [(int(p[0]), int(p[1])) for p in route.get("waypoints", [])]
                    if wps:
                        self.navigator.set_waypoints(wps)
                    break
        except Exception as exc:
            logger.warning("Failed to load active route %s: %s", route_id, exc)

    def _on_safety_event(self, event: SafetyEvent) -> None:
        detail = f"{event.kind}: {event.message}" if event.message else event.kind
        prior_state = self.fsm.state.value
        if event.kind == "emergency_stop":
            self._safety_log.append(detail)
            self.input_ctrl.release_all()
            self.watchdog.set_active_monitoring(False)
            with self._fsm_lock:
                self.fsm.set_state(BotState.EMERGENCY_STOP, reason=event.message)
        elif event.kind in (
            "pause_toggle",
            "mouse_takeover",
            "focus_lost",
            "minimized",
            "captcha",
            "death",
            "disconnect",
            "freeze",
            "critical_hp",
        ):
            if event.kind == "pause_toggle" and not self.watchdog.is_paused():
                self.capture.reset_freeze()
                self._capture_miss_since = None
                self._consecutive_errors = 0
                self.combat.reset_pot_alert()
                self.watchdog.set_active_monitoring(not self.dry_run and not self._waiting_for_initial_focus)
                if not self.dry_run and not self.watchdog.is_stopped():
                    with self._fsm_lock:
                        self.fsm._consecutive_losses = 0
                        self.fsm.set_state(BotState.SEARCH_CAMERA, reason="resumed")
            else:
                self._safety_log.append(detail)
                self.input_ctrl.release_all()
                self.watchdog.set_active_monitoring(False)
                if not self.dry_run:
                    from_fsm_sync = self._syncing_fsm_pause
                    with self._fsm_lock:
                        if not from_fsm_sync:
                            if event.kind != "pause_toggle":
                                self.fsm.safety_pauses += 1
                            reason = (
                                event.message
                                if (
                                    (event.kind == "pause_toggle" and event.message in _FSM_PAUSE_TO_WATCHDOG_KIND)
                                    or (event.kind == "freeze" and event.message in ("capture_lost", "analysis_lost"))
                                )
                                else event.kind
                            )
                            self.fsm.set_state(BotState.PAUSED_SAFETY, reason=reason)

        session_id = self._session_id
        if session_id is not None and (self.watchdog.is_paused() or self.watchdog.is_stopped()):
            model = self.config.yolo_model_path
            try:
                self.storage.log_safety_event(session_id, event.kind, prior_state, detail,
                                              __version__, Path(model).name if model else None)
            except Exception:
                logger.exception("Could not persist safety event")

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            if self._capture_thread is not None and self._capture_thread.is_alive():
                raise RuntimeError("Önceki görüntü yakalama iş parçacığı kapanmadı")
            if self._analysis_thread is not None and self._analysis_thread.is_alive():
                raise RuntimeError("Önceki analiz iş parçacığı kapanmadı")
            self._latest_frame = queue.Queue(maxsize=1)
            self._last_captured_ts = None
            self._received_analysis = False
            self._latest_analysis = queue.Queue(maxsize=1)
            self._live_blacklist = ()
            self._tracker.reset()
            self._tracking_geometry = None
            self._control_geometry = None
            self._stop_event.clear()
            self._last_loop_ts = None
            self._fps = 0.0
            self._safety_log.clear()
            self._prekill_frames.clear()
            self._capture_miss_since = None
            self._last_error = None
            self._consecutive_errors = 0
            self._motion_ref_thumb = None
            self._motion_ref_ts = None
            self.capture.reset_freeze()
            self.combat.reset_pot_alert()
            self.combat.sync_attack_hold(False)
            self.navigator.stop_movement()
            self._session_id = self.storage.start_session(self.mode, self.config.active_map)
            initial_state = BotState.TEST_MODE if self.dry_run else BotState.SEARCH_CAMERA
            with self._fsm_lock:
                self.fsm._consecutive_losses = 0
                self.fsm.set_state(initial_state, reason="started")
            self._waiting_for_initial_focus = not self.dry_run
            self._initial_focus_at = None
            self.watchdog.set_active_monitoring(False)
            self.watchdog.start()
            self._capture_thread = threading.Thread(target=self._capture_loop, name="farmbot-capture", daemon=True)
            self._capture_thread.start()
            self._analysis_thread = threading.Thread(target=self._analysis_loop, name="farmbot-analysis", daemon=True)
            self._analysis_thread.start()
            self._thread = threading.Thread(
                target=self._loop,
                name="farmbot-runner",
                daemon=True,
            )
            self._thread.start()

    def _capture_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                started = time.perf_counter()
                try:
                    captured = self.capture.grab()
                except Exception:
                    logger.exception("Frame capture failed")
                    captured = None
                self._last_captured_ts = captured.ts if captured is not None else None
                _publish_latest(self._latest_frame, (captured, (time.perf_counter() - started) * 1000))
                if captured is None:
                    self._stop_event.wait(0.10)
        finally:
            self.capture.close()

    def _analyze(self, captured: CapturedFrame, capture_ms: float, blacklist: tuple, *, track: bool) -> AnalyzedFrame:
        start = time.perf_counter()
        geom = captured.geometry
        layout = (geom.hwnd, geom.calibration_key)
        if self._hud_geometry != layout:
            self.hud_reader = self._build_hud_reader()
            self._hud_geometry = layout
        hud = self.hud_reader.read(captured.image_bgr, read_text=True)
        ocr_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        old_profile = self.device_mgr.profile
        with self._analysis_lock:
            generation = self._analysis_generation
            min_confidence = self.config.min_target_confidence
            detections = self.detector.detect(
                captured.image_bgr, blacklist_points=blacklist,
                ocr_deadline=captured.ts + _MAX_FRAME_AGE_SEC - 0.15 if track else None,
            )
        performance = self.device_mgr.profile
        if old_profile != performance:
            self.capture.target_fps = performance.fps
            self.hud_reader = self._build_hud_reader()
        if track:
            view_change = max(self.navigator.last_camera_turn_at, self.input_ctrl.last_click_at)
            if self._tracking_geometry != captured.geometry or self._tracking_view_change != view_change:
                self._tracker.reset()
                self._tracking_geometry = captured.geometry
                self._tracking_view_change = view_change
            if captured.ts >= view_change:
                detections = self._tracker.update(detections, captured.ts, min_confidence)
        detect_ms = (time.perf_counter() - start) * 1000
        if track:
            self.device_mgr.refresh_vram()
        if track and self.device_mgr.requested_profile == "auto":
            elapsed_ms = ocr_ms + detect_ms
            self._analysis_ms = .85 * self._analysis_ms + .15 * elapsed_ms if self._analysis_ms else elapsed_ms
            # Prefer the newest frame without oversampling the desktop when OCR/analysis lags.
            self.capture.target_fps = min(performance.fps, max(4, 1_250 / max(1, self._analysis_ms)))
        return AnalyzedFrame(captured, capture_ms, hud, ocr_ms, detections, detect_ms,
                             generation, blacklist)

    def _analysis_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    captured, capture_ms = self._latest_frame.get(timeout=0.20)
                except queue.Empty:
                    continue
                analysis = None
                if captured is None or time.monotonic() - captured.ts > _MAX_FRAME_AGE_SEC:
                    self._tracker.reset()
                else:
                    try:
                        analysis = self._analyze(captured, capture_ms, self._live_blacklist, track=True)
                    except Exception:
                        logger.exception("Frame analysis failed")
                        self._tracker.reset()
                        self._stop_event.wait(0.10)
                _publish_latest(self._latest_analysis, analysis)
        finally:
            self.ocr.close()
            self.device_mgr.close()

    def pause_toggle(self) -> None:
        # Side effects (release_all, reset_freeze, state transition) run once in _on_safety_event.
        self.watchdog.toggle_pause()

    def is_running(self) -> bool:
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    def _loop(self) -> None:
        if self._waiting_for_initial_focus:
            if self.on_update is not None:
                self.on_update({"waiting_for_initial_focus": True})
            while not self._stop_event.is_set() and not self.watchdog.is_stopped():
                if not self.watchdog.is_paused() and self.watchdog.check_window_ready()[0]:
                    self.capture.reset_freeze()
                    self._initial_focus_at = time.monotonic()
                    self._waiting_for_initial_focus = False
                    self.watchdog.set_active_monitoring(True)
                    break
                self._stop_event.wait(0.05)
            if self._waiting_for_initial_focus:
                if self.watchdog.is_stopped() and not self._stop_event.is_set() and self.on_update is not None:
                    self.on_update({"report": self.fsm._report("none")})
                return
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except (DryRunViolationError, SafetyBlockError) as exc:
                logger.warning("Runner blocked by safety/dry-run guard: %s", exc)
                self.input_ctrl.release_all()
                if not self.dry_run and self.watchdog.is_stopped():
                    with self._fsm_lock:
                        self.fsm.set_state(BotState.EMERGENCY_STOP, reason="safety_block")
                    break
            except Exception as exc:
                logger.exception("Unhandled exception in BotRunner loop")
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._consecutive_errors += 1
                self.input_ctrl.release_all()
                if self.on_update is not None:
                    try:
                        self.on_update(
                            {
                                "frame_bgr": None,
                                "hud": None,
                                "detections": [],
                                "report": None,
                                "device": self.device_decision,
                                "fps": self._fps,
                                "exclusions": [],
                                "capture_ms": 0.0,
                                "detect_ms": 0.0,
                                "ocr_ms": 0.0,
                                "error": self._last_error,
                                "last_error": self._last_error,
                                "safety_log": list(self._safety_log),
                                "capture_lost": False,
                                "blacklist_points": [],
                                "player_exclusion_box": None,
                                "safe_playfield_rect": None,
                            }
                        )
                    except Exception as cb_exc:
                        logger.warning("on_update callback failed during error report: %s", cb_exc)
                if (
                    not self.dry_run
                    and self._consecutive_errors >= _MAX_CONSECUTIVE_RUNNER_ERRORS
                    and not self.watchdog.is_paused()
                    and not self.watchdog.is_stopped()
                ):
                    self._syncing_fsm_pause = True
                    try:
                        self.watchdog.pause("pause_toggle", reason=f"runner_errors: {self._last_error}")
                    finally:
                        self._syncing_fsm_pause = False
                    with self._fsm_lock:
                        self.fsm.safety_pauses += 1
                        self.fsm.set_state(BotState.PAUSED_SAFETY, reason="runner_errors")
                backoff = (
                    0.1
                    if self._consecutive_errors <= 1
                    else (0.5 if self._consecutive_errors <= 3 else 2.0)
                )
                self._stop_event.wait(backoff)
                continue
            self._consecutive_errors = 0
            self._stop_event.wait(0.01)

    def _record_outcome(self, frame_bgr: Any, outcome_event: dict[str, Any]) -> None:
        if self.mode != "run" or not outcome_event.get("verified"):
            return

        target = outcome_event.get("target") or {}
        outcome = str(outcome_event.get("outcome", ""))
        session_id = self._session_id
        if session_id is not None:
            rec = {
                "source": target.get("source", ""),
                "label": target.get("label", ""),
                "level": target.get("level"),
                "confidence": target.get("confidence", 0.0),
                "box": target.get("box", []),
                "coords_x": target.get("coords_x"),
                "coords_y": target.get("coords_y"),
                "verified": True,
                "outcome": outcome,
            }
            try:
                self.storage.log_detection(session_id, rec)
            except Exception as exc:
                logger.warning("Failed to log detection outcome (%s): %s", outcome, exc)

        if outcome in ("kill", "target_loss") and self.config.dataset_harvest_enabled:
            sample_frame = self._prekill_frames[-1][0] if self._prekill_frames else frame_bgr
            self._prekill_frames.clear()
            try:
                self.storage.save_dataset_sample(
                    sample_frame,
                    {
                        "map_name": self.config.active_map,
                        "outcome": outcome,
                        "needs_review": True,
                        "target": target,
                    },
                    min_interval_sec=self.config.dataset_min_interval_sec,
                    max_samples=self.config.dataset_max_samples,
                )
            except Exception as exc:
                logger.warning("Failed to save dataset sample: %s", exc)
        elif outcome in ("kill", "target_loss"):
            self._prekill_frames.clear()

    def run_once(self) -> dict[str, Any]:
        streaming = self._analysis_thread is not None
        analysis = None
        if streaming:
            try:
                analysis = self._latest_analysis.get(timeout=0.35)
            except queue.Empty:
                pass
            fresh = analysis is not None and (
                time.monotonic() - analysis.captured.ts <= _MAX_FRAME_AGE_SEC
                and (self._initial_focus_at is None or analysis.captured.ts >= self._initial_focus_at)
            )
            captured = analysis.captured if fresh else None
            capture_ms = analysis.capture_ms if analysis is not None else 0.0
        else:
            t_cap = time.perf_counter()
            captured = self.capture.grab()
            capture_ms = (time.perf_counter() - t_cap) * 1000.0

        now = time.monotonic()
        if captured is None:
            if self._capture_miss_since is None:
                self._capture_miss_since = now
                self.input_ctrl.release_all()
                self._motion_ref_thumb = None
                self._motion_ref_ts = None
            recent_capture = self._last_captured_ts
            failure = "analysis_lost" if streaming and (
                analysis is not None or (
                    recent_capture is not None and now - recent_capture <= _MAX_FRAME_AGE_SEC
                )
            ) else "capture_lost"
            timeout = float(self.config.safety.max_capture_miss_sec)
            if failure == "analysis_lost" and not self._received_analysis:
                warmup_timeout = (
                    _FIRST_YOLO_ANALYSIS_TIMEOUT_SEC
                    if (self.device_mgr.enabled and self.config.farm_mode == "metin")
                    else _FIRST_ANALYSIS_TIMEOUT_SEC
                )
                timeout = max(timeout, warmup_timeout)
            if (
                not self.dry_run
                and now - self._capture_miss_since >= timeout
            ):
                if not self.watchdog.is_paused() and not self.watchdog.is_stopped():
                    logger.warning("Frame stream unavailable: %s (%.2fs)", failure, now - self._capture_miss_since)
                    self.watchdog.pause("freeze", reason=failure)
            pause_kind, pause_reason = self.watchdog.last_pause_detail()
            if pause_kind == "freeze" and pause_reason in ("capture_lost", "analysis_lost"):
                self._last_error = pause_reason
            payload: dict[str, Any] = {
                "frame_bgr": None,
                "hud": None,
                "detections": [],
                "report": None,
                "device": self.device_decision,
                "fps": self._fps,
                "exclusions": [],
                "capture_ms": capture_ms,
                "detect_ms": 0.0,
                "ocr_ms": 0.0,
                "capture_lost": self._last_error == "capture_lost",
                "analysis_lost": self._last_error == "analysis_lost",
                "error": self._last_error,
                "last_error": self._last_error,
                "safety_log": list(self._safety_log),
                "blacklist_points": [],
                "player_exclusion_box": None,
                "safe_playfield_rect": None,
            }
            if self.on_update is not None:
                self.on_update(payload)
            return payload

        self._capture_miss_since = None
        self._received_analysis = True
        self._last_error = None
        frame = captured.image_bgr
        height, width = frame.shape[:2]
        self.navigator.frame_size = (width, height)

        if analysis is None:
            with self._fsm_lock:
                blacklist = tuple(self.fsm.blacklist_points(now))
            analysis = self._analyze(captured, capture_ms, blacklist, track=False)
        hud, ocr_ms = analysis.hud, analysis.ocr_ms
        detections, detect_ms = analysis.detections, analysis.detect_ms
        blacklist = list(analysis.blacklist)

        # In mode="test" (dry_run=True), never require foreground focus.
        if not self.dry_run:
            if self.watchdog.is_stopped():
                with self._fsm_lock:
                    self.fsm.set_state(BotState.EMERGENCY_STOP, reason="emergency_stop")
            elif self.watchdog.is_paused():
                with self._fsm_lock:
                    if self.fsm.state != BotState.PAUSED_SAFETY:
                        pause_kind, pause_msg = self.watchdog.last_pause_detail()
                        reason = (
                            pause_msg
                            if (
                                (pause_kind == "pause_toggle" and pause_msg in _FSM_PAUSE_TO_WATCHDOG_KIND)
                                or (pause_kind == "freeze" and pause_msg in ("capture_lost", "analysis_lost"))
                            )
                            else (pause_kind or "paused")
                        )
                        self.fsm.set_state(BotState.PAUSED_SAFETY, reason=reason)
        else:
            with self._fsm_lock:
                if self.fsm.state != BotState.TEST_MODE:
                    self.fsm.set_state(BotState.TEST_MODE, reason="test_mode")

        frozen = captured.frozen if streaming else self.capture.is_frozen(captured.ts)
        exclusions = self.profile.resolved_exclusions(width, height)
        player_box_fn = getattr(self.profile, "player_exclusion_box", None)
        player_box = player_box_fn(width, height) if callable(player_box_fn) else None
        safe_rect_fn = getattr(self.profile, "safe_playfield_rect", None)
        safe_rect = safe_rect_fn(width, height) if callable(safe_rect_fn) else None

        motion_score: float | None = None
        with self._fsm_lock:
            tracking_movement = not self.dry_run and (
                self.fsm.state in (BotState.SEARCH_PATROL, BotState.APPROACH_SELECT, BotState.VERIFY_TARGET)
                or (
                    self.fsm.state == BotState.ATTACKING
                    and self.fsm.reason == "approaching_no_damage"
                )
            )
        if tracking_movement:
            motion_exclusions = list(exclusions)
            if player_box is not None:
                motion_exclusions.append(player_box)
            thumb, mask = prepare_world_motion_thumb(frame, motion_exclusions)
            if (
                self._motion_ref_thumb is None
                or self._motion_ref_ts is None
                or self._motion_ref_thumb.shape != thumb.shape
            ):
                self._motion_ref_thumb = thumb
                self._motion_ref_ts = now
            elif (now - self._motion_ref_ts) >= 0.35:
                motion_score = compute_world_motion_score(self._motion_ref_thumb, thumb, mask)
                self._motion_ref_thumb = thumb
                self._motion_ref_ts = now
        else:
            self._motion_ref_thumb = None
            self._motion_ref_ts = None

        with self._fsm_lock:
            frame_age = time.monotonic() - captured.ts
            hard_stale = streaming and not self.dry_run and (
                frame_age > _MAX_FRAME_AGE_SEC or not captured.geometry.foreground
                or self.window.geometry() != captured.geometry or self._stop_event.is_set()
            )
            geometry = captured.geometry
            layout = (geometry.hwnd, geometry.calibration_key)
            layout_changed = False
            if not hard_stale and layout != self._control_geometry:
                layout_changed = self._control_geometry is not None
                self._control_geometry = layout
                if layout_changed:
                    self.input_ctrl.release_all()
                    self.fsm.reset_client_geometry()
                    self._live_blacklist = ()
                    self._prekill_frames.clear()
                    self._motion_ref_thumb = self._motion_ref_ts = None
            soft_stale = streaming and not self.dry_run and (
                analysis.generation != self._analysis_generation
                or analysis.blacklist != self._live_blacklist
                or captured.ts < max(self.navigator.last_camera_turn_at, self.input_ctrl.last_click_at)
            )
            stale = hard_stale or soft_stale or layout_changed
            if stale:
                if hard_stale:
                    self.input_ctrl.release_all()
                report = None
            else:
                if self.config.dataset_harvest_enabled and hud.target_present and (
                    hud.target_hp_pct is None or hud.target_hp_pct > 15.0
                ):
                    byte_budget = max(16, min(64, self.device_mgr.available_ram_mb // 32)) * 1024 ** 2
                    limit = min(self.device_mgr.profile.history_frames, max(1, byte_budget // frame.nbytes))
                    while len(self._prekill_frames) >= limit:
                        self._prekill_frames.popleft()
                    self._prekill_frames.append((frame, detections))
                if streaming:
                    self.input_ctrl.target_frame = (captured.geometry, captured.ts + _MAX_FRAME_AGE_SEC)
                try:
                    report = self.fsm.step(
                        hud, detections, (width, height), now=now, frozen=frozen,
                        motion_score=motion_score,
                    )
                finally:
                    self.input_ctrl.target_frame = None
                self._live_blacklist = tuple(self.fsm.blacklist_points(now))

        if (
            report is not None and not self.dry_run
            and report.state == BotState.PAUSED_SAFETY
            and report.reason in _FSM_PAUSE_TO_WATCHDOG_KIND
        ):
            self.input_ctrl.release_all()
            if not self.watchdog.is_paused() and not self.watchdog.is_stopped():
                wd_kind = _FSM_PAUSE_TO_WATCHDOG_KIND[report.reason]
                self._syncing_fsm_pause = True
                try:
                    self.watchdog.pause(wd_kind, reason=report.reason)
                finally:
                    self._syncing_fsm_pause = False

        if report is not None and report.outcome_event:
            self._record_outcome(frame, report.outcome_event)

        if self._last_loop_ts is not None:
            dt = now - self._last_loop_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps <= 0.0 else (0.8 * self._fps + 0.2 * inst_fps)
        self._last_loop_ts = now

        payload = {
            "frame_bgr": frame,
            "geometry": captured.geometry,
            "performance": self.device_mgr.profile,
            "capture_target_fps": self.capture.target_fps,
            "hud": hud,
            "detections": detections,
            "report": report,
            "device": self.device_decision,
            "fps": self._fps,
            "exclusions": exclusions,
            "capture_ms": capture_ms,
            "detect_ms": detect_ms,
            "ocr_ms": ocr_ms,
            "frame_age_ms": round(frame_age * 1000, 2) if streaming else None,
            "capture_lost": False,
            "error": "stale_frame" if stale else self._last_error,
            "last_error": self._last_error,
            "safety_log": list(self._safety_log),
            "blacklist_points": blacklist,
            "player_exclusion_box": player_box,
            "safe_playfield_rect": safe_rect,
        }
        if self.on_update is not None:
            self.on_update(payload)
        return payload

    def stop(self) -> None:
        self._stop_event.set()
        self.input_ctrl.release_all()
        self.watchdog.set_active_monitoring(False)
        with self._lock:
            thread = self._thread
            capture_thread = self._capture_thread
            analysis_thread = self._analysis_thread
            session_id = self._session_id
            self._session_id = None

        thread_alive = False
        if capture_thread is not None and capture_thread is not threading.current_thread():
            capture_thread.join(timeout=0.5)
        if analysis_thread is not None and analysis_thread is not threading.current_thread():
            analysis_thread.join(timeout=0.5)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
            thread_alive = thread.is_alive()
            if thread_alive:
                logger.warning(
                    "BotRunner thread did not exit within 2.0s; skipping ocr/capture close"
                )

        try:
            self.input_ctrl.release_all()
        finally:
            try:
                self.watchdog.stop()
            finally:
                try:
                    if analysis_thread is None and not thread_alive:
                        self.ocr.close()
                        self.device_mgr.close()
                finally:
                    try:
                        if capture_thread is None and not thread_alive:
                            self.capture.close()
                    finally:
                        self._prekill_frames.clear()
                        if session_id is not None:
                            try:
                                tail_notes = list(self._safety_log)[-8:]
                                with self._fsm_lock:
                                    kills = self.fsm.kills
                                    target_losses = self.fsm.target_losses
                                    stuck_count = self.fsm.stuck_count
                                    safety_pauses = self.fsm.safety_pauses
                                    fsm_reason = self.fsm.reason or ""
                                self.storage.end_session(
                                    session_id,
                                    {
                                        "kills": kills,
                                        "target_losses": target_losses,
                                        "stuck_count": stuck_count,
                                        "safety_pauses": safety_pauses,
                                        "notes": " | ".join(tail_notes)
                                        if tail_notes
                                        else fsm_reason,
                                    },
                                )
                            except Exception as exc:
                                logger.warning("Failed to end session %s: %s", session_id, exc)
                        with self._fsm_lock:
                            if self.fsm.state != BotState.EMERGENCY_STOP:
                                self.fsm.set_state(BotState.IDLE, reason="stopped")
