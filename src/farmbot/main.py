from __future__ import annotations

import argparse
import ctypes
from contextlib import redirect_stdout
import importlib
import os
import json
import logging
import sys
from pathlib import Path
from typing import Any

from farmbot.config import AppConfig
from farmbot.logging_setup import configure_logging, install_exception_hooks
from farmbot.safety import canonical_key_name, vk_code_for_key
from farmbot.storage import FarmbotStorage
from farmbot.window import Alfa2Window, _ensure_dpi_awareness_once

logger = logging.getLogger("farmbot.main")

_ERROR_ACCESS_DENIED = 5
_ERROR_ALREADY_EXISTS = 183


class SingleInstanceLock:
    """Handle owning a Win32 named mutex (or no-op on non-Windows)."""

    def __init__(self, handle: int | None, name: str = "") -> None:
        self._handle: int | None = handle
        self.name = name

    def release(self) -> None:
        if self._handle is None:
            return
        handle = self._handle
        self._handle = None
        if sys.platform == "win32":
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                kernel32.CloseHandle.restype = ctypes.c_int
                kernel32.CloseHandle(ctypes.c_void_p(handle))
            except Exception:
                pass

    def __enter__(self) -> SingleInstanceLock:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def acquire_single_instance_lock(
    name: str = "Global\\Alfa2FarmbotSingleInstance",
) -> SingleInstanceLock | None:
    """Acquire a Windows single-instance named mutex.

    Returns a lock handle on success, or ``None`` if another instance already holds it.
    Falls back to ``Local\\...`` when ``Global\\...`` fails with access denied.
    """
    if sys.platform != "win32":
        return SingleInstanceLock(None, name=name)

    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    target_name = name
    handle = kernel32.CreateMutexW(None, False, target_name)
    err = ctypes.get_last_error()

    if not handle and err == _ERROR_ACCESS_DENIED and target_name.startswith("Global\\"):
        target_name = "Local\\" + target_name[len("Global\\") :]
        handle = kernel32.CreateMutexW(None, False, target_name)
        err = ctypes.get_last_error()

    if not handle:
        logger.warning("Could not create single-instance mutex %r (err=%s); continuing", target_name, err)
        return SingleInstanceLock(None, name=target_name)

    if err == _ERROR_ALREADY_EXISTS:
        try:
            kernel32.CloseHandle(handle)
        except Exception:
            pass
        return None

    return SingleInstanceLock(int(handle), name=target_name)


def run_preflight_checks(config: AppConfig, window: Alfa2Window) -> list[str]:
    """Run pure preflight checks before launching live bot control."""
    issues: list[str] = []

    geom = window.geometry()
    if geom is None:
        issues.append("Alfa2 penceresi bulunamadı.")
    elif geom.minimized:
        issues.append("Alfa2 penceresi simge durumunda (küçültülmüş).")
    elif geom.width <= 0 or geom.height <= 0:
        issues.append("Alfa2 pencere boyutu geçersiz (0x0).")
    if not any(rule.enabled for rule in config.active_target_rules()):
        issues.append("Etkin hedef kuralı bulunmuyor (en az 1 aktif kural gerekli).")

    stop_key_ok = False
    pause_key_ok = False
    stop_canon = ""
    pause_canon = ""
    try:
        vk_code_for_key(config.safety.emergency_stop_key)
        stop_canon = canonical_key_name(config.safety.emergency_stop_key)
        stop_key_ok = True
    except ValueError as exc:
        issues.append(f"Acil durdurma tuşu geçersiz: {exc}")

    try:
        vk_code_for_key(config.safety.pause_key)
        pause_canon = canonical_key_name(config.safety.pause_key)
        pause_key_ok = True
    except ValueError as exc:
        issues.append(f"Duraklatma tuşu geçersiz: {exc}")

    if stop_key_ok and pause_key_ok and stop_canon == pause_canon:
        issues.append(
            f"Acil durdurma ve duraklatma tuşları aynı olamaz ({stop_canon})."
        )

    return issues


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Alfa2 Metin Farmbot")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--test-mode",
        action="store_true",
        help="Salt okunur Test Modunda başlat (dry_run=True).",
    )
    mode_group.add_argument(
        "--calibrate",
        action="store_true",
        help="Arayüzü doğrudan Kalibrasyon sekmesinde aç.",
    )
    mode_group.add_argument(
        "--probe-once",
        action="store_true",
        help="Tek bir salt-okunur yakalama + HUD + tespit + overlay döngüsü çalıştır ve çık.",
    )
    mode_group.add_argument("--hardware-check", action="store_true",
                            help="Donanım, paketler ve model çıkarımını giriş göndermeden doğrula.")
    mode_group.add_argument("--export-learning", type=Path, metavar="KLASÖR",
                            help="Model, veri ve deneyim geçmişini yeni bir veri klasörüne kopyala.")
    mode_group.add_argument("--train-dataset", type=Path, metavar="KLASÖR",
                            help="Onaylı veri seti sürümünden yeni ağırlıklar eğit.")
    parser.add_argument("--epochs", type=int, default=20, help="Eğitim epoch sayısı.")
    parser.add_argument(
        "--snapshot-out",
        type=str,
        default=None,
        help="--probe-once için tam çıktı PNG yolu.",
    )
    parser.add_argument(
        "--live-frames",
        type=int,
        default=1,
        help="--probe-once modunda okunacak kare sayısı (varsayılan: 1).",
    )
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help="Tek-örnek kilidini atla ve birden fazla GUI örneğine izin ver.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data"),
        help="Konfigürasyon, veritabanı ve kayıt dizini.",
    )
    return parser


def _save_snapshot_path(image_bgr: Any, out_path: Path) -> Path:
    from farmbot.vision.overlay import save_overlay_png

    saved = save_overlay_png(image_bgr, out_path.parent, prefix=out_path.stem or "probe")
    if saved != out_path:
        saved.replace(out_path)
    return out_path


def _run_probe(args: argparse.Namespace) -> int:
    from farmbot.runner import BotRunner
    from farmbot.vision.overlay import render_overlay, save_overlay_png

    data_dir = Path(args.data_dir)
    frame_count = int(args.live_frames)

    try:
        with FarmbotStorage(data_dir) as store:
            cfg = store.load_config()
            runner = BotRunner(cfg, store, mode="test")
            try:
                payload: dict[str, Any] = {}
                for _ in range(frame_count):
                    payload = runner.run_once()
            finally:
                runner.stop()

        frame = payload.get("frame_bgr")
        hud = payload.get("hud")
        detections = payload.get("detections") or []
        report = payload.get("report")
        device = payload.get("device")
        fps = float(payload.get("fps") or 0.0)
        exclusions = payload.get("exclusions") or []
        device_warning = getattr(device, "warning", None) if device is not None else None

        if frame is None or hud is None:
            summary = {
                "ok": False,
                "error": "Alfa2 window missing or minimized",
                "device_warning": device_warning,
                "capture_ms": round(float(payload.get("capture_ms") or 0.0), 2),
            }
            print(json.dumps(summary, ensure_ascii=False))
            return 2

        state_str = report.state.value if report is not None else "test_mode"
        planned_action = report.planned_action if report is not None else "none"

        overlay_bgr = render_overlay(
            frame_bgr=frame,
            hud=hud,
            detections=detections,
            state=state_str,
            planned_action=planned_action,
            device=device,
            fps=fps,
            exclusions=exclusions,
            blacklist_points=payload.get("blacklist_points") or (),
            player_exclusion_box=payload.get("player_exclusion_box"),
            safe_playfield_rect=payload.get("safe_playfield_rect"),
            capture_ms=payload.get("capture_ms"),
            ocr_ms=payload.get("ocr_ms"),
            detect_ms=payload.get("detect_ms"),
        )

        if args.snapshot_out:
            saved_path = _save_snapshot_path(overlay_bgr, Path(args.snapshot_out))
        else:
            saved_path = save_overlay_png(overlay_bgr, data_dir / "captures", prefix="probe")

        accepted_count = sum(1 for d in detections if d.accepted)
        summary = {
            "ok": True,
            "state": state_str,
            "planned_action": planned_action,
            "coords": list(hud.coords) if hud.coords is not None else None,
            "player_hp_pct": hud.player_hp_pct,
            "player_sp_pct": hud.player_sp_pct,
            "target_present": hud.target_present,
            "target_hp_pct": hud.target_hp_pct,
            "target_raw_name": hud.target_raw_name,
            "captcha_signal": hud.captcha_signal,
            "detections_total": len(detections),
            "detections_accepted": accepted_count,
            "device_warning": device_warning,
            "device": {
                "mode": device.mode if device is not None else "cpu",
                "yolo_device": device.yolo_device if device is not None else "cpu",
                "ocr_gpu": device.ocr_gpu if device is not None else False,
                "free_vram_mb": device.free_vram_mb if device is not None else 0,
                "total_vram_mb": device.total_vram_mb if device is not None else 0,
            },
            "fps": round(fps, 2),
            "capture_ms": round(float(payload.get("capture_ms") or 0.0), 2),
            "ocr_ms": round(float(payload.get("ocr_ms") or 0.0), 2),
            "detect_ms": round(float(payload.get("detect_ms") or 0.0), 2),
            "snapshot_path": str(saved_path),
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except Exception as exc:
        logger.exception("Probe failed")
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def _hardware_check(data_dir: Path) -> int:
    from farmbot.vision.device import HardwareCompatibilityManager, dependency_checks, resolve_model_path

    manager = None
    with redirect_stdout(sys.stderr):
        checks = dependency_checks()
        try:
            with FarmbotStorage(data_dir) as storage:
                config = storage.load_config()
                weights = resolve_model_path(config.yolo_model_path, data_dir)
                if weights is None and not config.yolo_model_path:
                    weights = resolve_model_path("models/metin_yolo_best.pt", data_dir)
                lightweight = resolve_model_path(config.lightweight_model_path, data_dir)
                manager = HardwareCompatibilityManager(storage.load_machine_settings().get("profile", "auto"))
                manager.prepare(weights, lightweight, missing_model=weights is None, verify_alternatives=True)
                result = manager.report(inventory=True, checks=checks)
                result["ok"] = manager.enabled
        except Exception as exc:
            result = {"ok": False, "error": str(exc), "dependencies": checks}
        finally:
            if manager is not None:
                manager.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if int(args.live_frames) <= 0:
        parser.error("--live-frames pozitif bir tam sayı olmalıdır (> 0).")

    if args.epochs <= 0:
        parser.error("--epochs pozitif olmalıdır.")

    data_dir = Path(args.data_dir).expanduser().resolve()
    args.data_dir = data_dir
    _ensure_dpi_awareness_once()
    os.environ.setdefault("EASYOCR_MODULE_PATH", str(data_dir / ".cache" / "easyocr"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(data_dir / ".cache" / "ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    configure_logging(data_dir)
    install_exception_hooks("farmbot")

    if args.hardware_check:
        return _hardware_check(data_dir)
    if args.export_learning or args.train_dataset:
        from farmbot.learning import export_learning, train_reviewed_dataset

        try:
            with FarmbotStorage(data_dir) as storage:
                output = (export_learning(storage, args.export_learning) if args.export_learning
                          else train_reviewed_dataset(storage, args.train_dataset, args.epochs))
            print(output)
            return 0
        except Exception as exc:
            logger.exception("İşlem başarısız")
            print(str(exc), file=sys.stderr)
            return 1

    if sys.platform != "win32":
        print("Canlı pencere yakalama ve giriş için Windows gerekli. --hardware-check çevrimdışı çalışır.",
              file=sys.stderr)
        return 1

    for module in ("cv2", "numpy", "mss", "psutil", "PIL", "tkinter"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            message = f"{module} yüklenemedi ({exc}). scripts\\setup_deps.ps1 ile kurulumu doğrulayın."
            logger.error(message)
            print(message, file=sys.stderr)
            return 1

    if args.probe_once:
        return _run_probe(args)

    lock: SingleInstanceLock | None = None
    if not args.allow_multiple:
        lock = acquire_single_instance_lock()
        if lock is None:
            msg = (
                "Alfa2 Farmbot zaten çalışıyor. Birden fazla örnek açmak için "
                "--allow-multiple kullanın."
            )
            logger.warning("%s", msg)
            print(msg, file=sys.stderr)
            return 1

    try:
        from farmbot.gui import FarmbotGUI

        start_mode = "calibrate" if args.calibrate else ("test" if args.test_mode else "idle")
        with FarmbotStorage(data_dir) as store:
            recovered = store.recover_orphaned_sessions()
            if recovered:
                logger.info("Recovered %d orphaned session(s) after prior shutdown", recovered)
            gui = FarmbotGUI(store, start_mode=start_mode)
            gui.run()
    finally:
        if lock is not None:
            lock.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
