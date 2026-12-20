"""Discover, benchmark and operate the configured detection model."""
from __future__ import annotations

import importlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PureWindowsPath
from statistics import median
from typing import Any, Literal

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
ProfileName = Literal["auto", "low", "balanced", "high"]
PROFILES = ("auto", "low", "balanced", "high")


@dataclass(frozen=True)
class PerformanceProfile:
    name: str
    fps: int
    image_size: int
    detection_pixels: int
    threads: int
    history_frames: int
    coords_interval: float
    chat_interval: float
    training_batch: int


PROFILES_BY_NAME = {
    "low": PerformanceProfile("low", 6, 320, 1_400_000, 2, 1, .65, 1.6, 2),
    "balanced": PerformanceProfile("balanced", 10, 480, 2_100_000, 4, 2, .45, 1.25, 4),
    "high": PerformanceProfile("high", 15, 640, 4_000_000, 6, 3, .35, 1.0, 8),
}


@dataclass(frozen=True)
class DeviceDecision:
    mode: str
    yolo_device: str
    ocr_gpu: bool = False
    free_vram_mb: int = 0
    total_vram_mb: int = 0
    warning: str | None = None


def resolve_model_path(value: str | None, data_dir: Path) -> Path | None:
    if not value:
        return None
    try:
        path = Path(value.replace("\\", "/")).expanduser()
    except RuntimeError:
        return None
    if path.is_absolute() and path.is_file():
        return path.resolve()
    if path.is_absolute() or PureWindowsPath(value).drive:
        # Recover an absolute model path from an older checkout or settings file.
        candidates = (data_dir / "models" / path.name, REPO_ROOT / "models" / path.name)
    else:
        candidates = (data_dir / path, REPO_ROOT / path)
    return next((entry.resolve() for entry in candidates if entry.is_file()), None)


def windows_adapters() -> list[dict]:
    if sys.platform != "win32" or not shutil.which("powershell.exe"):
        return []
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
             "Get-CimInstance Win32_VideoController | "
             "Select-Object Name,PNPDeviceID,DriverVersion,ConfigManagerErrorCode | "
             "ConvertTo-Json -Compress"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=5,
            check=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        adapters = json.loads(result.stdout or "[]")
        return adapters if isinstance(adapters, list) else [adapters]
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.info("Windows ekran kartı envanteri okunamadı", exc_info=True)
        return []


def display_inventory() -> list[dict]:
    if sys.platform != "win32":
        return []
    try:
        import mss

        with mss.mss() as capture:
            return [dict(monitor) for monitor in capture.monitors[1:]]
    except Exception as exc:
        logger.warning("Monitör envanteri okunamadı: %s", exc)
        return []


def dependency_checks() -> dict[str, str]:
    checks = {
        "os": "Windows" if sys.platform == "win32" else "Windows yakalama ve giriş bu işletim sisteminde kullanılamıyor.",
        "python": platform.python_version(),
    }
    for name in ("tkinter", "cv2", "mss", "numpy", "PIL", "psutil", "torch", "torchvision",
                 "ultralytics", "easyocr", "onnx", "onnxruntime"):
        try:
            module = importlib.import_module(name)
            checks[name] = getattr(module, "__version__", "yüklendi")
        except Exception as exc:
            checks[name] = f"Kullanılamıyor ({exc})"
    checks["powershell"] = shutil.which("powershell.exe") or "Windows OCR için PowerShell bulunamadı."
    return checks


class HardwareCompatibilityManager:
    def __init__(self, requested_profile: ProfileName = "auto") -> None:
        self.requested_profile = requested_profile
        self.cores = os.cpu_count() or 1
        self.ram_mb = 0
        self.available_ram_mb = 0
        try:
            import psutil
        except ImportError:
            pass
        else:
            memory = psutil.virtual_memory()
            self.ram_mb = memory.total // (1024 ** 2)
            self.available_ram_mb = memory.available // (1024 ** 2)
            try:
                self.cores = len(psutil.Process().cpu_affinity()) or self.cores
            except (AttributeError, OSError, psutil.Error):
                pass
        self.profile = self._profile_for(requested_profile if requested_profile != "auto" else "balanced")
        self.attempts: list[dict[str, Any]] = []
        self.decision = DeviceDecision("opencv", "cpu")
        self._candidates: list[tuple[str, Any]] = []
        self._active = None
        self._weights: Path | None = None
        self._lightweight: Path | None = None
        self._next_vram_poll = 0.0


    def _profile_for(self, name: str) -> PerformanceProfile:
        profile = PROFILES_BY_NAME[name]
        return replace(profile, threads=min(profile.threads, max(1, self.cores - 1)))

    def _auto_profile(self, elapsed_ms: float, free_mb: int = 0) -> PerformanceProfile:
        if elapsed_ms >= 105 or self.cores <= 2 or 0 < self.available_ram_mb < 2200 or 0 < free_mb < 550:
            return self._profile_for("low")
        if elapsed_ms <= 45 and self.cores >= 6 and self.available_ram_mb >= 4000:
            return self._profile_for("high")
        return self._profile_for("balanced")

    def _apply_threads(self) -> None:
        import cv2

        cv2.setNumThreads(self.profile.threads)
        try:
            import torch

            torch.set_num_threads(self.profile.threads)
        except Exception as exc:
            logger.debug('PyTorch iş parçacıkları yapılandırılamadı: %s', exc)

    def prepare(self, weights: Path | None, lightweight: Path | None = None, *,
                missing_model: bool = False, verify_alternatives: bool = False) -> None:
        import cv2
        import numpy as np

        from farmbot.vision.yolo_runtime import DirectMLModel, TorchModel

        self._weights, self._lightweight = weights, lightweight
        self._apply_threads()
        # Use a deterministic, non-uniform input. No capture or input injection is needed.
        image = np.random.default_rng(21).integers(0, 256, (540, 960, 3), dtype=np.uint8)
        visual_ms = self._measure(lambda: cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        self.attempts.append({"backend": "opencv", "status": "ok", "ms": round(visual_ms, 2)})
        if weights is None:
            if self.requested_profile == "auto":
                self.profile = self._auto_profile(visual_ms)
                self._apply_threads()
            if missing_model:
                self.decision = DeviceDecision("opencv", "cpu", warning="YOLO ağırlıkları bulunamadı; OCR ve OpenCV etkin.")
            return

        try:
            import torch

            cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception as exc:
            cuda_count = 0
            self.attempts.append({"backend": "cuda", "status": "unavailable", "detail": str(exc)})
        if not cuda_count and not any(row["backend"] == "cuda" for row in self.attempts):
            self.attempts.append({"backend": "cuda", "status": "unavailable",
                                  "detail": "PyTorch CUDA cihazı görmüyor."})
        cuda_devices = []
        for index in range(cuda_count):
            try:
                free, total = torch.cuda.mem_get_info(index)
                cuda_devices.append((free, total, index))
            except Exception:
                # Still attempt actual inference when a driver cannot report memory.
                cuda_devices.append((0, 0, index))
        for free, total, index in sorted(cuda_devices, reverse=True):
            device = f"cuda:{index}"
            self._candidates.append((device, lambda path, size, d=device, f=free, t=total:
                                     TorchModel(path, size, d, f, t)))

        if sys.platform == "win32":
            try:
                import onnxruntime as ort

                if "DmlExecutionProvider" not in ort.get_available_providers():
                    raise RuntimeError("DmlExecutionProvider bulunamadı.")
                # DXGI uses contiguous indices. Enumeration stops at the first invalid index.
                from farmbot.vision.yolo_runtime import dxgi_adapter_count

                adapter_count = dxgi_adapter_count()
                if not adapter_count:
                    raise RuntimeError("DXGI bağdaştırıcısı bulunamadı.")
                for index in range(adapter_count):
                    self._candidates.append((f"directml:{index}", lambda path, size, i=index:
                                             DirectMLModel(path, size, i)))
            except Exception as exc:
                self.attempts.append({"backend": "directml", "status": "unavailable", "detail": str(exc)})
        else:
            self.attempts.append({"backend": "directml", "status": "unavailable", "detail": "Windows gerekli."})
        self._candidates.append(("cpu", lambda path, size: TorchModel(path, size, "cpu")))
        self._activate_next(image)
        if verify_alternatives:
            self._verify_alternatives(image)

    def _verify_alternatives(self, image) -> None:
        weights = self._lightweight if self.profile.name == "low" and self._lightweight else self._weights
        for name, factory in self._candidates:
            backend = None
            try:
                backend = factory(weights, self.profile.image_size)
                elapsed_ms = self._measure(lambda: backend.predict(image))
                self.attempts.append({"backend": name, "status": "ok", "ms": round(elapsed_ms, 2),
                                      "image_size": self.profile.image_size, "model": backend.path.name,
                                      "adapter": backend.adapter})
            except Exception as exc:
                self.attempts.append({"backend": name, "status": "failed", "detail": str(exc)})
            finally:
                if backend is not None:
                    backend.close()

    @staticmethod
    def _measure(operation) -> float:
        operation()
        timings = []
        for _ in range(3):
            start = time.perf_counter()
            operation()
            timings.append((time.perf_counter() - start) * 1000)
        return median(timings)

    def _activate_next(self, image, previous: str | None = None) -> None:
        while self._candidates:
            name, factory = self._candidates.pop(0)
            backend = None
            try:
                probe = self._profile_for("balanced") if self.requested_profile == "auto" else self.profile
                if previous and self.requested_profile == "auto":
                    probe = self._profile_for("low")
                weights = self._lightweight if probe.name == "low" and self._lightweight else self._weights
                backend = factory(weights, probe.image_size)
                elapsed_ms = self._measure(lambda: backend.predict(image))
                profile = probe
                if self.requested_profile == "auto":
                    profile = self._auto_profile(elapsed_ms, backend.free_vram_mb)
                    selected_weights = self._lightweight if profile.name == "low" and self._lightweight else self._weights
                    if profile.image_size != probe.image_size or selected_weights != weights:
                        backend.close()
                        backend = factory(selected_weights, profile.image_size)
                        try:
                            elapsed_ms = self._measure(lambda: backend.predict(image))
                        except Exception:
                            backend.close()
                            backend = factory(weights, probe.image_size)
                            elapsed_ms = self._measure(lambda: backend.predict(image))
                            profile = probe
                        if profile.name == "high" and elapsed_ms > 65:
                            backend.close()
                            profile = probe
                            backend = factory(weights, probe.image_size)
                            elapsed_ms = self._measure(lambda: backend.predict(image))
                self.profile = profile
                self._apply_threads()
                self._active = backend
                self.attempts.append({"backend": name, "status": "ok", "ms": round(elapsed_ms, 2),
                                      "image_size": profile.image_size, "model": backend.path.name,
                                      "adapter": backend.adapter})
                mode = name.split(":")[0]
                failed = [row["backend"] for row in self.attempts if row["status"] == "failed"]
                prior = previous or ", ".join(dict.fromkeys(failed))
                warning = f"{prior} başarısız; {name} etkin." if prior else None
                self.decision = DeviceDecision(mode, name, False, backend.free_vram_mb,
                                               backend.total_vram_mb, warning)
                return
            except Exception as exc:
                if backend is not None:
                    backend.close()
                self.attempts.append({"backend": name, "status": "failed", "detail": str(exc)})
                logger.warning("YOLO backend %s başarısız: %s", name, exc)
        self.decision = DeviceDecision("opencv", "cpu", warning="YOLO çıkarımı kullanılamıyor; OCR ve OpenCV etkin.")

    @property
    def enabled(self) -> bool:
        return self._active is not None

    def predict(self, image) -> list:
        while self._active is not None:
            try:
                return self._active.predict(image)
            except Exception as exc:
                previous = self.decision.yolo_device
                self.attempts.append({"backend": previous, "status": "runtime_failure", "detail": str(exc)})
                logger.warning("YOLO %s çalışma hatası: %s", previous, exc)
                self._active.close()
                self._active = None
                self._activate_next(image, previous)
        return []

    def refresh_vram(self) -> None:
        now = time.monotonic()
        if self.decision.mode != "cuda" or now < self._next_vram_poll:
            return
        self._next_vram_poll = now + 1.0
        try:
            import torch

            free, total = torch.cuda.mem_get_info(self.decision.yolo_device)
            self.decision = replace(self.decision, free_vram_mb=free // (1024 ** 2),
                                    total_vram_mb=total // (1024 ** 2))
        except Exception:
            logger.debug("CUDA bellek ölçümü alınamadı", exc_info=True)

    def report(self, *, inventory: bool = False, checks: dict | None = None) -> dict:
        requested = self.requested_profile
        training_device = self.decision.yolo_device if self.decision.mode == "cuda" else "cpu"
        training_batch = self.profile.training_batch
        if training_device == "cpu":
            training_batch = min(training_batch, 4)
        elif self.decision.free_vram_mb < 2000:
            training_batch = min(training_batch, 2)
        report = {
            "cpu": platform.processor() or platform.machine(),
            "logical_cpus": self.cores, "ram_mb": self.ram_mb,
            "available_ram_mb": self.available_ram_mb,
            "requested_profile": requested, "profile": asdict(self.profile),
            "decision": asdict(self.decision), "attempts": list(self.attempts),
            "training": {"device": training_device, "batch": training_batch,
                         "workers": min(self.profile.threads, 4), "imgsz": self.profile.image_size},
        }
        if inventory:
            report["adapters"] = windows_adapters()
            report["monitors"] = display_inventory()
            report["dependencies"] = checks if checks is not None else dependency_checks()
            from farmbot.vision.ocr import probe_windows_ocr

            report["windows_ocr"] = probe_windows_ocr()
            try:
                import torch

                report["pytorch_cuda_runtime"] = torch.version.cuda
            except Exception:
                report["pytorch_cuda_runtime"] = None
        return report

    def close(self) -> None:
        if self._active is not None:
            self._active.close()
            self._active = None
        self._candidates.clear()
