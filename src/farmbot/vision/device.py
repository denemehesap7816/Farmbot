from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

DeviceMode = Literal["cuda", "cuda_limited", "cpu"]


@dataclass(frozen=True)
class DeviceDecision:
    mode: DeviceMode
    yolo_device: str
    ocr_gpu: bool
    free_vram_mb: int
    total_vram_mb: int
    warning: str | None


def _probe_nvidia_smi() -> tuple[int, int]:
    try:
        extra_kwargs = {}
        if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            extra_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **extra_kwargs,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return (0, 0)
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            return (0, 0)
        return (int(float(parts[0])), int(float(parts[1])))
    except Exception:
        return (0, 0)


class DeviceManager:
    def __init__(
        self,
        _vram_probe: Callable[[], tuple[int, int]] | None = None,
        cuda_ok: bool | None = None,
    ) -> None:
        self._vram_probe = _vram_probe
        self._cuda_ok = cuda_ok

    def _is_cuda_available(self) -> bool:
        if self._cuda_ok is not None:
            return bool(self._cuda_ok)
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def probe_vram(self) -> tuple[int, int]:
        """Return (free_mb, total_mb) for the active CUDA GPU, or (0, 0)."""
        if self._vram_probe is not None:
            free_mb, total_mb = self._vram_probe()
            return (int(free_mb), int(total_mb))

        try:
            import torch

            if torch.cuda.is_available():
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                return (int(free_bytes // (1024 * 1024)), int(total_bytes // (1024 * 1024)))
        except Exception:
            pass

        return _probe_nvidia_smi()

    def select_device(
        self,
        full_cuda_mb: int = 1200,
        limited_cuda_mb: int = 400,
    ) -> DeviceDecision:
        if not self._is_cuda_available():
            return DeviceDecision(
                mode="cpu",
                yolo_device="cpu",
                ocr_gpu=False,
                free_vram_mb=0,
                total_vram_mb=0,
                warning="CUDA kullanılamıyor; CPU moduna geçildi.",
            )

        free_mb, total_mb = self.probe_vram()
        if free_mb < limited_cuda_mb:
            return DeviceDecision(
                mode="cpu",
                yolo_device="cpu",
                ocr_gpu=False,
                free_vram_mb=free_mb,
                total_vram_mb=total_mb,
                warning=(
                    f"Boş VRAM düşük ({free_mb} MB < {limited_cuda_mb} MB); "
                    "CPU moduna geçildi."
                ),
            )

        if free_mb < full_cuda_mb:
            return DeviceDecision(
                mode="cuda_limited",
                yolo_device="cuda",
                ocr_gpu=False,
                free_vram_mb=free_mb,
                total_vram_mb=total_mb,
                warning=(
                    f"Sınırlı VRAM ({free_mb} MB < {full_cuda_mb} MB); "
                    "YOLO CUDA üzerinde, OCR CPU üzerinde çalışacak."
                ),
            )

        return DeviceDecision(
            mode="cuda",
            yolo_device="cuda",
            ocr_gpu=True,
            free_vram_mb=free_mb,
            total_vram_mb=total_mb,
            warning=None,
        )
