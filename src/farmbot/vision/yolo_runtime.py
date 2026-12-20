"""Inference adapters returning boxes in original client image pixels."""
from __future__ import annotations

import ctypes
import json
import logging
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    @classmethod
    def preprocess(cls, image: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
        height, width = image.shape[:2]
        ratio = min(size / width, size / height)
        rw, rh = max(1, round(width * ratio)), max(1, round(height * ratio))
        left, top = (size - rw) // 2, (size - rh) // 2
        resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, size - rh - top, left, size - rw - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        rgb = padded[:, :, ::-1]
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        return blob / 255.0, cls(width, height, rw, rh, left, top)

    def client_box(self, box) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        return tuple(round(v) for v in (
            np.clip((x1 - self.left) * self.width / self.resized_width, 0, self.width),
            np.clip((y1 - self.top) * self.height / self.resized_height, 0, self.height),
            np.clip((x2 - self.left) * self.width / self.resized_width, 0, self.width),
            np.clip((y2 - self.top) * self.height / self.resized_height, 0, self.height),
        ))


def decode_onnx(output, names, transform: Letterbox) -> list:
    """Decode the Ultralytics Detect export (batch, 4 + classes, anchors)."""
    if output.ndim != 3 or output.shape[:2] != (1, 4 + len(names)) or not np.isfinite(output).all():
        raise ValueError(f"Desteklenmeyen YOLO Detect çıktısı: {output.shape}")
    rows = output[0].T
    labels = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), labels + 4]
    indices = np.flatnonzero(scores > .25)
    if not indices.size:
        return []
    xywh = rows[indices, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2
    scores, labels = scores[indices], labels[indices]
    keep = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), labels.tolist(), .25, .7)
    result = []
    for i in list(keep)[:300]:
        x, y, w, h = xywh[i]
        box = transform.client_box((x, y, x + w, y + h))
        if box[0] < box[2] and box[1] < box[3]:
            result.append((box, float(scores[i]), names[int(labels[i])]))
    return result


class TorchModel:
    def __init__(self, path: Path, size: int, device: str, free: int = 0, total: int = 0) -> None:
        import torch
        from ultralytics import YOLO

        self.path, self.size, self.device = path, size, device
        self.free_vram_mb, self.total_vram_mb = free // (1024 ** 2), total // (1024 ** 2)
        self.adapter = torch.cuda.get_device_name(device) if device.startswith("cuda:") else "CPU"
        self.model = YOLO(str(path), task="detect")
        self._warm = False

    def predict(self, image: np.ndarray) -> list:
        # Ultralytics removes resize/padding and clips its boxes to the original image.
        precision = {"half": True} if self.device.startswith("cuda:") else {}
        import torch

        threads = torch.get_num_threads() if not self._warm else None
        try:
            results = self.model.predict(source=image, imgsz=self.size, device=self.device,
                                         verbose=False, **precision)
            self._warm = True
        finally:
            # Some Ultralytics versions apply their CPU thread default while loading the model.
            if threads is not None and torch.get_num_threads() != threads:
                torch.set_num_threads(threads)
        detections = []
        for result in results:
            if result.orig_shape != image.shape[:2] or result.boxes is None:
                raise ValueError("YOLO çıktı geometrisi veya model görevi geçersiz.")
            for x1, y1, x2, y2, score, label in result.boxes.data.cpu().tolist():
                box = tuple(round(value) for value in (x1, y1, x2, y2))
                if box[0] < box[2] and box[1] < box[3]:
                    detections.append((box, float(score), result.names[int(label)]))
        return detections

    def close(self) -> None:
        self.model = None
        if self.device.startswith("cuda:"):
            try:
                import torch

                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
            except Exception:
                logger.debug("CUDA önbelleği boşaltılamadı", exc_info=True)


def dxgi_adapter_count() -> int:
    """Enumerate DXGI indices in the order required by the DirectML provider."""
    from ctypes import wintypes

    dxgi = ctypes.WinDLL("dxgi")
    create = dxgi.CreateDXGIFactory1
    create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    create.restype = ctypes.c_long
    iid = (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    factory = ctypes.c_void_p()
    if create(iid, ctypes.byref(factory)) < 0:
        return 0

    def vtable(obj):
        return ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]

    release = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)
    factory_table = vtable(factory)
    enum = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT,
                              ctypes.POINTER(ctypes.c_void_p))(factory_table[12])
    count = 0
    try:
        while True:
            adapter = ctypes.c_void_p()
            if enum(factory, count, ctypes.byref(adapter)) < 0:
                return count
            release(vtable(adapter)[2])(adapter)
            count += 1
    finally:
        release(factory_table[2])(factory)


class DirectMLModel:
    def __init__(self, path: Path, size: int, index: int) -> None:
        import onnxruntime as ort
        from ultralytics import YOLO

        self.path, self.size = path, size
        self.adapter = f"DXGI {index}"
        self.free_vram_mb = self.total_vram_mb = 0
        # Export from an isolated copy, leaving the user's checkpoint untouched.
        # Only standard Detect weights use this export path.
        self._temp = tempfile.TemporaryDirectory(prefix="farmbot-dml-")
        self.session = None
        try:
            root = Path(self._temp.name)
            copy = root / path.name
            shutil.copyfile(path, copy)
            model = YOLO(str(copy), task="detect")
            self.names = dict(model.names)
            exported = model.export(format="onnx", imgsz=size, batch=1, device="cpu",
                                    opset=17, simplify=False, dynamic=False, nms=False, verbose=False)
            options = ort.SessionOptions()
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.enable_profiling = True
            options.profile_file_prefix = str(root / "ort")
            options.intra_op_num_threads = 1
            self.session = ort.InferenceSession(str(exported), sess_options=options,
                                                providers=[("DmlExecutionProvider", {"device_id": str(index)})])
            if "DmlExecutionProvider" not in self.session.get_providers():
                raise RuntimeError("DirectML oturumu başlatılamadı.")
            self.session.disable_fallback()
            self.input_name = self.session.get_inputs()[0].name
            self._verify_provider = True
        except Exception:
            self.close()
            raise

    def predict(self, image: np.ndarray) -> list:
        blob, transform = Letterbox.preprocess(image, self.size)
        outputs = self.session.run(None, {self.input_name: blob})
        if self._verify_provider:
            trace = Path(self.session.end_profiling())
            events = json.loads(trace.read_text(encoding="utf-8"))
            if not any(event.get("args", {}).get("provider") == "DmlExecutionProvider" for event in events):
                raise RuntimeError("Ölçülen çıkarımda DirectML düğümü çalışmadı.")
            self._verify_provider = False
            trace.unlink(missing_ok=True)
        if len(outputs) != 1:
            raise ValueError("Tek çıkışlı YOLO Detect grafiği gerekli.")
        return decode_onnx(outputs[0], self.names, transform)

    def close(self) -> None:
        self.session = None
        self._temp.cleanup()
