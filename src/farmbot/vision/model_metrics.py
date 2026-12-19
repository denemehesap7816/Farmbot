"""Small-stone metrics for human-reviewed YOLO exports."""
from pathlib import Path

import cv2

from farmbot.vision.detector import Detection, iou
from farmbot.vision.ocr import normalize_tr


def reviewed_frames(root: Path, split: str, classes: list[str]):
    for path in sorted((root / "images" / split).glob("*.png")):
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Örnek okunamadı: {path.name}")
        height, width = frame.shape[:2]
        labels = (root / "labels" / split / f"{path.stem}.txt").read_text(encoding="utf-8")
        boxes = []
        for row in labels.splitlines():
            idx, x, y, w, h = row.split()
            cx, cy, bw, bh = float(x) * width, float(y) * height, float(w) * width, float(h) * height
            boxes.append((classes[int(idx)], (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
        yield frame, boxes


def is_small(box, frame_size: tuple[int, int]) -> bool:
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1) * (640 / max(frame_size)) ** 2 < 32 ** 2


def score_small_boxes(detections: list[Detection], boxes: list, frame_size: tuple[int, int]) -> tuple[int, int, int]:
    """Return small true positives, missed small labels, and unmatched small predictions."""
    remaining = list(boxes)
    true = false = 0
    for det in sorted((d for d in detections if d.accepted), key=lambda d: d.confidence, reverse=True):
        candidates = [i for i, (label, _) in enumerate(remaining) if normalize_tr(label) == normalize_tr(det.label)]
        best = max(candidates, key=lambda i: iou(det.box, remaining[i][1]), default=None)
        if best is not None and iou(det.box, remaining[best][1]) >= 0.5:
            _, matched = remaining.pop(best)
            true += is_small(matched, frame_size)
        elif is_small(det.box, frame_size):
            false += 1
    return true, sum(is_small(box, frame_size) for _, box in remaining), false


def measure_small_objects(root: Path, classes: list[str], detector) -> dict:
    true = missed = false = 0
    for frame, boxes in reviewed_frames(root, "test", classes):
        tp, fn, fp = score_small_boxes(detector.detect(frame), boxes, frame.shape[:2])
        true += tp
        missed += fn
        false += fp
    return {"tp": true, "fn": missed, "fp": false,
            "recall": true / (true + missed) if true + missed else None}
