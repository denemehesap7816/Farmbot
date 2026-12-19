import math
from dataclasses import replace

from farmbot.vision.detector import Detection, iou
from farmbot.vision.ocr import fuzzy_matches_metin, normalize_tr


def _box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _labels_compatible(old: Detection, det: Detection) -> bool:
    if normalize_tr(old.label) == normalize_tr(det.label):
        return True
    if old.rule_priority is not None and det.rule_priority is not None:
        return fuzzy_matches_metin(old.label, det.label) >= 0.72
    return False


class TargetTracker:
    """Associate eligible detections in consecutive fresh frames by overlapping boxes."""

    def __init__(self) -> None:
        self._previous: list[Detection] = []
        self._ts: float | None = None
        self._next_id = 0

    def reset(self) -> None:
        self._previous.clear()
        self._ts = None

    def update(self, detections: list[Detection], ts: float, min_confidence: float = 0.0) -> list[Detection]:
        if self._ts is None or not 0 < ts - self._ts <= 0.6:
            self.reset()
        remaining = list(self._previous)
        current: list[Detection] = []
        output = []
        for det in detections:
            if not det.accepted:
                output.append(det)
                continue
            if det.rule_priority is None and det.source != "glow":
                output.append(replace(det, accepted=False, reject_reason="unverified_identity"))
                continue
            if det.confidence < min_confidence:
                output.append(replace(det, accepted=False, reject_reason="low_confidence"))
                continue
            candidates = [
                old
                for old in remaining
                if (old.rule_priority is None) == (det.rule_priority is None)
                and _labels_compatible(old, det)
                and (old.level is None or det.level is None or old.level == det.level)
            ]
            best_iou = max(candidates, key=lambda old: iou(old.box, det.box), default=None)
            match: Detection | None = None
            if best_iou is not None and iou(best_iou.box, det.box) >= 0.30:
                match = best_iou
            elif det.rule_priority is not None and candidates:
                box_w = max(1, det.box[2] - det.box[0])
                box_h = max(1, det.box[3] - det.box[1])
                max_shift = max(75.0, min(160.0, max(box_w, box_h) * 1.4))
                cx, cy = _box_center(det.box)
                nearest = min(
                    candidates,
                    key=lambda old: math.hypot(_box_center(old.box)[0] - cx, _box_center(old.box)[1] - cy),
                )
                nx, ny = _box_center(nearest.box)
                if math.hypot(nx - cx, ny - cy) <= max_shift:
                    match = nearest
            if match is not None:
                remaining.remove(match)
                tracked = replace(det, track_id=match.track_id, track_hits=match.track_hits + 1)
            else:
                self._next_id += 1
                tracked = replace(det, track_id=self._next_id, track_hits=1)
            current.append(tracked)
            output.append(tracked if tracked.track_hits >= 2 else replace(
                tracked, accepted=False, reject_reason="awaiting_second_frame",
            ))
        self._previous = current
        self._ts = ts
        return output
