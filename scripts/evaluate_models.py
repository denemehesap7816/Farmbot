"""Compare trusted local YOLO weights on a reviewed, frozen test split."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import tempfile
from time import perf_counter


def evaluate(weights: Path, dataset: Path, data: Path, classes: list[str], device: str, output: str,
             split: str, fresh: set[str]) -> dict:
    import numpy as np
    import torch
    from farmbot.vision.detector import iou
    from farmbot.vision.yolo_runtime import TorchModel
    from farmbot.vision.model_metrics import is_small, reviewed_frames

    runtime_device = "cpu" if device == "cpu" else f"cuda:{device}"
    frames = list(reviewed_frames(dataset, split, classes))
    names = sorted((dataset / "images" / split).glob("*.png"))
    if not frames or len(frames) != len(names):
        raise ValueError(f"Empty or unreadable split: {split}")
    gpu = runtime_device != "cpu"
    if gpu:
        torch.cuda.init()
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated(runtime_device)
    runtime = TorchModel(weights, 640, runtime_device)
    rows = {name: {"tp": 0, "fp": 0, "fn": 0} for name in classes}
    small = {"tp": 0, "fn": 0}
    fresh_counts = {"frames": 0, "tp": 0, "fp": 0, "fn": 0}
    negatives = negative_hits = image_hits = 0
    timings = []
    try:
        if list(runtime.model.names.values()) != classes:
            raise ValueError(f"Model labels do not match the dataset class order: {weights.name}")
        for _ in range(5):
            runtime.predict(frames[0][0])
        if gpu:
            torch.cuda.synchronize(runtime_device)
            torch.cuda.reset_peak_memory_stats(runtime_device)
        for frame, _ in frames * 3:
            if gpu:
                torch.cuda.synchronize(runtime_device)
            started = perf_counter()
            runtime.predict(frame)
            if gpu:
                torch.cuda.synchronize(runtime_device)
            timings.append((perf_counter() - started) * 1000)
        peak_vram = (torch.cuda.max_memory_allocated(runtime_device) - initial_memory) / 2**20 if gpu else None
        for (frame, labels), filepath in zip(frames, names):
            remaining = list(labels)
            false_on_image = 0
            is_fresh = filepath.stem in fresh
            fresh_counts["frames"] += is_fresh
            for box, _, label in sorted(runtime.predict(frame), key=lambda item: -item[1]):
                overlap, index = max(
                    ((iou(box, target), i) for i, (name, target) in enumerate(remaining) if name == label),
                    default=(0.0, -1),
                )
                if overlap >= .50:
                    _, matched = remaining.pop(index)
                    rows[label]["tp"] += 1
                    fresh_counts["tp"] += is_fresh
                    small["tp"] += is_small(matched, frame.shape[:2])
                else:
                    rows[label]["fp"] += 1
                    fresh_counts["fp"] += is_fresh
                    false_on_image += 1
            for label, box in remaining:
                rows[label]["fn"] += 1
                fresh_counts["fn"] += is_fresh
                small["fn"] += is_small(box, frame.shape[:2])
            if not labels:
                negatives += 1
                negative_hits += bool(false_on_image)
            image_hits += bool(false_on_image)
    finally:
        runtime.close()

    from ultralytics import YOLO
    model = YOLO(str(weights), task="detect")
    metrics = model.val(data=str(data), split=split, device=device, imgsz=640, batch=1, half=gpu,
                        workers=0, plots=False, project=output, verbose=False)
    for index, name in enumerate(classes):
        rows[name]["map50_95"] = float(metrics.maps[index])
    with weights.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    tp, fp, fn = (sum(counts[key] for counts in rows.values()) for key in ("tp", "fp", "fn"))
    return {"model": str(weights), "sha256": digest, "frames": len(frames),
            "small": small, "fresh_only": fresh_counts,
            "tp": tp, "fp": fp, "fn": fn,
            "precision_at_025": tp / (tp + fp) if tp + fp else 0.0,
            "recall_at_025": tp / (tp + fn) if tp + fn else 0.0,
            "false_detection_fraction": fp / (tp + fp) if tp + fp else 0.0,
            "images_with_false_detection": image_hits, "negative_frames": negatives,
            "negative_false_positive_rate": negative_hits / negatives if negatives else None,
            "median_latency_ms": float(np.median(timings)), "p95_latency_ms": float(np.percentile(timings, 95)),
            "peak_torch_vram_mib": peak_vram,
            "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
            "per_class": rows, "speed_ms": {key: float(value) for key, value in metrics.speed.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--prior-manifest", type=Path)
    parser.add_argument("--allow-running", action="store_true",
                        help="Run read-only evaluation while Farmbot is open; timing can include GPU contention")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.dataset / "manifest.json"
    data = (args.dataset / "data.yaml").resolve()
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    fresh = set(metadata["samples"])
    if args.prior_manifest:
        fresh.difference_update(json.loads(args.prior_manifest.read_text(encoding="utf-8"))["samples"])
    else:
        fresh.clear()
    if not metadata["ready_for_training"] or not data.is_file():
        parser.error("The reviewed dataset must contain all classes in train, val and test")
    if any(not model.is_file() or model.suffix.lower() != ".pt" for model in (args.current, args.candidate)):
        parser.error("Select two trusted local .pt model files")
    if args.report.exists():
        parser.error("The report already exists")
    from farmbot.main import acquire_single_instance_lock

    lock = acquire_single_instance_lock()
    if lock is None and not args.allow_running:
        parser.error("Close Farmbot before evaluating models")
    try:
        with tempfile.TemporaryDirectory() as output:
            descriptor = Path(output) / "data.yaml"
            descriptor.write_text(json.dumps({"path": args.dataset.resolve().as_posix(),
                "train": "images/train", "val": "images/val", "test": "images/test",
                "names": metadata["classes"]}), encoding="utf-8")
            current = evaluate(args.current.resolve(), args.dataset, descriptor, metadata["classes"],
                               args.device, output, args.split, fresh)
            candidate = evaluate(args.candidate.resolve(), args.dataset, descriptor, metadata["classes"],
                                 args.device, output, args.split, fresh)
    finally:
        if lock is not None:
            lock.release()
    report = {"dataset": args.dataset.name, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
              "device": args.device, "split": args.split, "app_open": lock is None,
              "current": current, "candidate": candidate}
    report["no_measured_regression"] = (
        candidate["median_latency_ms"] <= current["median_latency_ms"] * 1.10
        and (current["peak_torch_vram_mib"] is None
             or candidate["peak_torch_vram_mib"] <= current["peak_torch_vram_mib"] * 1.10)
        and candidate["small"]["fn"] <= current["small"]["fn"]
        and candidate["fresh_only"]["fn"] <= current["fresh_only"]["fn"]
        and candidate["fresh_only"]["fp"] <= current["fresh_only"]["fp"]
        and candidate["metrics"]["metrics/mAP50(B)"] >= current["metrics"]["metrics/mAP50(B)"]
        and (current["negative_false_positive_rate"] is None
             or candidate["negative_false_positive_rate"] <= current["negative_false_positive_rate"])
        and all(candidate["per_class"][name]["map50_95"] >= prior["map50_95"]
                and candidate["per_class"][name]["fp"] <= prior["fp"]
                and candidate["per_class"][name]["fn"] <= prior["fn"]
                for name, prior in current["per_class"].items())
    )
    with args.report.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
