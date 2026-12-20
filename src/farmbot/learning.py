"""Export human-reviewed captures as immutable local YOLO dataset versions."""
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import shutil
import sqlite3
from pathlib import Path
import tempfile

from farmbot.config import AppConfig
from farmbot.storage import FarmbotStorage

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def frame_fingerprint(frame):
    import cv2
    from farmbot.capture import compute_dhash

    height, width = frame.shape[:2]
    playfield = frame[height // 8:height * 3 // 4, width // 8:width * 7 // 8]
    if not playfield.size:
        playfield = frame
    thumb = cv2.resize(cv2.cvtColor(playfield, cv2.COLOR_BGR2GRAY), (48, 32), interpolation=cv2.INTER_AREA)
    return compute_dhash(thumb), thumb.astype("int16")


def group_similar_frames(fingerprints, names):
    """Keep near-duplicate views and visually similar adjacent captures together."""
    import numpy as np

    keys = sorted(fingerprints)
    parents = {key: key for key in keys}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    captured = {}
    for key in keys:
        try:
            captured[key] = datetime.strptime(Path(names[key]).stem[7:29], "%Y%m%d_%H%M%S_%f")
        except ValueError:
            continue
    for index, a in enumerate(keys):
        hash_a, thumb_a = fingerprints[a]
        for b in keys[:index]:
            hash_b, thumb_b = fingerprints[b]
            distance = (hash_a ^ hash_b).bit_count()
            adjacent = a in captured and b in captured and abs((captured[a] - captured[b]).total_seconds()) <= 30
            mean_delta = np.mean(np.abs(thumb_a - thumb_b))
            if mean_delta <= 5 or (adjacent and mean_delta <= 11) or (distance <= 10 and mean_delta <= 12):
                parents[root(a)] = root(b)
    groups = {}
    for key in keys:
        groups.setdefault(root(key), []).append(key)
    return list(groups.values())


def export_dataset(
    storage: FarmbotStorage, *, training_exposure: frozenset[str] = frozenset(),
) -> Path:
    import cv2
    import numpy as np

    samples = {}
    fingerprints = {}
    for review in storage.dataset_reviews():
        name = review["sample"]
        if Path(name).name != name:
            raise ValueError("Geçersiz örnek adı")
        image = (storage.dataset_dir / name).read_bytes()
        digest = sha256(image).hexdigest()
        if digest != review["digest"]:
            raise ValueError(f"İnceleme sonrası görüntü değişmiş: {name}")
        boxes = json.loads(review["boxes"])
        if digest in samples and boxes != samples[digest][2]:
            raise ValueError(f"Aynı görüntünün etiketleri çakışıyor: {name}")
        samples[digest] = (storage.dataset_dir / name, review, boxes)
        frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (review["height"], review["width"]):
            raise ValueError(f"Onaylı görüntü çözümlenemedi: {name}")
        fingerprints[digest] = frame_fingerprint(frame)

    classes = sorted({box[0] for _, _, boxes in samples.values() for box in boxes})
    if not classes:
        raise ValueError("Dışa aktarmak için en az bir kutulu ve onaylı Metin örneği gerekli")
    versions = storage.data_dir / "dataset_versions"
    versions.mkdir(exist_ok=True)
    destination = versions / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    counts = dict.fromkeys(("train", "val", "test"), 0)
    split_classes: dict[str, set[str]] = {split: set() for split in counts}
    names = {digest: row[0].name for digest, row in samples.items()}
    dataset_dir = storage.dataset_dir.resolve()
    for path in sorted(dataset_dir.rglob("*")):
        if (path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file()
                or not path.resolve().is_relative_to(dataset_dir)):
            continue
        try:
            image = path.read_bytes()
        except OSError:
            continue
        digest = sha256(image).hexdigest()
        if image and digest not in fingerprints:
            decoded = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
            if decoded is not None and min(decoded.shape[:2]) >= 32:
                fingerprints[digest] = frame_fingerprint(decoded)
                names[digest] = path.name
    groups = [
        reviewed for group in group_similar_frames(fingerprints, names)
        if (reviewed := [digest for digest in group if digest in samples])
    ]
    assignments = {}
    negative_counts = dict.fromkeys(counts, 0)
    targets = {"train": len(samples) * .70, "val": len(samples) * .15, "test": len(samples) * .15}
    for group in sorted(groups, key=lambda items: (-len(items), items[0])):
        negatives = sum(not samples[key][2] for key in group)
        if training_exposure.intersection(group):
            split = "train"
        else:
            split = min(counts, key=lambda name: (
                negative_counts[name] / targets[name] if negatives else 0, counts[name] / targets[name],
            ))
        counts[split] += len(group)
        negative_counts[split] += negatives
        assignments.update(dict.fromkeys(group, split))
    with tempfile.TemporaryDirectory(dir=versions) as directory:
        root = Path(directory)
        for split in counts:
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for digest, (path, review, boxes) in samples.items():
            split = assignments[digest]
            image = path.read_bytes()
            if sha256(image).hexdigest() != digest:
                raise ValueError(f"Dışa aktarma sırasında görüntü değişti: {path.name}")
            (root / "images" / split / f"{digest}.png").write_bytes(image)
            width, height = review["width"], review["height"]
            lines = []
            for label, x1, y1, x2, y2 in boxes:
                split_classes[split].add(label)
                lines.append(f"{classes.index(label)} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} "
                             f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n")
            (root / "labels" / split / f"{digest}.txt").write_text("".join(lines), encoding="utf-8")
        ready = all(labels == set(classes) for labels in split_classes.values())
        (root / "manifest.json").write_text(json.dumps({
            "counts": counts, "classes": classes, "ready_for_training": ready,
            "classes_by_split": {split: sorted(labels) for split, labels in split_classes.items()},
            "samples": {digest: row[0].name for digest, row in samples.items()},
            "splits": assignments, "similarity_groups": groups,
            "training_exposure": sorted(training_exposure),
            "negative_counts": negative_counts,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        if ready:
            # JSON is a YAML subset, including paths and class names containing punctuation.
            (root / "data.yaml").write_text(json.dumps({
                "train": "images/train",
                "val": "images/val", "test": "images/test", "names": classes,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        root.rename(destination)
    return destination

def export_learning(storage: FarmbotStorage, destination: Path) -> Path:
    """Publish a self-contained data directory after copying a SQLite snapshot."""
    from farmbot.vision.device import resolve_model_path

    destination = destination.resolve()
    source = storage.data_dir.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Yeni bir klasör seçin. Hedef, veri klasörünün dışında olmalı.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = storage.load_config()
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for name in ("dataset", "dataset_versions", "ocr_models"):
            directory = source / name
            if directory.is_dir():
                shutil.copytree(directory, bundle / name, ignore=shutil.ignore_patterns("*.cache", "*.cache.npy"))
        if not (bundle / "ocr_models").exists():
            easyocr_root = Path(os.environ.get("EASYOCR_MODULE_PATH") or source / ".cache" / "easyocr")
            legacy_weights = easyocr_root / "model"
            if legacy_weights.is_dir():
                shutil.copytree(legacy_weights, bundle / "ocr_models")
        # Normalize versions written by older Farmbot releases.
        for yaml in (bundle / "dataset_versions").glob("*/data.yaml"):
            descriptor = json.loads(yaml.read_text(encoding="utf-8"))
            descriptor.pop("path", None)
            yaml.write_text(json.dumps(descriptor, ensure_ascii=False, indent=2), encoding="utf-8")

        copied = {}
        for field in ("yolo_model_path", "lightweight_model_path"):
            value = getattr(config, field)
            model = resolve_model_path(value, source)
            if value and model is None:
                raise FileNotFoundError(f"Model taşınamadı: {value}")
            if model is None:
                continue
            models = bundle / "models"
            models.mkdir(exist_ok=True)
            target = models / model.name
            while target.exists():
                target = target.with_name(f"copy_{target.name}")
            shutil.copy2(model, target)
            copied[field] = f"models/{target.name}"

        portable = replace(config, roi_overrides={}, capture_mode=AppConfig().capture_mode, **copied)
        (bundle / "config.json").write_text(
            json.dumps(portable.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8",
        )
        with closing(sqlite3.connect(source / "farmbot.db")) as database:
            with closing(sqlite3.connect(bundle / "farmbot.db")) as backup:
                database.backup(backup)
        if destination.exists():
            raise FileExistsError(destination)
        bundle.rename(destination)
    return destination


def train_reviewed_dataset(storage: FarmbotStorage, dataset: Path, epochs: int) -> Path:
    """Train explicitly from a reviewed export using this machine's resource plan."""
    from farmbot.vision.device import HardwareCompatibilityManager, resolve_model_path

    dataset = dataset.resolve()
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("ready_for_training"):
        raise ValueError("Eğitim için train, val ve test bölümlerinin her sınıfı içermesi gerekir.")
    descriptor = {
        "path": dataset.as_posix(), "train": "images/train",
        "val": "images/val", "test": "images/test", "names": manifest["classes"],
    }
    cfg = storage.load_config()
    weights = resolve_model_path(cfg.yolo_model_path, storage.data_dir)
    if weights is None:
        raise ValueError("Eğitim için başlangıç YOLO ağırlıklarını yapılandırın.")
    manager = HardwareCompatibilityManager(storage.load_machine_settings().get("profile", "auto"))
    try:
        manager.prepare(weights)
        plan = manager.report()["training"]
        if not manager.enabled:
            raise RuntimeError("Başlangıç modeli çıkarım testini geçemedi.")
    finally:
        manager.close()

    import torch
    from ultralytics import YOLO

    threads = manager.profile.threads

    def configure_threads(_trainer) -> None:
        torch.set_num_threads(threads)

    output = (storage.data_dir / "training_runs").resolve()
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        yaml = Path(temp) / "data.yaml"
        yaml.write_text(json.dumps(descriptor, ensure_ascii=False), encoding="utf-8")
        model = YOLO(str(weights), task="detect")
        if list(model.names.values()) != manifest["classes"]:
            raise ValueError("İncelenen etiketlerin sınıf sırası etkin modelle aynı olmalı.")
        model.add_callback("on_pretrain_routine_start", configure_threads)
        model.train(data=str(yaml), epochs=epochs, project=str(output), **plan)
        return Path(model.trainer.save_dir)
