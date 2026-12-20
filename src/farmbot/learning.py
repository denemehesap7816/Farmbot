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


def export_dataset(storage: FarmbotStorage) -> Path:
    samples = {}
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

    classes = sorted({box[0] for _, _, boxes in samples.values() for box in boxes})
    if not classes:
        raise ValueError("Dışa aktarmak için en az bir kutulu ve onaylı Metin örneği gerekli")
    versions = storage.data_dir / "dataset_versions"
    versions.mkdir(exist_ok=True)
    destination = versions / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    counts = dict.fromkeys(("train", "val", "test"), 0)
    split_classes: dict[str, set[str]] = {split: set() for split in counts}
    with tempfile.TemporaryDirectory(dir=versions) as directory:
        root = Path(directory)
        for split in counts:
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for digest, (path, review, boxes) in samples.items():
            bucket = int(digest[:8], 16) % 100
            split = "train" if bucket < 70 else ("val" if bucket < 85 else "test")
            counts[split] += 1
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
        model.add_callback("on_pretrain_routine_start", configure_threads)
        model.train(data=str(yaml), epochs=epochs, project=str(output), **plan)
        return Path(model.trainer.save_dir)
