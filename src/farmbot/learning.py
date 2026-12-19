"""Export human-reviewed captures as immutable local YOLO dataset versions."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile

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
                "path": destination.resolve().as_posix(), "train": "images/train",
                "val": "images/val", "test": "images/test", "names": classes,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        root.rename(destination)
    return destination
