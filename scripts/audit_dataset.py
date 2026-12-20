"""Find review candidates locally without marking any prediction as approved."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sqlite3
from contextlib import closing

import cv2
import numpy as np

from farmbot.learning import IMAGE_SUFFIXES, frame_fingerprint, group_similar_frames
from farmbot.vision.detector import iou


def audit(dataset: Path, output: Path, weights: Path, device: str) -> dict:
    from ultralytics import YOLO

    database = (dataset.parent / "farmbot.db").as_uri()
    with closing(sqlite3.connect(f"{database}?mode=ro", uri=True)) as connection:
        reviews = {digest: json.loads(boxes) for digest, boxes in
                   connection.execute("SELECT digest, boxes FROM dataset_reviews")}
    output.mkdir(parents=True, exist_ok=False)
    thumbnails = output / "frames"
    thumbnails.mkdir()
    model = YOLO(str(weights), task="detect")
    rows, fingerprints, names, originals = [], {}, {}, {}
    contents = {}
    for path in sorted(dataset.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if not path.is_file() or not path.resolve().is_relative_to(dataset):
            continue
        name = path.relative_to(dataset).as_posix()
        row = {"sample": name, "flags": [], "candidates": []}
        rows.append(row)
        try:
            raw = path.read_bytes()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            frame = None
        if frame is None or min(frame.shape[:2]) < 32:
            row["flags"].append("invalid_image")
            continue
        digest = sha256(raw).hexdigest()
        row["sha256"] = digest
        pixel_digest = sha256(frame.tobytes() + repr(frame.shape).encode("ascii")).hexdigest()
        reviewed = reviews.get(digest)
        row["reviewed"] = reviewed is not None
        if pixel_digest in contents:
            row["flags"].append("duplicate")
            row["duplicate_of"] = contents[pixel_digest]
            row["candidates"] = originals[contents[pixel_digest]]["candidates"]
            continue
        contents[pixel_digest], originals[name] = name, row
        names[digest] = name
        fingerprints[digest] = frame_fingerprint(frame)
        result = model.predict(frame, imgsz=640, conf=.05, device=device, verbose=False)[0]
        for xyxy, confidence, index in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            box = tuple(round(value) for value in xyxy)
            overlaps = [iou(box, tuple(label[1:])) for label in reviewed or []]
            overlap = max(overlaps, default=0.0) if reviewed is not None else None
            row["candidates"].append({
                "box": box, "confidence": round(confidence, 5),
                "label": str(result.names[int(index)]), "review_iou": overlap,
            })
        flags = row["flags"]
        if reviewed is None:
            flags.append("unreviewed")
        if any(hit["confidence"] < .35 for hit in row["candidates"]):
            flags.append("low_confidence")
        if not row["candidates"] and reviewed is None:
            flags.append("unknown_or_empty")
        matches = [tuple(hit["box"]) for hit in row["candidates"] if hit["confidence"] >= .25]
        if reviewed is not None:
            if any(hit["review_iou"] < .10 for hit in row["candidates"]):
                flags.append("lookalike_candidate")
            if any(hit["confidence"] >= .25 and hit["review_iou"] < .5 for hit in row["candidates"]):
                flags.append("false_positive_or_localization")
            if any(not any(iou(tuple(label[1:]), box) >= .5 for box in matches) for label in reviewed):
                flags.append("missed_reviewed_stone")
        if flags:
            for hit in row["candidates"]:
                x1, y1, x2, y2 = hit["box"]
                color = (0, 180, 255) if hit["confidence"] < .35 else (50, 200, 50)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, f"{hit['confidence']:.2f}", (x1, max(16, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            for _, x1, y1, x2, y2 in reviewed or []:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (240, 110, 40), 2)
            ratio = min(1.0, 840 / frame.shape[1])
            preview = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            thumbnail = f"{digest[:24]}.jpg"
            ok, encoded = cv2.imencode(".jpg", preview)
            if ok:
                (thumbnails / thumbnail).write_bytes(encoded.tobytes())
                row["preview"] = f"frames/{thumbnail}"

    groups = [group for group in group_similar_frames(fingerprints, names) if len(group) > 1]
    for group in groups:
        for key in group:
            originals[names[key]]["flags"].append("near_duplicate")
    report = {"images": len(rows), "flags": dict(Counter(flag for row in rows for flag in row["flags"])),
              "reviewed": sum(row.get("reviewed", False) for row in rows), "unique_decoded": len(contents),
              "near_duplicate_groups": [[names[key] for key in group] for group in groups], "samples": rows}
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    entries = []
    for flag in ("false_positive_or_localization", "lookalike_candidate", "missed_reviewed_stone", "low_confidence",
                 "unknown_or_empty", "unreviewed", "invalid_image", "duplicate", "near_duplicate"):
        cards = []
        for row in rows:
            if flag not in row["flags"]:
                continue
            label = escape(row["sample"])
            original = escape((dataset / row["sample"]).as_uri(), quote=True)
            preview = row.get("preview")
            image = f'<img loading="lazy" src="{escape(preview)}" alt="Aday kutuları">' if preview else ""
            cards.append(f'<li>{image}<a href="{original}">{label}</a> '
                         f'<small>{escape(", ".join(row["flags"]))}</small></li>')
        if cards:
            entries.append(f"<details><summary>{flag} ({len(cards)})</summary><ul>{''.join(cards)}</ul></details>")
    (output / "inceleme.html").write_text(
        '<!doctype html><html lang="tr"><meta charset="utf-8"><title>Metin inceleme</title>'
        '<style>body{font:16px system-ui;margin:2rem}summary{cursor:pointer;padding:.5rem}'
        'ul{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem;padding:0}'
        'li{list-style:none;overflow-wrap:anywhere}img{width:100%;display:block}small{display:block}</style>'
        '<h1>Metin örnekleri</h1><p>Yeşil ve turuncu kutular model adayıdır. Mavi kutular insan onayıdır.</p>'
        + "".join(entries) + "</html>", encoding="utf-8")
    return {key: value for key, value in report.items() if key not in ("samples", "near_duplicate_groups")}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset.resolve(), args.output.resolve(), args.weights.resolve(), args.device)))
