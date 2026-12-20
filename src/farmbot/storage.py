from __future__ import annotations

import json
from collections import deque
from hashlib import sha256
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from farmbot.config import AppConfig

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FarmbotStorage:
    """Persistent storage for JSON config, SQLite WAL logs/routes, and dataset samples."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.dataset_dir = self.data_dir / "dataset"
        self.config_path = self.data_dir / "config.json"
        self.machine_path = self.data_dir / "machine.json"
        self.db_path = self.data_dir / "farmbot.db"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._last_dataset_ts: float | None = None
        self._sample_seq: int = 0
        self._recent_samples: deque[str] = deque(maxlen=64)
        self.last_config_warning: str | None = None

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS map_routes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    map_name TEXT,
                    name TEXT,
                    waypoints_json TEXT,
                    created_at TEXT,
                    updated_at TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    ts TEXT,
                    source TEXT,
                    label TEXT,
                    level INTEGER,
                    confidence REAL,
                    box_json TEXT,
                    coords_x INTEGER,
                    coords_y INTEGER,
                    verified INTEGER,
                    outcome TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT,
                    ended_at TEXT,
                    mode TEXT,
                    map_name TEXT,
                    kills INTEGER,
                    target_losses INTEGER,
                    stuck_count INTEGER,
                    safety_pauses INTEGER,
                    notes TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_detections_session_ts "
                "ON detections(session_id, ts)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_routes_map ON map_routes(map_name)"
            )
            self._conn.execute("""CREATE TABLE IF NOT EXISTS dataset_reviews (
                sample TEXT PRIMARY KEY, digest TEXT NOT NULL, width INTEGER NOT NULL,
                height INTEGER NOT NULL, boxes TEXT NOT NULL, reviewed_at TEXT NOT NULL
            )""")
            self._conn.execute("""CREATE TABLE IF NOT EXISTS safety_events (
                id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, ts TEXT NOT NULL,
                kind TEXT NOT NULL, state TEXT NOT NULL, detail TEXT NOT NULL,
                app_version TEXT NOT NULL, model TEXT
            )""")
            self._conn.commit()

    def recover_orphaned_sessions(self) -> int:
        """Close any sessions left open after a crash/unclean shutdown."""
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?,
                    notes = CASE
                        WHEN notes IS NULL OR notes = '' THEN 'recovered_after_crash'
                        ELSE notes || '; recovered_after_crash'
                    END
                WHERE ended_at IS NULL
                """,
                (now,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def _backup_corrupt_config(self) -> Path | None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        candidate = self.config_path.with_name(f"{self.config_path.name}.corrupt.{stamp}")
        idx = 1
        while candidate.exists():
            candidate = self.config_path.with_name(
                f"{self.config_path.name}.corrupt.{stamp}_{idx}"
            )
            idx += 1
        try:
            shutil.copy2(self.config_path, candidate)
            return candidate
        except OSError:
            logger.warning("Failed to back up corrupt config %s", self.config_path)
            return None

    def load_config(self) -> AppConfig:
        with self._lock:
            if not self.config_path.exists():
                self.last_config_warning = None
                return AppConfig.default()
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                cfg = AppConfig.from_dict(raw)
                self.last_config_warning = None
                return cfg
            except (json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
                backup = self._backup_corrupt_config()
                if backup is not None:
                    msg = f"Invalid config ({exc}); backed up to {backup.name}, using defaults"
                else:
                    msg = f"Invalid config ({exc}); using defaults"
                self.last_config_warning = msg
                logger.warning("%s", msg)
                return AppConfig.default()
            except OSError as exc:
                msg = f"Could not read config ({exc}); using defaults"
                self.last_config_warning = msg
                logger.warning("%s", msg)
                return AppConfig.default()

    def save_config(self, cfg: AppConfig) -> None:
        self._write_json(self.config_path, cfg.to_dict())

    def load_machine_settings(self) -> dict[str, Any]:
        from farmbot.vision.device import PROFILES

        with self._lock:
            try:
                settings = json.loads(self.machine_path.read_text(encoding="utf-8"))
                if not isinstance(settings, dict):
                    raise ValueError("machine.json must contain an object")
                if settings.get("profile", "auto") not in PROFILES:
                    raise ValueError("Invalid performance profile")
                if not isinstance(settings.get("roi_overrides", {}), dict):
                    raise ValueError("Invalid local calibration")
                return settings
            except FileNotFoundError:
                return {}
            except (OSError, ValueError) as exc:
                logger.warning("Yerel ayarlar okunamadı: %s", exc)
                return {}

    def update_machine_settings(self, **changes: Any) -> None:
        with self._lock:
            settings = self.load_machine_settings()
            settings.update(changes)
            self._write_json(self.machine_path, settings)

    def _write_json(self, destination: Path, data: dict[str, Any]) -> None:
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.data_dir,
                    prefix=f"{destination.stem}_",
                    suffix=".tmp",
                    delete=False,
                ) as tmp:
                    tmp_path = Path(tmp.name)
                    tmp.write(payload)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.replace(tmp_path, destination)
            except Exception:
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

    def save_route(self, map_name: str, name: str, waypoints: list[tuple[int, int]]) -> int:
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("Route name must be non-empty")
        if not waypoints:
            raise ValueError("Route waypoints must be non-empty")
        now = _utc_now_iso()
        waypoints_json = json.dumps([[int(x), int(y)] for x, y in waypoints])
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO map_routes (map_name, name, waypoints_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (map_name, clean_name, waypoints_json, now, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_route(self, route_id: int, name: str, waypoints: list[tuple[int, int]]) -> bool:
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("Route name must be non-empty")
        if not waypoints:
            raise ValueError("Route waypoints must be non-empty")
        now = _utc_now_iso()
        waypoints_json = json.dumps([[int(x), int(y)] for x, y in waypoints])
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE map_routes
                SET name = ?, waypoints_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_name, waypoints_json, now, int(route_id)),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def list_routes(self, map_name: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if map_name is None:
                rows = self._conn.execute(
                    "SELECT id, map_name, name, waypoints_json, created_at, updated_at "
                    "FROM map_routes ORDER BY id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, map_name, name, waypoints_json, created_at, updated_at "
                    "FROM map_routes WHERE map_name = ? ORDER BY id ASC",
                    (map_name,),
                ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            raw_wp = row["waypoints_json"]
            try:
                waypoints = json.loads(raw_wp) if raw_wp else []
                if not isinstance(waypoints, list):
                    raise ValueError("waypoints_json is not a list")
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning("Skipping corrupt route row id=%s: %s", row["id"], exc)
                continue
            results.append(
                {
                    "id": row["id"],
                    "map_name": row["map_name"],
                    "name": row["name"],
                    "waypoints": waypoints,
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        return results

    def delete_route(self, route_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM map_routes WHERE id = ?", (int(route_id),))
            self._conn.commit()
            return cur.rowcount > 0

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, started_at, ended_at, mode, map_name,
                       kills, target_losses, stuck_count, safety_pauses, notes
                FROM sessions
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def session_summary(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS total_sessions,
                       COALESCE(SUM(kills), 0) AS total_kills,
                       COALESCE(SUM(target_losses), 0) AS total_target_losses,
                       COALESCE(SUM(stuck_count), 0) AS total_stuck_count,
                       COALESCE(SUM(safety_pauses), 0) AS total_safety_pauses,
                       COALESCE(SUM(CASE WHEN ended_at IS NULL THEN 1 ELSE 0 END), 0)
                           AS open_sessions
                FROM sessions
                """
            ).fetchone()
        return {
            "total_sessions": int(row["total_sessions"]),
            "total_kills": int(row["total_kills"]),
            "total_target_losses": int(row["total_target_losses"]),
            "total_stuck_count": int(row["total_stuck_count"]),
            "total_safety_pauses": int(row["total_safety_pauses"]),
            "open_sessions": int(row["open_sessions"]),
        }

    def start_session(self, mode: str, map_name: str) -> int:
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO sessions (
                    started_at, ended_at, mode, map_name,
                    kills, target_losses, stuck_count, safety_pauses, notes
                )
                VALUES (?, NULL, ?, ?, 0, 0, 0, 0, '')
                """,
                (now, mode, map_name),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def end_session(self, session_id: int, stats: dict[str, Any]) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?,
                    kills = ?,
                    target_losses = ?,
                    stuck_count = ?,
                    safety_pauses = ?,
                    notes = ?
                WHERE id = ?
                """,
                (
                    now,
                    int(stats.get("kills", 0)),
                    int(stats.get("target_losses", 0)),
                    int(stats.get("stuck_count", 0)),
                    int(stats.get("safety_pauses", 0)),
                    str(stats.get("notes", "")),
                    int(session_id),
                ),
            )
            self._conn.commit()

    def log_detection(self, session_id: int, rec: dict[str, Any]) -> int:
        ts = str(rec.get("ts") or _utc_now_iso())
        box = rec.get("box")
        box_json = json.dumps(list(box)) if box is not None else "[]"
        level = rec.get("level")
        coords_x = rec.get("coords_x")
        coords_y = rec.get("coords_y")
        verified = 1 if rec.get("verified") else 0
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO detections (
                    session_id, ts, source, label, level, confidence,
                    box_json, coords_x, coords_y, verified, outcome
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(session_id),
                    ts,
                    str(rec.get("source", "")),
                    str(rec.get("label", "")),
                    int(level) if level is not None else None,
                    float(rec.get("confidence", 0.0)),
                    box_json,
                    int(coords_x) if coords_x is not None else None,
                    int(coords_y) if coords_y is not None else None,
                    verified,
                    str(rec.get("outcome", "")),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def recent_detections(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, session_id, ts, source, label, level, confidence,
                       box_json, coords_x, coords_y, verified, outcome
                FROM detections
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            raw_box = row["box_json"]
            try:
                box = json.loads(raw_box) if raw_box else []
                if not isinstance(box, list):
                    raise ValueError("box_json is not a list")
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning("Corrupt box_json in detection id=%s: %s", row["id"], exc)
                box = []
            results.append(
                {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "ts": row["ts"],
                    "source": row["source"],
                    "label": row["label"],
                    "level": row["level"],
                    "confidence": row["confidence"],
                    "box": box,
                    "coords_x": row["coords_x"],
                    "coords_y": row["coords_y"],
                    "verified": bool(row["verified"]),
                    "outcome": row["outcome"],
                }
            )
        return results

    def _write_bytes_atomic(self, target: Path, data: bytes) -> None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f"{target.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def review_dataset_sample(self, sample: str, boxes: list[tuple[str, int, int, int, int]]) -> None:
        import cv2
        import numpy as np

        if sample != Path(sample).name or not sample.startswith("sample_") or not sample.endswith(".png"):
            raise ValueError("Geçersiz örnek adı")
        image = (self.dataset_dir / sample).read_bytes()
        decoded = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("Örnek görüntüsü okunamadı")
        height, width = decoded.shape[:2]
        if any(not label.strip() or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
               for label, x1, y1, x2, y2 in boxes):
            raise ValueError("Geçersiz etiket veya görüntü kutusu")
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO dataset_reviews VALUES (?, ?, ?, ?, ?, ?)",
                               (sample, sha256(image).hexdigest(), width, height,
                                json.dumps(boxes, ensure_ascii=False), _utc_now_iso()))

    def dataset_reviews(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM dataset_reviews ORDER BY sample").fetchall()
        return [dict(row) for row in rows]

    def log_safety_event(self, session_id: int, kind: str, state: str, detail: str,
                         app_version: str, model: str | None) -> None:
        with self._lock, self._conn:
            self._conn.execute("""INSERT INTO safety_events
                (session_id, ts, kind, state, detail, app_version, model)
                VALUES (?, ?, ?, ?, ?, ?, ?)""", (session_id, _utc_now_iso(), kind, state,
                                                   detail[:500], app_version, model))
            self._conn.execute("DELETE FROM safety_events WHERE id <= (SELECT MAX(id) - 5000 FROM safety_events)")

    def save_dataset_sample(
        self,
        frame_bgr: Any,
        meta: dict[str, Any],
        min_interval_sec: float = 10.0,
        max_samples: int = 500,
    ) -> Path | None:
        now = time.monotonic()
        with self._lock:
            if (
                self._last_dataset_ts is not None
                and (now - self._last_dataset_ts) < min_interval_sec
            ):
                return None

        # Encode outside the DB/storage lock to avoid stalling other threads.
        import cv2

        ok, encoded = cv2.imencode(".png", frame_bgr)
        if not ok:
            raise RuntimeError("Failed to encode dataset frame as PNG")
        png_bytes = encoded.tobytes()
        digest = sha256(png_bytes).hexdigest()

        with self._lock:
            now_after = time.monotonic()
            if (
                self._last_dataset_ts is not None
                and (now_after - self._last_dataset_ts) < min_interval_sec
            ):
                return None

            if digest in self._recent_samples or sum(1 for _ in self.dataset_dir.glob("sample_*.png")) >= max_samples:
                return None

            self.dataset_dir.mkdir(parents=True, exist_ok=True)
            self._sample_seq += 1
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            stem = f"sample_{stamp}_{self._sample_seq:04d}"
            img_path = self.dataset_dir / f"{stem}.png"
            meta_path = self.dataset_dir / f"{stem}.json"

            payload = dict(meta)
            payload.setdefault("ts", _utc_now_iso())
            meta_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

            self._write_bytes_atomic(meta_path, meta_bytes)
            try:
                self._write_bytes_atomic(img_path, png_bytes)
            except OSError:
                meta_path.unlink(missing_ok=True)
                raise
            self._last_dataset_ts = now_after
            self._recent_samples.append(digest)
            return img_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> FarmbotStorage:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
