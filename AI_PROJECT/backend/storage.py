"""Durable SQLite persistence, schema migrations, backups, and upload storage for AgriPest."""

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("agripest.storage")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent
DEFAULT_DATA_DIR = Path(os.environ.get("AGRIPEST_DATA_DIR", str(PROJECT_ROOT / "data")))

SAFE_EXT_MAP = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "GIF": ".gif",
}


class StorageError(RuntimeError):
    """Raised when persistent database or file storage fails."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _migrate_v1(conn: sqlite3.Connection) -> None:
    """Initial schema: preferences, identifications, and extensible user_records."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS preferences (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS identifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            client_uid TEXT UNIQUE,
            created_at INTEGER NOT NULL,
            image_sha256 TEXT,
            image_filename TEXT,
            crop TEXT DEFAULT '',
            plant_part TEXT DEFAULT '',
            lang TEXT DEFAULT 'en',
            insect_name TEXT NOT NULL,
            scientific_name TEXT DEFAULT 'N/A',
            is_insect INTEGER DEFAULT 1,
            confidence REAL,
            model_type TEXT DEFAULT '',
            result_json TEXT NOT NULL,
            notes TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_identifications_created_at
            ON identifications(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_identifications_dedup
            ON identifications(image_sha256, crop, plant_part, insect_name);

        CREATE TABLE IF NOT EXISTS user_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_type TEXT NOT NULL,
            title TEXT DEFAULT '',
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )


MIGRATIONS: List[Tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "initial_persistent_schema", _migrate_v1),
]


class PersistentStore:
    """Manages SQLite database, migrations, backups, uploaded images, and export/import."""

    def __init__(self, data_dir: Optional[Path] = None, db_path: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.uploads_dir = self.data_dir / "uploads"
        self.backups_dir = self.data_dir / "backups"
        self.db_path = Path(db_path) if db_path else Path(os.environ.get("AGRIPEST_DB_PATH", str(self.data_dir / "agripest.db")))

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._run_migrations()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _run_migrations(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        name TEXT NOT NULL,
                        applied_at TEXT NOT NULL
                    );
                    """
                )
                rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
                applied = {int(r["version"]) for r in rows}

                pending = [m for m in MIGRATIONS if m[0] not in applied]
                if pending and applied:
                    # Automatic backup before applying new migrations on an existing DB
                    self.create_backup(prefix="pre_migration")

                for version, name, fn in pending:
                    fn(conn)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                        (version, name, _utc_now_iso()),
                    )
                    logger.info("Applied SQLite migration v%d (%s)", version, name)
        except sqlite3.Error as exc:
            logger.exception("Database migration failed")
            raise StorageError(f"Database initialization failed: {exc}") from exc

    def create_backup(self, prefix: str = "manual") -> str:
        """Create a consistent online SQLite backup inside data/backups/."""
        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", prefix)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_file = self.backups_dir / f"agripest_{safe_prefix}_{stamp}.db"
        try:
            with self._connect() as src, sqlite3.connect(str(backup_file)) as dst:
                src.backup(dst)
            return str(backup_file)
        except sqlite3.Error as exc:
            raise StorageError(f"Backup failed: {exc}") from exc

    def restore_backup(self, backup_path: str) -> None:
        """Restore SQLite database from a verified backup file (creating a safety backup first)."""
        src_path = Path(backup_path)
        if not src_path.is_file():
            raise StorageError("Backup file does not exist.")
        if self.db_path.exists():
            self.create_backup(prefix="pre_restore")
        try:
            with sqlite3.connect(str(src_path)) as src, sqlite3.connect(str(self.db_path)) as dst:
                src.backup(dst)
            self._run_migrations()
        except sqlite3.Error as exc:
            raise StorageError(f"Restore failed: {exc}") from exc

    def save_uploaded_image(self, image_bytes: bytes, image_format: str) -> Tuple[str, str]:
        """Persist original uploaded image bytes in data/uploads/ deduplicated by SHA-256."""
        sha256 = hashlib.sha256(image_bytes).hexdigest()
        ext = SAFE_EXT_MAP.get((image_format or "").upper(), ".jpg")
        filename = f"{sha256}{ext}"
        dest = self.uploads_dir / filename
        if not dest.exists():
            dest.write_bytes(image_bytes)
        return sha256, filename

    def get_preferences(self) -> Dict[str, Any]:
        """Return all persisted user/app preferences."""
        defaults: Dict[str, Any] = {
            "language": "en",
            "default_crop": "",
            "default_plant_part": "",
            "last_viewed_record_id": None,
        }
        try:
            with self._connect() as conn:
                rows = conn.execute("SELECT key, value_json FROM preferences").fetchall()
                for r in rows:
                    try:
                        defaults[r["key"]] = json.loads(r["value_json"])
                    except json.JSONDecodeError:
                        pass
            return defaults
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to read preferences: {exc}") from exc

    def update_preferences(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Persist preference key/value pairs (never allowing secret keys)."""
        forbidden = {"gemini_api_key", "api_key", "secret", "password"}
        now = _utc_now_iso()
        try:
            with self._connect() as conn:
                for key, val in updates.items():
                    clean_key = str(key).strip()[:64]
                    if not clean_key or clean_key.lower() in forbidden:
                        continue
                    conn.execute(
                        """
                        INSERT INTO preferences (key, value_json, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value_json = excluded.value_json,
                            updated_at = excluded.updated_at
                        """,
                        (clean_key, json.dumps(val), now),
                    )
            return self.get_preferences()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to save preferences: {exc}") from exc

    def save_identification(
        self,
        result: Dict[str, Any],
        image_bytes: Optional[bytes] = None,
        image_format: str = "JPEG",
        crop: Optional[str] = None,
        plant_part: Optional[str] = None,
        lang: str = "en",
        created_at_ms: Optional[int] = None,
        client_uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save an identification record and its image safely (handling duplicates)."""
        image_sha256 = None
        image_filename = None
        if image_bytes:
            image_sha256, image_filename = self.save_uploaded_image(image_bytes, image_format)

        ts = int(created_at_ms or int(time.time() * 1000))
        crop_val = (crop or "").strip()
        part_val = (plant_part or "").strip()
        insect_name = str(result.get("name") or "Unknown")
        sci_name = str(result.get("scientific") or "N/A")
        is_insect = 1 if result.get("is_insect", True) else 0
        conf = result.get("confidence")
        model_type = str(result.get("model_type") or "")
        now = _utc_now_iso()

        # Strip transient/redundant fields before storing JSON
        stored_result = dict(result)
        stored_result.pop("image_url", None)
        stored_result.pop("record_id", None)

        if not client_uid:
            client_uid = f"rec:{ts}:{hashlib.sha1((insect_name + crop_val + part_val).encode('utf-8')).hexdigest()[:12]}"

        try:
            with self._connect() as conn:
                if client_uid:
                    existing = conn.execute(
                        "SELECT * FROM identifications WHERE client_uid = ?",
                        (client_uid,),
                    ).fetchone()
                    if existing:
                        return self._row_to_dict(existing)

                dup_by_meta = conn.execute(
                    """
                    SELECT * FROM identifications
                    WHERE created_at = ? AND crop = ? AND plant_part = ? AND insect_name = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (ts, crop_val, part_val, insect_name),
                ).fetchone()
                if dup_by_meta:
                    return self._row_to_dict(dup_by_meta)

                if image_sha256:
                    dup = conn.execute(
                        """
                        SELECT * FROM identifications
                        WHERE image_sha256 = ? AND crop = ? AND plant_part = ? AND insect_name = ?
                        ORDER BY created_at DESC LIMIT 1
                        """,
                        (image_sha256, crop_val, part_val, insect_name),
                    ).fetchone()
                    if dup:
                        conn.execute(
                            "UPDATE identifications SET created_at = ?, result_json = ?, updated_at = ? WHERE id = ?",
                            (ts, json.dumps(stored_result), now, dup["id"]),
                        )
                        refreshed = conn.execute("SELECT * FROM identifications WHERE id = ?", (dup["id"],)).fetchone()
                        return self._row_to_dict(refreshed)

                cur = conn.execute(
                    """
                    INSERT INTO identifications (
                        client_uid, created_at, image_sha256, image_filename,
                        crop, plant_part, lang, insect_name, scientific_name,
                        is_insect, confidence, model_type, result_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        client_uid,
                        ts,
                        image_sha256,
                        image_filename,
                        crop_val,
                        part_val,
                        "hi" if lang == "hi" else "en",
                        insect_name,
                        sci_name,
                        is_insect,
                        float(conf) if isinstance(conf, (int, float)) else None,
                        model_type,
                        json.dumps(stored_result),
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM identifications WHERE id = ?", (cur.lastrowid,)).fetchone()
                return self._row_to_dict(row)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to save identification: {exc}") from exc

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        result_data = json.loads(row["result_json"])
        if row["image_filename"]:
            result_data["image_url"] = f"/api/uploads/{row['image_filename']}"
        return {
            "id": row["id"],
            "client_uid": row["client_uid"],
            "timestamp": row["created_at"],
            "crop": row["crop"],
            "plant_part": row["plant_part"],
            "lang": row["lang"],
            "image_filename": row["image_filename"],
            "image_url": f"/api/uploads/{row['image_filename']}" if row["image_filename"] else None,
            "result": result_data,
        }

    def list_identifications(self, limit: int = 200) -> List[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM identifications ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(limit, 1000)),),
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list identifications: {exc}") from exc

    def get_identification(self, record_id: int) -> Optional[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM identifications WHERE id = ?", (record_id,)).fetchone()
                return self._row_to_dict(row) if row else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to read identification: {exc}") from exc

    def delete_identification(self, record_id: int) -> bool:
        try:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM identifications WHERE id = ?", (record_id,))
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete identification: {exc}") from exc

    def clear_identifications(self) -> int:
        try:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM identifications")
                return cur.rowcount
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to clear identifications: {exc}") from exc

    def export_all(self) -> Dict[str, Any]:
        """Export preferences and identification records as a portable JSON bundle (no secrets)."""
        return {
            "schema_version": MIGRATIONS[-1][0],
            "exported_at": _utc_now_iso(),
            "preferences": self.get_preferences(),
            "identifications": self.list_identifications(limit=1000),
        }

    def import_bundle(self, bundle: Dict[str, Any]) -> Dict[str, int]:
        """Import preferences and identification records safely without duplicating existing records."""
        if not isinstance(bundle, dict):
            raise StorageError("Invalid import bundle format.")

        imported_records = 0
        prefs = bundle.get("preferences")
        if isinstance(prefs, dict):
            self.update_preferences(prefs)

        records = bundle.get("identifications")
        if isinstance(records, list):
            for idx, item in enumerate(records):
                if not isinstance(item, dict) or not isinstance(item.get("result"), dict):
                    continue
                uid = item.get("client_uid") or f"import:{item.get('timestamp', 0)}:{item['result'].get('name', 'unknown')}:{idx}"
                self.save_identification(
                    result=item["result"],
                    crop=item.get("crop", ""),
                    plant_part=item.get("plant_part", ""),
                    lang=item.get("lang", "en"),
                    created_at_ms=item.get("timestamp"),
                    client_uid=str(uid),
                )
                imported_records += 1

        return {"imported_records": imported_records}
