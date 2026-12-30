"""Durable SQLite persistence, schema migrations, backups, and upload storage for AgriPest."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import zipfile

from PIL import Image, UnidentifiedImageError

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
MAX_IMPORT_ZIP_BYTES = 50 * 1024 * 1024  # 50 MB uncompressed guard
MAX_IMPORT_IMAGE_BYTES = 10 * 1024 * 1024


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


def _migrate_v2(conn: sqlite3.Connection) -> None:
    """Add treatment_advice table linked to identifications."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS treatment_advice (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            identification_id INTEGER,
            source_type TEXT NOT NULL DEFAULT 'insect',
            crop TEXT DEFAULT '',
            target_name TEXT NOT NULL,
            severity TEXT DEFAULT '',
            lang TEXT DEFAULT 'en',
            is_uncertain INTEGER DEFAULT 0,
            is_healthy INTEGER DEFAULT 0,
            advice_json TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_treatment_advice_created_at
            ON treatment_advice(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_treatment_advice_ident
            ON treatment_advice(identification_id);
        """
    )


def _migrate_v3(conn: sqlite3.Connection) -> None:
    """Add weather_alerts table for Weather-Based Pest Risk Alerts."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS weather_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            location_name TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            crop TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            risk_code TEXT NOT NULL,
            weather_timestamp TEXT DEFAULT '',
            forecast_period TEXT DEFAULT '',
            condition_signature TEXT DEFAULT '',
            lang TEXT DEFAULT 'en',
            weather_json TEXT NOT NULL,
            assessment_json TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_weather_alerts_created_at
            ON weather_alerts(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_weather_alerts_sig
            ON weather_alerts(condition_signature);
        """
    )


def _migrate_v4(conn: sqlite3.Connection) -> None:
    """Add assistant_messages table for Voice-Based AI Assistant conversation history."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS assistant_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            lang TEXT DEFAULT 'en',
            context_summary TEXT DEFAULT '',
            payload_json TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_assistant_messages_created_at
            ON assistant_messages(created_at DESC);
        """
    )


MIGRATIONS: List[Tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "initial_persistent_schema", _migrate_v1),
    (2, "treatment_advice_schema", _migrate_v2),
    (3, "weather_alerts_schema", _migrate_v3),
    (4, "assistant_messages_schema", _migrate_v4),
]


class _PgCursorWrapper:
    """Thin wrapper around psycopg2 RealDictCursor providing sqlite3-like fetchone/fetchall/lastrowid/rowcount."""

    def __init__(self, cur: Any, lastrowid: Optional[int] = None):
        self._cur = cur
        self.lastrowid = lastrowid
        self.rowcount = getattr(cur, "rowcount", 0)

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()


class _PgConnWrapper:
    """Thin wrapper around psycopg2 connection converting '?' placeholders to '%s'."""

    def __init__(self, conn: Any):
        self._conn = conn

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> _PgCursorWrapper:
        pg_sql = sql.replace("?", "%s")
        is_insert_returning = (
            (
                "INSERT INTO identifications" in pg_sql
                or "INSERT INTO treatment_advice" in pg_sql
                or "INSERT INTO weather_alerts" in pg_sql
                or "INSERT INTO assistant_messages" in pg_sql
            )
            and "RETURNING" not in pg_sql.upper()
        )
        if is_insert_returning:
            pg_sql = pg_sql.rstrip().rstrip(";") + " RETURNING id"
        cur = self._conn.cursor()
        cur.execute(pg_sql, params)
        lastrowid = None
        if is_insert_returning:
            row = cur.fetchone()
            if row:
                lastrowid = row["id"] if isinstance(row, dict) else row[0]
        return _PgCursorWrapper(cur, lastrowid=lastrowid)


class PersistentStore:
    """Manages SQLite (or optional PostgreSQL via DATABASE_URL), migrations, backups, uploads, and export/import."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        db_path: Optional[Path] = None,
        database_url: Optional[str] = None,
    ):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.uploads_dir = self.data_dir / "uploads"
        self.backups_dir = self.data_dir / "backups"
        self.db_path = Path(db_path) if db_path else Path(os.environ.get("AGRIPEST_DB_PATH", str(self.data_dir / "agripest.db")))
        self.database_url = (database_url if database_url is not None else os.environ.get("DATABASE_URL", "")).strip()
        self.is_postgres = self.database_url.startswith(("postgres://", "postgresql://"))

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        if not self.is_postgres:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._run_migrations()

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        """Open a DB connection (PostgreSQL when DATABASE_URL is set, else SQLite), commit/rollback, and close."""
        if self.is_postgres:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            conn = psycopg2.connect(self.database_url, cursor_factory=RealDictCursor, connect_timeout=15)
            try:
                with conn:
                    yield _PgConnWrapper(conn)
            finally:
                conn.close()
            return

        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _run_migrations(self) -> None:
        if self.is_postgres:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS preferences (
                            key TEXT PRIMARY KEY,
                            value_json TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS identifications (
                            id SERIAL PRIMARY KEY,
                            client_uid TEXT UNIQUE,
                            created_at BIGINT NOT NULL,
                            image_sha256 TEXT,
                            image_filename TEXT,
                            crop TEXT DEFAULT '',
                            plant_part TEXT DEFAULT '',
                            lang TEXT DEFAULT 'en',
                            insect_name TEXT NOT NULL,
                            scientific_name TEXT DEFAULT 'N/A',
                            is_insect INTEGER DEFAULT 1,
                            confidence DOUBLE PRECISION,
                            model_type TEXT DEFAULT '',
                            result_json TEXT NOT NULL,
                            notes TEXT DEFAULT '',
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_identifications_created_at ON identifications(created_at DESC)"
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS stored_images (
                            filename TEXT PRIMARY KEY,
                            content_type TEXT NOT NULL,
                            data BYTEA NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS treatment_advice (
                            id SERIAL PRIMARY KEY,
                            identification_id INTEGER,
                            source_type TEXT NOT NULL DEFAULT 'insect',
                            crop TEXT DEFAULT '',
                            target_name TEXT NOT NULL,
                            severity TEXT DEFAULT '',
                            lang TEXT DEFAULT 'en',
                            is_uncertain INTEGER DEFAULT 0,
                            is_healthy INTEGER DEFAULT 0,
                            advice_json TEXT NOT NULL,
                            created_at BIGINT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_treatment_advice_created_at ON treatment_advice(created_at DESC)"
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS weather_alerts (
                            id SERIAL PRIMARY KEY,
                            location_name TEXT NOT NULL,
                            latitude DOUBLE PRECISION,
                            longitude DOUBLE PRECISION,
                            crop TEXT NOT NULL,
                            risk_level TEXT NOT NULL,
                            risk_code TEXT NOT NULL,
                            weather_timestamp TEXT DEFAULT '',
                            forecast_period TEXT DEFAULT '',
                            condition_signature TEXT DEFAULT '',
                            lang TEXT DEFAULT 'en',
                            weather_json TEXT NOT NULL,
                            assessment_json TEXT NOT NULL,
                            created_at BIGINT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_weather_alerts_created_at ON weather_alerts(created_at DESC)"
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS assistant_messages (
                            id SERIAL PRIMARY KEY,
                            question TEXT NOT NULL,
                            answer TEXT NOT NULL,
                            lang TEXT DEFAULT 'en',
                            context_summary TEXT DEFAULT '',
                            payload_json TEXT NOT NULL,
                            created_at BIGINT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_assistant_messages_created_at ON assistant_messages(created_at DESC)"
                    )
                return
            except Exception as exc:
                logger.exception("PostgreSQL initialization failed")
                raise StorageError(f"PostgreSQL initialization failed: {exc}") from exc

        try:
            with self._connection() as conn:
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
                self.create_backup(prefix="pre_migration")

            if pending:
                with self._connection() as conn:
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
        """Create a consistent online SQLite backup inside data/backups/ and release all handles."""
        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", prefix)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_file = self.backups_dir / f"agripest_{safe_prefix}_{stamp}.db"
        try:
            with self._connection() as src, closing(sqlite3.connect(str(backup_file))) as dst:
                src.backup(dst)
                dst.commit()
            return str(backup_file)
        except sqlite3.Error as exc:
            raise StorageError(f"Backup failed: {exc}") from exc

    def restore_backup(self, backup_path: str) -> None:
        """Restore SQLite database from a verified backup file (releasing all file handles)."""
        src_path = Path(backup_path)
        if not src_path.is_file():
            raise StorageError("Backup file does not exist.")
        if self.db_path.exists():
            self.create_backup(prefix="pre_restore")
        try:
            with closing(sqlite3.connect(str(src_path))) as src, closing(sqlite3.connect(str(self.db_path))) as dst:
                src.backup(dst)
                dst.commit()
            self._run_migrations()
        except sqlite3.Error as exc:
            raise StorageError(f"Restore failed: {exc}") from exc

    def save_uploaded_image(self, image_bytes: bytes, image_format: Optional[str] = None) -> Tuple[str, str]:
        """Validate and persist image bytes in data/uploads/ deduplicated by SHA-256."""
        if not image_bytes or len(image_bytes) > MAX_IMPORT_IMAGE_BYTES:
            raise StorageError("Image payload is empty or exceeds maximum allowed size.")
        try:
            with Image.open(io.BytesIO(image_bytes)) as probe:
                detected_fmt = (probe.format or image_format or "").upper()
                if detected_fmt not in SAFE_EXT_MAP:
                    raise StorageError(f"Unsupported image format: {detected_fmt or 'unknown'}")
                probe.verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise StorageError("Invalid or corrupted image file.") from exc

        sha256 = hashlib.sha256(image_bytes).hexdigest()
        ext = SAFE_EXT_MAP[detected_fmt]
        filename = f"{sha256}{ext}"
        dest = self.uploads_dir / filename
        if not dest.exists():
            dest.write_bytes(image_bytes)
        if self.is_postgres:
            mime_map = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp", ".gif": "image/gif"}
            with self._connection() as conn:
                conn.execute(
                    """
                    INSERT INTO stored_images (filename, content_type, data, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT (filename) DO NOTHING
                    """,
                    (filename, mime_map.get(ext, "image/jpeg"), image_bytes, _utc_now_iso()),
                )
        return sha256, filename

    def get_image_bytes(self, filename: str) -> Optional[bytes]:
        """Retrieve uploaded image bytes from local disk or PostgreSQL stored_images fallback."""
        safe_name = Path(filename).name
        if not safe_name:
            return None
        local_path = self.uploads_dir / safe_name
        if local_path.is_file():
            return local_path.read_bytes()
        if self.is_postgres:
            with self._connection() as conn:
                row = conn.execute("SELECT data FROM stored_images WHERE filename = ?", (safe_name,)).fetchone()
                if row and row["data"] is not None:
                    return bytes(row["data"])
        return None

    def get_preferences(self) -> Dict[str, Any]:
        """Return all persisted user/app preferences."""
        defaults: Dict[str, Any] = {
            "language": "en",
            "default_crop": "",
            "default_plant_part": "",
            "last_viewed_record_id": None,
        }
        try:
            with self._connection() as conn:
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
            with self._connection() as conn:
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

        stored_result = dict(result)
        stored_result.pop("image_url", None)
        stored_result.pop("record_id", None)

        if not client_uid:
            client_uid = f"rec:{ts}:{hashlib.sha1((insect_name + crop_val + part_val).encode('utf-8')).hexdigest()[:12]}"

        try:
            with self._connection() as conn:
                existing = conn.execute(
                    "SELECT * FROM identifications WHERE client_uid = ?",
                    (client_uid,),
                ).fetchone()
                if existing:
                    if image_filename and not existing["image_filename"]:
                        conn.execute(
                            "UPDATE identifications SET image_sha256 = ?, image_filename = ?, updated_at = ? WHERE id = ?",
                            (image_sha256, image_filename, now, existing["id"]),
                        )
                        existing = conn.execute("SELECT * FROM identifications WHERE id = ?", (existing["id"],)).fetchone()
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
                    if image_filename and not dup_by_meta["image_filename"]:
                        conn.execute(
                            "UPDATE identifications SET image_sha256 = ?, image_filename = ?, updated_at = ? WHERE id = ?",
                            (image_sha256, image_filename, now, dup_by_meta["id"]),
                        )
                        dup_by_meta = conn.execute("SELECT * FROM identifications WHERE id = ?", (dup_by_meta["id"],)).fetchone()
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
            "image_sha256": row["image_sha256"],
            "image_filename": row["image_filename"],
            "image_url": f"/api/uploads/{row['image_filename']}" if row["image_filename"] else None,
            "result": result_data,
        }

    def list_identifications(self, limit: int = 200) -> List[Dict[str, Any]]:
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM identifications ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(limit, 1000)),),
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list identifications: {exc}") from exc

    def get_identification(self, record_id: int) -> Optional[Dict[str, Any]]:
        try:
            with self._connection() as conn:
                row = conn.execute("SELECT * FROM identifications WHERE id = ?", (record_id,)).fetchone()
                return self._row_to_dict(row) if row else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to read identification: {exc}") from exc

    def delete_identification(self, record_id: int) -> bool:
        try:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM identifications WHERE id = ?", (record_id,))
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete identification: {exc}") from exc

    def clear_identifications(self) -> int:
        try:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM identifications")
                return cur.rowcount
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to clear identifications: {exc}") from exc

    def _advice_row_to_dict(self, row: Any) -> Dict[str, Any]:
        advice_data = json.loads(row["advice_json"])
        return {
            "id": row["id"],
            "identification_id": row["identification_id"],
            "source_type": row["source_type"],
            "crop": row["crop"],
            "target_name": row["target_name"],
            "severity": row["severity"],
            "lang": row["lang"],
            "is_uncertain": bool(row["is_uncertain"]),
            "is_healthy": bool(row["is_healthy"]),
            "timestamp": row["created_at"],
            "advice": advice_data,
        }

    def save_treatment_advice(
        self,
        advice: Dict[str, Any],
        identification_id: Optional[int] = None,
        source_type: str = "insect",
        crop: Optional[str] = None,
        target_name: str = "",
        severity: Optional[str] = None,
        lang: str = "en",
        is_uncertain: bool = False,
        is_healthy: bool = False,
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        ts_ms = int(time.time() * 1000)
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO treatment_advice (
                        identification_id, source_type, crop, target_name, severity,
                        lang, is_uncertain, is_healthy, advice_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        identification_id,
                        "crop_disease" if source_type == "crop_disease" else "insect",
                        str(crop or "").strip(),
                        str(target_name or "Unknown").strip() or "Unknown",
                        str(severity or "").strip(),
                        "hi" if lang == "hi" else "en",
                        1 if is_uncertain else 0,
                        1 if is_healthy else 0,
                        json.dumps(advice),
                        ts_ms,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM treatment_advice WHERE id = ?", (cur.lastrowid,)).fetchone()
                return self._advice_row_to_dict(row)
        except Exception as exc:
            if isinstance(exc, StorageError):
                raise
            raise StorageError(f"Failed to save treatment advice: {exc}") from exc

    def list_treatment_advice(self, limit: int = 100, identification_id: Optional[int] = None) -> List[Dict[str, Any]]:
        try:
            with self._connection() as conn:
                if identification_id is not None:
                    rows = conn.execute(
                        "SELECT * FROM treatment_advice WHERE identification_id = ? ORDER BY created_at DESC LIMIT ?",
                        (int(identification_id), max(1, min(limit, 500))),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM treatment_advice ORDER BY created_at DESC LIMIT ?",
                        (max(1, min(limit, 500)),),
                    ).fetchall()
                return [self._advice_row_to_dict(r) for r in rows]
        except Exception as exc:
            raise StorageError(f"Failed to list treatment advice: {exc}") from exc

    def get_treatment_advice(self, advice_id: int) -> Optional[Dict[str, Any]]:
        try:
            with self._connection() as conn:
                row = conn.execute("SELECT * FROM treatment_advice WHERE id = ?", (advice_id,)).fetchone()
                return self._advice_row_to_dict(row) if row else None
        except Exception as exc:
            raise StorageError(f"Failed to read treatment advice: {exc}") from exc

    def delete_treatment_advice(self, advice_id: int) -> bool:
        try:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM treatment_advice WHERE id = ?", (advice_id,))
                return cur.rowcount > 0
        except Exception as exc:
            raise StorageError(f"Failed to delete treatment advice: {exc}") from exc

    def _weather_row_to_dict(self, row: Any) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "location_name": row["location_name"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "crop": row["crop"],
            "risk_level": row["risk_level"],
            "risk_code": row["risk_code"],
            "weather_timestamp": row["weather_timestamp"],
            "forecast_period": row["forecast_period"],
            "lang": row["lang"],
            "timestamp": row["created_at"],
            "weather": json.loads(row["weather_json"]),
            "assessment": json.loads(row["assessment_json"]),
        }

    def save_weather_alert(
        self,
        weather: Dict[str, Any],
        assessment: Dict[str, Any],
        crop: str,
        lang: str = "en",
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        ts_ms = int(time.time() * 1000)
        loc_name = str(weather.get("location_name") or "Unknown").strip() or "Unknown"
        lat = weather.get("latitude")
        lon = weather.get("longitude")
        wx_ts = str(weather.get("observed_time") or "")
        period = str(weather.get("forecast_period") or "")
        risk_level = str(assessment.get("risk_level") or "Uncertain")
        risk_code = str(assessment.get("risk_code") or "uncertain")
        cur_wx = weather.get("current") or {}
        sig_raw = f"{loc_name.lower()}|{crop.strip().lower()}|{wx_ts}|{cur_wx.get('temperature_c')}|{cur_wx.get('humidity_pct')}|{risk_code}"
        sig = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()

        try:
            with self._connection() as conn:
                existing = conn.execute(
                    "SELECT * FROM weather_alerts WHERE condition_signature = ? ORDER BY created_at DESC LIMIT 1",
                    (sig,),
                ).fetchone()
                if existing:
                    out = self._weather_row_to_dict(existing)
                    out["deduplicated"] = True
                    return out

                cur = conn.execute(
                    """
                    INSERT INTO weather_alerts (
                        location_name, latitude, longitude, crop, risk_level, risk_code,
                        weather_timestamp, forecast_period, condition_signature, lang,
                        weather_json, assessment_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        loc_name,
                        float(lat) if isinstance(lat, (int, float)) else None,
                        float(lon) if isinstance(lon, (int, float)) else None,
                        str(crop or "General").strip() or "General",
                        risk_level,
                        risk_code,
                        wx_ts,
                        period,
                        sig,
                        "hi" if lang == "hi" else "en",
                        json.dumps(weather),
                        json.dumps(assessment),
                        ts_ms,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM weather_alerts WHERE id = ?", (cur.lastrowid,)).fetchone()
                out = self._weather_row_to_dict(row)
                out["deduplicated"] = False
                return out
        except Exception as exc:
            if isinstance(exc, StorageError):
                raise
            raise StorageError(f"Failed to save weather alert: {exc}") from exc

    def list_weather_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM weather_alerts ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(limit, 500)),),
                ).fetchall()
                return [self._weather_row_to_dict(r) for r in rows]
        except Exception as exc:
            raise StorageError(f"Failed to list weather alerts: {exc}") from exc

    def get_weather_alert(self, alert_id: int) -> Optional[Dict[str, Any]]:
        try:
            with self._connection() as conn:
                row = conn.execute("SELECT * FROM weather_alerts WHERE id = ?", (alert_id,)).fetchone()
                return self._weather_row_to_dict(row) if row else None
        except Exception as exc:
            raise StorageError(f"Failed to read weather alert: {exc}") from exc

    def delete_weather_alert(self, alert_id: int) -> bool:
        try:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM weather_alerts WHERE id = ?", (alert_id,))
                return cur.rowcount > 0
        except Exception as exc:
            raise StorageError(f"Failed to delete weather alert: {exc}") from exc

    def _assistant_row_to_dict(self, row: Any) -> Dict[str, Any]:
        payload = json.loads(row["payload_json"])
        return {
            "id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "lang": row["lang"],
            "context_summary": row["context_summary"],
            "timestamp": row["created_at"],
            "payload": payload,
        }

    def save_assistant_message(
        self,
        question: str,
        payload: Dict[str, Any],
        lang: str = "en",
        context_summary: str = "",
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        ts_ms = int(time.time() * 1000)
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO assistant_messages (
                        question, answer, lang, context_summary, payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(question).strip(),
                        str(payload.get("answer") or "").strip(),
                        "hi" if lang == "hi" else "en",
                        str(context_summary or "").strip(),
                        json.dumps(payload),
                        ts_ms,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM assistant_messages WHERE id = ?", (cur.lastrowid,)).fetchone()
                return self._assistant_row_to_dict(row)
        except Exception as exc:
            if isinstance(exc, StorageError):
                raise
            raise StorageError(f"Failed to save assistant message: {exc}") from exc

    def list_assistant_messages(self, limit: int = 50) -> List[Dict[str, Any]]:
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM assistant_messages ORDER BY created_at ASC LIMIT ?",
                    (max(1, min(limit, 500)),),
                ).fetchall()
                return [self._assistant_row_to_dict(r) for r in rows]
        except Exception as exc:
            raise StorageError(f"Failed to list assistant messages: {exc}") from exc

    def delete_assistant_message(self, msg_id: int) -> bool:
        try:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM assistant_messages WHERE id = ?", (msg_id,))
                return cur.rowcount > 0
        except Exception as exc:
            raise StorageError(f"Failed to delete assistant message: {exc}") from exc

    def clear_assistant_messages(self) -> int:
        try:
            with self._connection() as conn:
                cur = conn.execute("DELETE FROM assistant_messages")
                return cur.rowcount
        except Exception as exc:
            raise StorageError(f"Failed to clear assistant messages: {exc}") from exc

    def export_all(self) -> Dict[str, Any]:
        """Export preferences, identification records, saved treatment advice, weather alerts, and assistant messages."""
        return {
            "schema_version": MIGRATIONS[-1][0],
            "exported_at": _utc_now_iso(),
            "preferences": self.get_preferences(),
            "identifications": self.list_identifications(limit=1000),
            "treatment_advice": self.list_treatment_advice(limit=1000),
            "weather_alerts": self.list_weather_alerts(limit=500),
            "assistant_messages": self.list_assistant_messages(limit=500),
        }

    def export_zip_bytes(self) -> bytes:
        """Export manifest.json plus all referenced image files from data/uploads/ as a ZIP archive."""
        bundle = self.export_all()
        buf = io.BytesIO()
        added_images = set()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(bundle, indent=2))
            for item in bundle["identifications"]:
                fname = item.get("image_filename")
                if not fname or fname in added_images:
                    continue
                img_data = self.get_image_bytes(fname)
                if img_data is not None:
                    zf.writestr(f"images/{Path(fname).name}", img_data)
                    added_images.add(fname)
        return buf.getvalue()

    def import_bundle(self, bundle: Dict[str, Any], image_map: Optional[Dict[str, bytes]] = None) -> Dict[str, int]:
        """Import preferences, identification records, and optional image bytes safely without duplicates."""
        if not isinstance(bundle, dict):
            raise StorageError("Invalid import bundle format.")

        imported_records = 0
        restored_images = 0
        prefs = bundle.get("preferences")
        if isinstance(prefs, dict):
            self.update_preferences(prefs)

        records = bundle.get("identifications")
        if isinstance(records, list):
            for idx, item in enumerate(records):
                if not isinstance(item, dict) or not isinstance(item.get("result"), dict):
                    continue
                img_bytes = None
                fname = item.get("image_filename")
                if image_map and fname and Path(fname).name in image_map:
                    img_bytes = image_map[Path(fname).name]
                elif isinstance(item.get("image_base64"), str):
                    import base64
                    try:
                        raw = item["image_base64"].split(",", 1)[-1]
                        img_bytes = base64.b64decode(raw, validate=True)
                    except Exception:
                        img_bytes = None

                uid = item.get("client_uid") or f"import:{item.get('timestamp', 0)}:{item['result'].get('name', 'unknown')}:{idx}"
                try:
                    saved = self.save_identification(
                        result=item["result"],
                        image_bytes=img_bytes,
                        crop=item.get("crop", ""),
                        plant_part=item.get("plant_part", ""),
                        lang=item.get("lang", "en"),
                        created_at_ms=item.get("timestamp"),
                        client_uid=str(uid),
                    )
                    if img_bytes and saved.get("image_filename"):
                        restored_images += 1
                except StorageError as exc:
                    # Skip corrupted/invalid image bytes gracefully while preserving record metadata
                    logger.warning("Skipping invalid image during import (%s): %s", uid, exc)
                    self.save_identification(
                        result=item["result"],
                        image_bytes=None,
                        crop=item.get("crop", ""),
                        plant_part=item.get("plant_part", ""),
                        lang=item.get("lang", "en"),
                        created_at_ms=item.get("timestamp"),
                        client_uid=str(uid),
                    )
                imported_records += 1

        return {"imported_records": imported_records, "restored_images": restored_images}

    def import_zip_bytes(self, zip_bytes: bytes) -> Dict[str, int]:
        """Safely extract manifest.json and images/* from an exported ZIP archive."""
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                infos = zf.infolist()
                total_size = sum(info.file_size for info in infos)
                if total_size > MAX_IMPORT_ZIP_BYTES:
                    raise StorageError("Import archive exceeds maximum allowed uncompressed size.")
                if "manifest.json" not in zf.namelist():
                    raise StorageError("Import archive is missing manifest.json.")

                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                image_map: Dict[str, bytes] = {}
                for info in infos:
                    if info.is_dir():
                        continue
                    norm = info.filename.replace("\\", "/")
                    if norm.startswith("images/") and ".." not in norm:
                        base_name = Path(norm).name
                        if base_name and info.file_size <= MAX_IMPORT_IMAGE_BYTES:
                            image_map[base_name] = zf.read(info.filename)
                return self.import_bundle(manifest, image_map=image_map)
        except (zipfile.BadZipFile, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise StorageError(f"Invalid import ZIP archive: {exc}") from exc
