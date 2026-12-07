"""SQLite persistence layer for AI Image Generation Studio.

Handles generation history, image metadata, favorite images, favorite/recent/custom
styles, style combinations, active style selection, and user settings.
Automatically detects Hugging Face Spaces persistent `/data` mount when available.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_SETTINGS: dict[str, str] = {
    "image_model": os.getenv("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1"),
    "text_model": os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite"),
    "default_aspect_ratio": "1:1",
    "output_format": "PNG",
    "auto_enhance": "false",
    "default_variations": "1",
}


def resolve_storage_dir(explicit_dir: str | Path | None = None) -> tuple[Path, bool, str]:
    """Determine the storage directory and whether it is persistent on HF Spaces.

    Returns:
        Tuple of (storage_path, is_persistent_hf_mount, storage_note).
    """
    if explicit_dir is not None:
        path = Path(explicit_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path, False, f"Using configured storage directory: {path}"

    env_dir = os.getenv("STORAGE_DIR", "").strip()
    if env_dir:
        path = Path(env_dir)
        path.mkdir(parents=True, exist_ok=True)
        is_hf = str(path).startswith("/data")
        return path, is_hf, f"Using STORAGE_DIR environment path: {path}"

    hf_persistent = Path("/data")
    if hf_persistent.exists() and hf_persistent.is_dir() and os.access(hf_persistent, os.W_OK):
        app_dir = hf_persistent / "ai-image-generation-studio"
        app_dir.mkdir(parents=True, exist_ok=True)
        return app_dir, True, f"Hugging Face Persistent Storage detected at {app_dir}"

    local_dir = Path(__file__).resolve().parent.parent / "data"
    local_dir.mkdir(parents=True, exist_ok=True)
    return (
        local_dir,
        False,
        f"Using local directory ({local_dir}). Note: Hugging Face Spaces without Persistent Storage resets container disk on restart.",
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DatabaseManager:
    """Thread-safe SQLite database manager using parameterized queries."""

    def __init__(self, db_path: str | Path | None = None, storage_dir: str | Path | None = None) -> None:
        resolved_dir, is_persistent, storage_note = resolve_storage_dir(storage_dir)
        self.storage_dir = resolved_dir
        self.images_dir = self.storage_dir / "generated_images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.is_persistent_storage = is_persistent
        self.storage_note = storage_note
        self.db_path = Path(db_path) if db_path is not None else (self.storage_dir / "studio.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS generations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    enhanced_prompt TEXT DEFAULT '',
                    negative_prompt TEXT DEFAULT '',
                    styles_json TEXT DEFAULT '[]',
                    aspect_ratio TEXT NOT NULL DEFAULT '1:1',
                    model_name TEXT NOT NULL,
                    file_path TEXT DEFAULT '',
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    file_format TEXT DEFAULT 'PNG',
                    is_favorite INTEGER NOT NULL DEFAULT 0,
                    parent_id INTEGER DEFAULT NULL,
                    status TEXT NOT NULL DEFAULT 'success',
                    error_message TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_generations_created ON generations(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_generations_favorite ON generations(is_favorite);

                CREATE TABLE IF NOT EXISTS favorite_styles (
                    style_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recent_styles (
                    style_id TEXT PRIMARY KEY,
                    last_used_at TEXT NOT NULL,
                    use_count INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS custom_styles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    style_id TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    prompt_modifier TEXT NOT NULL,
                    tags_json TEXT DEFAULT '[]',
                    palette_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS style_combinations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    style_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS selected_styles (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    style_ids_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            now = _utc_now()
            conn.execute(
                "INSERT OR IGNORE INTO selected_styles (id, style_ids_json, updated_at) VALUES (1, '[]', ?)",
                (now,),
            )
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO user_settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (key, value, now),
                )

    # ------------------------------------------------------------------
    # Generations & Image History
    # ------------------------------------------------------------------
    def add_generation(
        self,
        *,
        prompt: str,
        model_name: str,
        aspect_ratio: str = "1:1",
        enhanced_prompt: str = "",
        negative_prompt: str = "",
        styles: list[str] | None = None,
        file_path: str = "",
        width: int = 0,
        height: int = 0,
        file_format: str = "PNG",
        is_favorite: bool = False,
        parent_id: int | None = None,
        status: str = "success",
        error_message: str = "",
    ) -> int:
        now = _utc_now()
        styles_json = json.dumps(styles or [])
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO generations (
                    prompt, enhanced_prompt, negative_prompt, styles_json,
                    aspect_ratio, model_name, file_path, width, height,
                    file_format, is_favorite, parent_id, status, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt,
                    enhanced_prompt,
                    negative_prompt,
                    styles_json,
                    aspect_ratio,
                    model_name,
                    file_path,
                    width,
                    height,
                    file_format,
                    1 if is_favorite else 0,
                    parent_id,
                    status,
                    error_message,
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def _row_to_generation(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        try:
            item["styles"] = json.loads(item.get("styles_json") or "[]")
        except json.JSONDecodeError:
            item["styles"] = []
        item["is_favorite"] = bool(item.get("is_favorite", 0))
        return item

    def get_generation(self, generation_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM generations WHERE id = ?", (generation_id,)).fetchone()
            return self._row_to_generation(row) if row else None

    def list_generations(
        self,
        *,
        search: str = "",
        aspect_ratio: str = "All",
        favorites_only: bool = False,
        status: str = "All",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM generations WHERE 1=1"
        params: list[Any] = []

        if search.strip():
            like = f"%{search.strip()}%"
            query += " AND (prompt LIKE ? OR enhanced_prompt LIKE ? OR styles_json LIKE ? OR model_name LIKE ?)"
            params.extend([like, like, like, like])

        if aspect_ratio and aspect_ratio != "All":
            query += " AND aspect_ratio = ?"
            params.append(aspect_ratio)

        if favorites_only:
            query += " AND is_favorite = 1"

        if status and status != "All":
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_generation(r) for r in rows]

    def set_favorite_image(self, generation_id: int, is_favorite: bool) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE generations SET is_favorite = ? WHERE id = ?",
                (1 if is_favorite else 0, generation_id),
            )
            return cur.rowcount > 0

    def toggle_favorite_image(self, generation_id: int) -> bool | None:
        gen = self.get_generation(generation_id)
        if not gen:
            return None
        new_val = not gen["is_favorite"]
        self.set_favorite_image(generation_id, new_val)
        return new_val

    def delete_generation(self, generation_id: int, delete_file: bool = True) -> bool:
        gen = self.get_generation(generation_id)
        if not gen:
            return False
        if delete_file and gen.get("file_path"):
            path = Path(gen["file_path"])
            if path.exists() and path.is_file():
                try:
                    path.unlink()
                except OSError:
                    pass
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM generations WHERE id = ?", (generation_id,))
            return cur.rowcount > 0

    def clear_history(self, keep_favorites: bool = True) -> int:
        with self._connect() as conn:
            if keep_favorites:
                rows = conn.execute("SELECT id, file_path FROM generations WHERE is_favorite = 0").fetchall()
                cur = conn.execute("DELETE FROM generations WHERE is_favorite = 0")
            else:
                rows = conn.execute("SELECT id, file_path FROM generations").fetchall()
                cur = conn.execute("DELETE FROM generations")
            for r in rows:
                if r["file_path"]:
                    p = Path(r["file_path"])
                    if p.exists() and p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            return cur.rowcount

    # ------------------------------------------------------------------
    # Styles: Favorites, Recents, Custom, Active Selection, Combinations
    # ------------------------------------------------------------------
    def get_favorite_styles(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT style_id FROM favorite_styles ORDER BY created_at DESC").fetchall()
            return [r["style_id"] for r in rows]

    def set_favorite_style(self, style_id: str, favorite: bool) -> None:
        with self._connect() as conn:
            if favorite:
                conn.execute(
                    "INSERT OR REPLACE INTO favorite_styles (style_id, created_at) VALUES (?, ?)",
                    (style_id, _utc_now()),
                )
            else:
                conn.execute("DELETE FROM favorite_styles WHERE style_id = ?", (style_id,))

    def toggle_favorite_style(self, style_id: str) -> bool:
        favs = set(self.get_favorite_styles())
        new_state = style_id not in favs
        self.set_favorite_style(style_id, new_state)
        return new_state

    def record_recent_styles(self, style_ids: list[str]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            for sid in style_ids:
                if not sid:
                    continue
                conn.execute(
                    """
                    INSERT INTO recent_styles (style_id, last_used_at, use_count)
                    VALUES (?, ?, 1)
                    ON CONFLICT(style_id) DO UPDATE SET
                        last_used_at = excluded.last_used_at,
                        use_count = recent_styles.use_count + 1
                    """,
                    (sid, now),
                )

    def get_recent_styles(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT style_id, last_used_at, use_count FROM recent_styles ORDER BY last_used_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_custom_style(
        self,
        *,
        style_id: str,
        name: str,
        category: str,
        description: str,
        prompt_modifier: str,
        tags: list[str] | None = None,
        palette: list[str] | None = None,
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO custom_styles (
                    style_id, name, category, description, prompt_modifier,
                    tags_json, palette_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    style_id,
                    name.strip(),
                    category.strip(),
                    description.strip(),
                    prompt_modifier.strip(),
                    json.dumps(tags or []),
                    json.dumps(palette or ["#6366F1", "#EC4899", "#0F172A"]),
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def list_custom_styles(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM custom_styles ORDER BY created_at DESC").fetchall()
            results = []
            for r in rows:
                item = dict(r)
                item["tags"] = json.loads(item.get("tags_json") or "[]")
                item["palette"] = json.loads(item.get("palette_json") or "[]")
                item["is_custom"] = True
                results.append(item)
            return results

    def delete_custom_style(self, style_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM favorite_styles WHERE style_id = ?", (style_id,))
            conn.execute("DELETE FROM recent_styles WHERE style_id = ?", (style_id,))
            cur = conn.execute("DELETE FROM custom_styles WHERE style_id = ?", (style_id,))
            return cur.rowcount > 0

    def save_style_combination(self, name: str, style_ids: list[str]) -> int:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO style_combinations (name, style_ids_json, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    style_ids_json = excluded.style_ids_json,
                    created_at = excluded.created_at
                """,
                (name.strip(), json.dumps(style_ids), now),
            )
            row = conn.execute("SELECT id FROM style_combinations WHERE name = ?", (name.strip(),)).fetchone()
            return int(row["id"])

    def list_style_combinations(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM style_combinations ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["style_ids"] = json.loads(d.get("style_ids_json") or "[]")
                out.append(d)
            return out

    def delete_style_combination(self, name: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM style_combinations WHERE name = ?", (name,))
            return cur.rowcount > 0

    def set_selected_styles(self, style_ids: list[str]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE selected_styles SET style_ids_json = ?, updated_at = ? WHERE id = 1",
                (json.dumps(style_ids), _utc_now()),
            )

    def get_selected_styles(self) -> list[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT style_ids_json FROM selected_styles WHERE id = 1").fetchone()
            if not row:
                return []
            try:
                return json.loads(row["style_ids_json"])
            except json.JSONDecodeError:
                return []

    # ------------------------------------------------------------------
    # User Settings & Dashboard Statistics
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM user_settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def get_all_settings(self) -> dict[str, str]:
        settings = dict(DEFAULT_SETTINGS)
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM user_settings").fetchall()
            for r in rows:
                settings[r["key"]] = r["value"]
        return settings

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, str(value), _utc_now()),
            )

    def update_settings(self, updates: dict[str, Any]) -> dict[str, str]:
        for k, v in updates.items():
            self.set_setting(k, str(v))
        return self.get_all_settings()

    def get_dashboard_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM generations WHERE status = 'success'").fetchone()["c"]
            failed = conn.execute("SELECT COUNT(*) AS c FROM generations WHERE status != 'success'").fetchone()["c"]
            fav_images = conn.execute(
                "SELECT COUNT(*) AS c FROM generations WHERE status = 'success' AND is_favorite = 1"
            ).fetchone()["c"]
            fav_styles = conn.execute("SELECT COUNT(*) AS c FROM favorite_styles").fetchone()["c"]
            custom_styles = conn.execute("SELECT COUNT(*) AS c FROM custom_styles").fetchone()["c"]
            combinations = conn.execute("SELECT COUNT(*) AS c FROM style_combinations").fetchone()["c"]
            ar_rows = conn.execute(
                """
                SELECT aspect_ratio, COUNT(*) AS count
                FROM generations
                WHERE status = 'success'
                GROUP BY aspect_ratio
                ORDER BY count DESC
                """
            ).fetchall()
            model_rows = conn.execute(
                """
                SELECT model_name, COUNT(*) AS count
                FROM generations
                WHERE status = 'success'
                GROUP BY model_name
                ORDER BY count DESC
                """
            ).fetchall()
        return {
            "total_images": total,
            "failed_generations": failed,
            "favorite_images": fav_images,
            "favorite_styles": fav_styles,
            "custom_styles": custom_styles,
            "saved_combinations": combinations,
            "aspect_ratio_breakdown": [dict(r) for r in ar_rows],
            "model_breakdown": [dict(r) for r in model_rows],
        }
