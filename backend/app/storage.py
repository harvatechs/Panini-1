"""Zero-maintenance SQLite translation cache, history, and telemetry store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class TranslationStore:
    """Thread-safe SQLite store with persistent WAL connection and amortized LRU pruning."""

    def __init__(self, db_path: Path, max_cache_rows: int = 50_000, max_history_rows: int = 500) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_cache_rows = max_cache_rows
        self.max_history_rows = max_history_rows
        self._lock = threading.Lock()
        self._write_ops = 0
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS translation_cache (
                    cache_key TEXT PRIMARY KEY,
                    source_lang TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    model TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    last_accessed REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cache_accessed ON translation_cache(last_accessed);

                CREATE TABLE IF NOT EXISTS translation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    source_lang TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    cached INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    total_requests INTEGER NOT NULL DEFAULT 0,
                    cache_hits INTEGER NOT NULL DEFAULT 0,
                    total_chars INTEGER NOT NULL DEFAULT 0,
                    total_latency_ms REAL NOT NULL DEFAULT 0.0
                );
                INSERT OR IGNORE INTO telemetry (id) VALUES (1);
                """
            )

    @staticmethod
    def make_cache_key(
        *,
        source_text: str,
        source_lang: str,
        target_lang: str,
        mode: str,
        options: dict[str, Any],
        model: str,
    ) -> str:
        payload = json.dumps(
            {
                "text": source_text,
                "src": source_lang,
                "tgt": target_lang,
                "mode": mode,
                "opts": options,
                "model": model,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_cached(self, cache_key: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT translated_text, model, backend FROM translation_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE translation_cache SET hit_count = hit_count + 1, last_accessed = ? WHERE cache_key = ?",
                (now, cache_key),
            )
            return dict(row)

    def put_cached(
        self,
        *,
        cache_key: str,
        source_lang: str,
        target_lang: str,
        mode: str,
        translated_text: str,
        model: str,
        backend: str,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO translation_cache
                    (cache_key, source_lang, target_lang, mode, translated_text, model, backend, hit_count, last_accessed)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    translated_text = excluded.translated_text,
                    last_accessed = excluded.last_accessed
                """,
                (cache_key, source_lang, target_lang, mode, translated_text, model, backend, now),
            )
            self._write_ops += 1
            if self._write_ops % 50 == 0:
                count = self._conn.execute("SELECT COUNT(*) FROM translation_cache").fetchone()[0]
                if count > self.max_cache_rows:
                    overflow = count - self.max_cache_rows
                    self._conn.execute(
                        "DELETE FROM translation_cache WHERE cache_key IN "
                        "(SELECT cache_key FROM translation_cache ORDER BY last_accessed ASC LIMIT ?)",
                        (overflow,),
                    )

    def record_history_and_metrics(
        self,
        *,
        source_text: str,
        translated_text: str,
        source_lang: str,
        target_lang: str,
        mode: str,
        backend: str,
        latency_ms: float,
        cached: bool,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO translation_history
                    (source_text, translated_text, source_lang, target_lang, mode, backend, latency_ms, cached, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_text[:4000],
                    translated_text[:4000],
                    source_lang,
                    target_lang,
                    mode,
                    backend,
                    latency_ms,
                    1 if cached else 0,
                    now,
                ),
            )
            self._write_ops += 1
            if self._write_ops % 50 == 0:
                self._conn.execute(
                    "DELETE FROM translation_history WHERE id NOT IN "
                    "(SELECT id FROM translation_history ORDER BY id DESC LIMIT ?)",
                    (self.max_history_rows,),
                )
            self._conn.execute(
                """
                UPDATE telemetry SET
                    total_requests = total_requests + 1,
                    cache_hits = cache_hits + ?,
                    total_chars = total_chars + ?,
                    total_latency_ms = total_latency_ms + ?
                WHERE id = 1
                """,
                (1 if cached else 0, len(source_text), latency_ms),
            )

    def get_history(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, source_text, translated_text, source_lang, target_lang, mode, backend, latency_ms, cached, created_at "
                "FROM translation_history ORDER BY id DESC LIMIT ?",
                (min(max(limit, 1), 100),),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_history(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM translation_history")

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            t = dict(self._conn.execute("SELECT * FROM telemetry WHERE id = 1").fetchone())
            cache_entries = self._conn.execute("SELECT COUNT(*) FROM translation_cache").fetchone()[0]
            total_req = t["total_requests"]
            return {
                "total_requests": total_req,
                "cache_hits": t["cache_hits"],
                "cache_hit_rate": round((t["cache_hits"] / total_req) * 100, 1) if total_req else 0.0,
                "cache_entries": cache_entries,
                "total_chars_translated": t["total_chars"],
                "avg_latency_ms": round(t["total_latency_ms"] / total_req, 2) if total_req else 0.0,
            }
