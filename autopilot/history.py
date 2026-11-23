"""SQLite record of every video the pipeline has made.

It serves two jobs: keeping topics from repeating, and remembering which
rendered videos still need uploading.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

STATUS_RENDERED = "rendered"
STATUS_UPLOADED = "uploaded"
# Held back by the curator: not uploaded until approved.
STATUS_NEEDS_REVIEW = "needs_review"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    video_path TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    status TEXT NOT NULL,
    youtube_id TEXT,
    created_at TEXT NOT NULL
)
"""


@dataclass(frozen=True)
class VideoRecord:
    id: int
    topic: str
    video_path: str
    metadata: dict
    status: str
    youtube_id: str | None


class History:
    def __init__(self, db_path: Path):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def add_rendered(
        self, topic: str, video_path: str, metadata: dict, needs_review: bool = False
    ) -> int:
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO videos (topic, video_path, metadata_json, status, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    topic,
                    video_path,
                    json.dumps(metadata, ensure_ascii=False),
                    STATUS_NEEDS_REVIEW if needs_review else STATUS_RENDERED,
                    datetime.now(UTC).isoformat(),
                ),
            )
            return int(cursor.lastrowid)

    def mark_uploaded(self, record_id: int, youtube_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE videos SET status = ?, youtube_id = ? WHERE id = ?",
                (STATUS_UPLOADED, youtube_id, record_id),
            )

    def approve(self, record_id: int) -> bool:
        """Release a held video for upload; False if it was not on hold."""
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "UPDATE videos SET status = ? WHERE id = ? AND status = ?",
                (STATUS_RENDERED, record_id, STATUS_NEEDS_REVIEW),
            )
            return cursor.rowcount == 1

    def recent_topics(self, limit: int = 200) -> list[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT topic FROM videos ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [row[0] for row in rows]

    def uploaded(self) -> list[VideoRecord]:
        return self._select("WHERE status = ? ORDER BY id", (STATUS_UPLOADED,))

    def pending_uploads(self) -> list[VideoRecord]:
        return self._select("WHERE status = ? ORDER BY id", (STATUS_RENDERED,))

    def all_records(self) -> list[VideoRecord]:
        return self._select("ORDER BY id", ())

    def _select(self, clause: str, params: tuple) -> list[VideoRecord]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, topic, video_path, metadata_json, status, youtube_id"
                f" FROM videos {clause}",
                params,
            ).fetchall()
        return [
            VideoRecord(
                id=row[0],
                topic=row[1],
                video_path=row[2],
                metadata=json.loads(row[3]),
                status=row[4],
                youtube_id=row[5],
            )
            for row in rows
        ]
