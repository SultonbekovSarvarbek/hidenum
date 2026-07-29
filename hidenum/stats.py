"""Usage stats: a tiny SQLite log of who sent what and how it went.

Every processed photo becomes one row in `events`; `users` keeps first/last seen
so we can count newcomers. Everything else is derived with plain SQL at read
time - the volumes here (a few thousand rows a month) never justify counters.
"""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

DB_PATH = Path(os.getenv("STATS_DB_PATH", "data/stats.db"))

DAY = 86400.0

_conn: sqlite3.Connection | None = None
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id    INTEGER PRIMARY KEY,
    username   TEXT,
    first_seen REAL NOT NULL,
    last_seen  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    user_id     INTEGER NOT NULL,
    status      TEXT NOT NULL,          -- ok | no_plates | error
    plates      INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER,
    size_kb     INTEGER
);

CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_user ON events(user_id);
"""


def _connect() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        # The handle is shared across the threads asyncio.to_thread hands us, so
        # every use has to go through _lock.
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
        _conn.commit()
    return _conn


def touch_user(user_id: int, username: str | None) -> None:
    """Remember that we have seen this user (also called from /start)."""
    now = time.time()
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT INTO users (user_id, username, first_seen, last_seen)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                last_seen = excluded.last_seen,
                username  = COALESCE(excluded.username, users.username)
            """,
            (user_id, username, now, now),
        )
        conn.commit()


def record(
    user_id: int,
    username: str | None,
    status: str,
    plates: int = 0,
    duration_ms: int | None = None,
    size_kb: int | None = None,
) -> None:
    now = time.time()
    with _lock:
        conn = _connect()
        conn.execute(
            """
            INSERT INTO users (user_id, username, first_seen, last_seen)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                last_seen = excluded.last_seen,
                username  = COALESCE(excluded.username, users.username)
            """,
            (user_id, username, now, now),
        )
        conn.execute(
            "INSERT INTO events (ts, user_id, status, plates, duration_ms, size_kb)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (now, user_id, status, plates, duration_ms, size_kb),
        )
        conn.commit()


@dataclass
class TopUser:
    user_id: int
    username: str | None
    photos: int


@dataclass
class Snapshot:
    users_total: int
    users_new_24h: int
    users_new_7d: int
    users_active_24h: int
    users_active_7d: int
    photos_total: int
    photos_24h: int
    photos_7d: int
    plates_total: int
    ok_total: int
    no_plates_total: int
    errors_total: int
    avg_ms: float | None
    p90_ms: float | None
    top_users: list[TopUser]
    since: float | None


def snapshot(top_n: int = 5) -> Snapshot:
    now = time.time()
    d1, d7 = now - DAY, now - 7 * DAY

    with _lock:
        conn = _connect()

        def scalar(sql: str, params: tuple = ()) -> int:
            return conn.execute(sql, params).fetchone()[0] or 0

        users_total = scalar("SELECT COUNT(*) FROM users")
        users_new_24h = scalar("SELECT COUNT(*) FROM users WHERE first_seen >= ?", (d1,))
        users_new_7d = scalar("SELECT COUNT(*) FROM users WHERE first_seen >= ?", (d7,))
        users_active_24h = scalar(
            "SELECT COUNT(DISTINCT user_id) FROM events WHERE ts >= ?", (d1,)
        )
        users_active_7d = scalar(
            "SELECT COUNT(DISTINCT user_id) FROM events WHERE ts >= ?", (d7,)
        )

        photos_total = scalar("SELECT COUNT(*) FROM events")
        photos_24h = scalar("SELECT COUNT(*) FROM events WHERE ts >= ?", (d1,))
        photos_7d = scalar("SELECT COUNT(*) FROM events WHERE ts >= ?", (d7,))

        plates_total = scalar("SELECT SUM(plates) FROM events")
        ok_total = scalar("SELECT COUNT(*) FROM events WHERE status = 'ok'")
        no_plates_total = scalar(
            "SELECT COUNT(*) FROM events WHERE status = 'no_plates'"
        )
        errors_total = scalar("SELECT COUNT(*) FROM events WHERE status = 'error'")

        avg_ms = conn.execute(
            "SELECT AVG(duration_ms) FROM events WHERE duration_ms IS NOT NULL"
        ).fetchone()[0]

        # No percentile function in stock SQLite - offset into the sorted column.
        timed = scalar("SELECT COUNT(*) FROM events WHERE duration_ms IS NOT NULL")
        p90_ms = None
        if timed:
            offset = max(0, math.ceil(timed * 0.9) - 1)  # nearest-rank percentile
            p90_ms = conn.execute(
                "SELECT duration_ms FROM events WHERE duration_ms IS NOT NULL"
                " ORDER BY duration_ms LIMIT 1 OFFSET ?",
                (offset,),
            ).fetchone()[0]

        top_users = [
            TopUser(row["user_id"], row["username"], row["photos"])
            for row in conn.execute(
                "SELECT e.user_id, u.username, COUNT(*) AS photos"
                " FROM events e LEFT JOIN users u ON u.user_id = e.user_id"
                " GROUP BY e.user_id ORDER BY photos DESC LIMIT ?",
                (top_n,),
            )
        ]

        since = conn.execute("SELECT MIN(first_seen) FROM users").fetchone()[0]

    return Snapshot(
        users_total=users_total,
        users_new_24h=users_new_24h,
        users_new_7d=users_new_7d,
        users_active_24h=users_active_24h,
        users_active_7d=users_active_7d,
        photos_total=photos_total,
        photos_24h=photos_24h,
        photos_7d=photos_7d,
        plates_total=plates_total,
        ok_total=ok_total,
        no_plates_total=no_plates_total,
        errors_total=errors_total,
        avg_ms=avg_ms,
        p90_ms=p90_ms,
        top_users=top_users,
        since=since,
    )
