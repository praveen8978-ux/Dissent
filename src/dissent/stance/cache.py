import hashlib
import json
import sqlite3
from pathlib import Path


class StanceCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS stance (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.conn.commit()

    @staticmethod
    def key(model: str, claim: str, passage: str) -> str:
        raw = f"{model}\x1f{claim}\x1f{passage}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> dict | None:
        row = self.conn.execute("SELECT value FROM stance WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put_many(self, items: dict[str, dict]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO stance (key, value) VALUES (?, ?)",
            [(k, json.dumps(v)) for k, v in items.items()],
        )
        self.conn.commit()