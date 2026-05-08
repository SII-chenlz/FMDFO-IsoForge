from __future__ import annotations

import sqlite3
from pathlib import Path


class PackedSampleWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=DELETE")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS samples ("
            "mol_id TEXT PRIMARY KEY, "
            "payload BLOB NOT NULL)"
        )

    def write(self, mol_id: str, payload: bytes) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO samples (mol_id, payload) VALUES (?, ?)",
            (str(mol_id), sqlite3.Binary(payload)),
        )

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def __enter__(self) -> "PackedSampleWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.conn.commit()
        self.conn.close()


class PackedSampleReader:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self.conn is None:
            self.conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        return self.conn

    def read(self, mol_id: str) -> bytes:
        row = self._connect().execute("SELECT payload FROM samples WHERE mol_id = ?", (str(mol_id),)).fetchone()
        if row is None:
            raise KeyError(f"Sample {mol_id!r} was not found in {self.path}.")
        return bytes(row[0])

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
