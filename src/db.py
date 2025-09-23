import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

try:
    import psycopg
    from psycopg.rows import tuple_row
except Exception:
    psycopg = None  # type: ignore


DEFAULT_SQLITE_PATH = Path(".artifacts/store.db")
DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)


class BlobStore(Protocol):
    def insert(self, data: bytes, name: str, mime: str) -> str: ...
    def get(self, fid: str) -> tuple[bytes, str, str]: ...


@dataclass(slots=True)
class SqliteBlobStore:
    path: Path = DEFAULT_SQLITE_PATH

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS files (
                id TEXT PRIMARY KEY,
                name TEXT,
                mime TEXT,
                data BLOB NOT NULL,
                created_at REAL
            )
            """
        )
        return conn

    def insert(self, data: bytes, name: str, mime: str) -> str:
        import uuid

        fid = uuid.uuid4().hex
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO files (id, name, mime, data, created_at) VALUES (?,?,?,?,?)",
                (fid, name, mime, sqlite3.Binary(data), time.time()),
            )
        return fid

    def get(self, fid: str) -> tuple[bytes, str, str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT data, name, mime FROM files WHERE id=?", (fid,)
            ).fetchone()
        if not row:
            raise FileNotFoundError(f"No blob with id {fid}")
        return row[0], row[1], row[2]


@dataclass(slots=True)
class PostgresBlobStore:
    dsn: str

    def _conn(self):
        if psycopg is None:
            raise RuntimeError(
                "psycopg not installed. Install psycopg[binary] to use Postgres."
            )
        return psycopg.connect(self.dsn, autocommit=True, row_factory=tuple_row)

    def _ensure_schema(self, cur) -> None:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS files (
                id TEXT PRIMARY KEY,
                name TEXT,
                mime TEXT,
                data BYTEA NOT NULL,
                created_at DOUBLE PRECISION
            )
            """
        )

    def insert(self, data: bytes, name: str, mime: str) -> str:
        import uuid

        fid = uuid.uuid4().hex
        with self._conn() as conn:
            with conn.cursor() as cur:
                self._ensure_schema(cur)
                cur.execute(
                    "INSERT INTO files (id, name, mime, data, created_at) VALUES (%s,%s,%s,%s,%s)",
                    (fid, name, mime, data, time.time()),
                )
        return fid

    def get(self, fid: str) -> tuple[bytes, str, str]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                self._ensure_schema(cur)
                cur.execute("SELECT data, name, mime FROM files WHERE id=%s", (fid,))
                row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"No blob with id {fid}")
        return row[0], row[1], row[2]


def get_blob_store() -> BlobStore:
    dsn = os.getenv("POSTGRES_DSN")
    if dsn:
        return PostgresBlobStore(dsn)
    return SqliteBlobStore()


def to_uri(fid: str) -> str:
    return f"db://file/{fid}"


def from_uri(uri: str) -> str:
    if not uri.startswith("db://file/"):
        raise ValueError(f"Unsupported URI: {uri}")
    return uri.split("/", 3)[-1]
