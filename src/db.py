import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

try:
    import psycopg
    from psycopg.rows import tuple_row
except Exception:
    psycopg = None  # type: ignore


class BlobStore(Protocol):
    def insert(self, data: bytes, name: str, mime: str) -> str: ...
    def get(self, fid: str) -> tuple[bytes, str, str]: ...


# This path need to be mounted read/write for the container
DEFAULT_SQLITE_PATH = Path(".artifacts/store.db")


@dataclass(slots=True)
class InMemoryBlobStore:
    storage: dict[str, tuple[bytes, str, str]] = field(default_factory=dict)

    def insert(self, data: bytes, name: str, mime: str) -> str:
        import uuid

        fid = uuid.uuid4().hex
        self.storage[fid] = (data, name, mime)
        return fid

    def get(self, fid: str) -> tuple[bytes, str, str]:
        if fid not in self.storage:
            raise FileNotFoundError(f"No blob with id {fid}")
        return self.storage[fid]


@dataclass(slots=True)
class SqliteBlobStore:
    path: Path = DEFAULT_SQLITE_PATH

    def __init__(self):
        DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)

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
    # Select backend with env; default is in-memory
    # BLOB_BACKEND: memory|sqlite|postgres
    backend = (os.getenv("BLOB_BACKEND") or "").strip().lower()
    dsn = os.getenv("POSTGRES_DSN")

    if backend in {"postgres", "pg"} or (backend == "" and dsn):
        if not dsn:
            raise RuntimeError("BLOB_BACKEND=postgres requires POSTGRES_DSN to be set")
        return PostgresBlobStore(dsn)
    if backend in {"sqlite", "db"}:
        return SqliteBlobStore()
    # Default to in-memory
    return InMemoryBlobStore()


def _current_scheme() -> str:
    backend = (os.getenv("BLOB_BACKEND") or "").strip().lower()
    dsn = os.getenv("POSTGRES_DSN")
    if backend in {"postgres", "pg", "sqlite", "db"} or (backend == "" and dsn):
        return "db"
    return "mem"


def to_uri(fid: str) -> str:
    scheme = _current_scheme()
    return f"{scheme}://file/{fid}"


def from_uri(uri: str) -> str:
    if uri.startswith("db://file/") or uri.startswith("mem://file/"):
        return uri.split("/", 3)[-1]
    raise ValueError(f"Unsupported URI: {uri}")


def is_supported_uri(uri: str) -> bool:
    try:
        _ = from_uri(uri)
        return True
    except Exception:
        return False
