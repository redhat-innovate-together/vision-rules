"""Simple in-memory blob storage for image segments."""

import uuid
from dataclasses import dataclass, field


@dataclass(slots=True)
class InMemoryBlobStore:
    """In-memory blob storage using a dictionary."""

    storage: dict[str, tuple[bytes, str, str]] = field(default_factory=dict)

    def insert(self, data: bytes, name: str, mime: str) -> str:
        """Insert blob and return unique ID."""
        fid = uuid.uuid4().hex
        self.storage[fid] = (data, name, mime)
        return fid

    def get(self, fid: str) -> tuple[bytes, str, str]:
        """Get blob by ID. Returns (data, name, mime)."""
        if fid not in self.storage:
            raise FileNotFoundError(f"No blob with id {fid}")
        return self.storage[fid]


# Single global instance
_BLOB_STORE = InMemoryBlobStore()


def get_blob_store() -> InMemoryBlobStore:
    """Get the global blob store instance."""
    return _BLOB_STORE


def to_uri(fid: str) -> str:
    """Convert file ID to URI format."""
    return f"mem://file/{fid}"


def from_uri(uri: str) -> str:
    """Extract file ID from URI."""
    if uri.startswith("mem://file/"):
        return uri.split("/", 3)[-1]
    raise ValueError(f"Unsupported URI: {uri}")


def is_supported_uri(uri: str) -> bool:
    """Check if URI is supported."""
    return uri.startswith("mem://file/")
