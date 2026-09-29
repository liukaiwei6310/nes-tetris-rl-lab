"""Helpers for making local experiment outputs attributable to source code."""

import hashlib
from pathlib import Path


def source_fingerprint(root=None):
    """Return a stable digest of application source files in this project."""
    project_root = (
        Path(root)
        if root is not None
        else Path(__file__).resolve().parent.parent
    )
    digest = hashlib.sha256()
    source_files = sorted(
        path
        for directory in ("src", "ui")
        for path in (project_root / directory).rglob("*.py")
    )
    for source_path in source_files:
        relative_path = source_path.relative_to(project_root).as_posix()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
