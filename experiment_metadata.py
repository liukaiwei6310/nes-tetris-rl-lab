"""Helpers for making local experiment outputs attributable to source code."""

import hashlib
from pathlib import Path


def source_fingerprint(root=None):
    """Return a stable digest of top-level Python source files in this project."""
    project_root = Path(root) if root is not None else Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for source_path in sorted(project_root.glob("*.py")):
        digest.update(source_path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
