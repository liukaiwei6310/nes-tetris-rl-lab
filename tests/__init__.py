"""Make project source and UI modules importable during unittest discovery."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
for source_directory in (PROJECT_ROOT / "src", PROJECT_ROOT / "ui"):
    sys.path.insert(0, str(source_directory))
