"""Pytest configuration for CodePal test suite."""
import sys
from pathlib import Path

# Ensure project root and scripts directories are on sys.path for test discovery
_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = _ROOT / "scripts"

for p in (str(_ROOT), str(_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

