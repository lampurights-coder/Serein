"""Compatibility entry point for the installed uvicorn main:app unit."""

if __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
from serein.app import app as app
