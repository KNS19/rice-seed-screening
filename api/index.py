"""Vercel entry point: the Flask app in backend/ answers /api/* and /health."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app import app  # noqa: E402,F401
