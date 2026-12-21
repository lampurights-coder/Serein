"""Load Serein, including legacy /fusion and /parts routes, in the original single worker."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import app
