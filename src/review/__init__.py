"""Compatibility with the original tools.review_eval.reconcile command."""
from pathlib import Path
import sys
directory = str(Path(__file__).resolve().parents[1])
if directory not in sys.path:
    sys.path.insert(0, directory)
