"""pytest configuration: ensure the repo root is on sys.path.

Lets `pytest tests/` resolve `from src.attention import ...` without
requiring the repo to be installed as a package.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
