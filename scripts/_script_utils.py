"""Shared helpers for scripts run from scripts/."""
import sys
from pathlib import Path


def ensure_src_on_path() -> None:
    """Add project root to sys.path so 'from src....' imports work."""
    root = Path(__file__).resolve().parents[1]
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
