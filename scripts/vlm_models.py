"""Script compatibility import for the single shared pinned model registry."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aicup_solar.model_registry import SNAPSHOTS
