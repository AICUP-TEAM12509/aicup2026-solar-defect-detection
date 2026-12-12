import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.slow
def test_official_vlm_paired_crop_pipeline():
    repo = Path(__file__).resolve().parents[1]
    root = os.environ.get("AICUP_DATA_ROOT", "D:/aicup-solar" if os.name == "nt" else "/mnt/d/aicup-solar")
    subprocess.run([sys.executable, str(repo/"scripts/smoke_text_pipeline.py"),
                    "--size", "2B", "--root", root], check=True)
