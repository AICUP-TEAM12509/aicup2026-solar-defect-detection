"""Opt-in confidential-data wiring smoke; no assets or text live in this file."""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import pytest


@pytest.mark.slow
def test_module_pipeline_official_export_and_lineage():
    if not sys.flags.isolated:
        pytest.fail("Private-data smoke requires python -I -m pytest")
    root = Path(os.environ.get("AICUP_PRIVATE_ROOT", "D:/aicup-solar/runs/wp7"))
    if not (root / "split/IR-fold-1.pt").is_file():
        pytest.skip("Requires separately authorised private data and trained models")
    import torch
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    repo = Path(__file__).resolve().parents[1]
    assert not root.resolve().is_relative_to(repo)
    name = "wp8-smoke-" + uuid.uuid4().hex[:12]
    run = subprocess.run([sys.executable, "-I", str(repo / "scripts/pipeline.py"), "test", "--root", str(root),
                          "--name", name, "--limit", "1"], cwd=repo, capture_output=True, text=True, encoding="utf-8", timeout=240)
    assert run.returncode == 0, run.stdout + run.stderr
    out = root / "submissions" / name
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    payload = json.loads((out / (name + ".json")).read_text(encoding="utf-8"))
    assert len(payload) == 1392 and summary["empty_images"] == 1390
    assert summary["checker"]["exit_code"] == 0
    from aicup_solar.schema import samples_from_json
    from aicup_solar.provenance import lineage
    groups = lineage(samples_from_json((out / "predictions.json").read_text(encoding="utf-8")))
    assert len(groups) == 2 and sum(g["sample_count"] for g in groups) == 1392
    from aicup_solar.module_cache import loads
    cached,raw,sentences,config=loads((out/'raw-probabilities.json').read_text(encoding='utf-8'))
    assert len(cached)==1392 and len(raw)==1392 and sentences
    assert sum(len(r['anomaly']) for r in raw.values())==sum(len(v) for v in payload.values())
    # Outputs deliberately retained on the private data disk for reproducibility.
