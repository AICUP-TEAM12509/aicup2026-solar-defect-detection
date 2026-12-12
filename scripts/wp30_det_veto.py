"""WP30: veto blob-only hotspots on pseudo-colour IR frames when both PV-HSD detectors are silent.

On the WP27/WP28 same-camera PV-HSD module set, blob z>=6 modules whose mean detector score is <.05 have
precision ~0 (z6-8: 1/149, z8-10: 0/107, z>=10: 0/247), while z>=6 with mean>=.2 has .88-.98. The vetoed
modules are only those the blob rule raised: colour frame, z>=z_min, mean det < veto, and the original
CNN probability (reference sub03 cache) below the IR threshold, so CNN calls are never touched.
Input cache must have the original (sub03) module order (e.g. a wp25_det_gate output); run
scripts/wp23_split_merged.py afterwards.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aicup_solar.detector_fusion import geometry_digest

p = argparse.ArgumentParser()
p.add_argument("--cache", type=Path, required=True)
p.add_argument("--det", type=Path, required=True, help="fingerprinted detector scores (e.g. wp28 mean)")
p.add_argument("--scores", type=Path, default=Path("D:/aicup-solar/runs/wp12/test-blob-scores.json"))
p.add_argument("--reference-cache", type=Path, default=Path("D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json"))
p.add_argument("--veto", type=float, default=.05)
p.add_argument("--z-min", type=float, default=6.0)
p.add_argument("--cnn-thr", type=float, default=.1)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if not sys.flags.isolated:
    p.error("Use python -I")
if a.out.exists():
    raise FileExistsError(a.out)
cache = json.loads(a.cache.read_text(encoding="utf-8"))
det = json.loads(a.det.read_text(encoding="utf-8"))
blob = json.loads(a.scores.read_text(encoding="utf-8"))
ref = json.loads(a.reference_cache.read_text(encoding="utf-8"))
samples = {s["sample_id"]: s for s in json.loads(cache["samples"])["samples"]}
ref_samples = {s["sample_id"]: s for s in json.loads(ref["samples"])["samples"]}
plan = []
for sid, b in blob.items():
    if not b["colour"]:
        continue
    identity = geometry_digest(samples[sid]["instances"])
    if det[sid].get("geometry_sha256") != identity or geometry_digest(ref_samples[sid]["instances"]) != identity:
        raise ValueError(f"{sid}: geometry mismatch")
    if det[sid]["colour"] is not True:
        raise ValueError(f"{sid}: colour flag mismatch")
    anomaly = cache["raw"][sid]["anomaly"]; original = ref["raw"][sid]["anomaly"]
    if not len(anomaly) == len(original) == len(b["z"]) == len(det[sid]["det"]):
        raise ValueError(f"{sid}: module count mismatch")
    for i, (z, d) in enumerate(zip(b["z"], det[sid]["det"])):
        if anomaly[i] >= a.cnn_thr and z >= a.z_min and d < a.veto and original[i] < a.cnn_thr and not b["small"][i]:
            plan.append((sid, i))
for sid, i in plan:
    cache["raw"][sid]["anomaly"][i] = 0.0
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(cache, ensure_ascii=False, allow_nan=False), encoding="utf-8")
print(json.dumps(dict(veto=a.veto, z_min=a.z_min, vetoed=len(plan), out=str(a.out))))
