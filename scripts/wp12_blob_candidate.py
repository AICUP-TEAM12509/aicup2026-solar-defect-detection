"""WP12: merge training-free IR blob detections into a raw-probability cache (CPU only).

A module whose blob z-score reaches the threshold gets anomaly probability raised to 0.999;
nothing is ever lowered, causes and sentences are untouched. Reassemble the output with
scripts/pipeline.py reassemble.
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--cache", type=Path, default=Path("D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json"))
p.add_argument("--scores", type=Path, default=Path("D:/aicup-solar/runs/wp12/test-blob-scores.json"))
p.add_argument("--z", type=float, required=True, help="threshold for grey frames")
p.add_argument("--z-colour", type=float, help="threshold for pseudo-colour frames (default: same as --z)")
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if a.out.exists():
    raise FileExistsError(a.out)
cache = json.loads(a.cache.read_text(encoding="utf-8"))
scores = json.loads(a.scores.read_text(encoding="utf-8"))
raised = 0
for sample_id, item in scores.items():
    anomaly = cache["raw"][sample_id]["anomaly"]
    if len(anomaly) != len(item["z"]):
        raise ValueError(sample_id)
    threshold = a.z_colour if item["colour"] and a.z_colour is not None else a.z
    for i, z in enumerate(item["z"]):
        if z >= threshold and not item["small"][i] and anomaly[i] < .999:
            raised += anomaly[i] < .5
            anomaly[i] = .999
a.out.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
print(json.dumps(dict(threshold=a.z, threshold_colour=a.z_colour, newly_above_half=raised, out=str(a.out))))
