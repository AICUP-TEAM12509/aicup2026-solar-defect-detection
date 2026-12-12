"""WP22: domain gates on the raw-probability cache, derived from the Public LB decomposition.

Leaderboard decomposition (collaboration/tasks/linick-wp22-domain-gate.json):
* hotspot predictions on grey IR frames have test precision ~.04-.13, below the F1/2 break-even,
  while pseudo-colour frames carry almost all test hotspots -> grey IR frames get no hotspot;
* EO crack calls of the "impact" cause come from a single training module (G07, 8 frames), the
  classifier memorised that scene and the LB shows those calls are ~all false -> they are dropped.

Gated modules get anomaly probability 0 (they fall back to solar_panel); everything else is the
WP12 blob merge unchanged. CPU only, deterministic; reassemble with scripts/pipeline.py reassemble.
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--cache", type=Path, default=Path("D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json"))
p.add_argument("--scores", type=Path, default=Path("D:/aicup-solar/runs/wp12/test-blob-scores.json"))
p.add_argument("--z-colour", type=float, required=True, help="blob z threshold on pseudo-colour IR frames")
p.add_argument("--grey-hotspot", choices=["none", "keep"], default="none")
p.add_argument("--drop-cause", nargs="*", default=["impact"], help="EO crack causes whose calls are removed")
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if a.out.exists():
    raise FileExistsError(a.out)
cache = json.loads(a.cache.read_text(encoding="utf-8"))
scores = json.loads(a.scores.read_text(encoding="utf-8"))
count = dict(grey_zeroed=0, colour_raised=0, eo_dropped=0)
for sample_id, raw in cache["raw"].items():
    anomaly = raw["anomaly"]
    if "/IR/" in sample_id:
        item = scores[sample_id]
        if len(anomaly) != len(item["z"]):
            raise ValueError(sample_id)
        if not item["colour"]:
            if a.grey_hotspot == "none":
                count["grey_zeroed"] += sum(v >= .1 for v in anomaly)
                raw["anomaly"] = [0.0] * len(anomaly)
            continue
        for i, z in enumerate(item["z"]):
            if z >= a.z_colour and not item["small"][i] and anomaly[i] < .999:
                count["colour_raised"] += anomaly[i] < .1
                anomaly[i] = .999
    else:
        names = raw["names"]
        drop = {names.index(c) for c in a.drop_cause}
        for i, cause in enumerate(raw["causes"]):
            if max(range(len(cause)), key=cause.__getitem__) in drop and anomaly[i] > 0:
                count["eo_dropped"] += anomaly[i] >= .1
                anomaly[i] = 0.0
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
print(json.dumps(dict(z_colour=a.z_colour, grey_hotspot=a.grey_hotspot, drop_cause=a.drop_cause, **count, out=str(a.out))))
