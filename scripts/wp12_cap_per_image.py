"""WP12: cap IR hotspot predictions per image (CPU only, no labels involved).

Training prior: an IR image with hotspots almost always has exactly one (412 of 428 images;
the rest have two, mostly the G03 strip type). On training GT modules, keeping only the
strongest blob per image plus any further module with z >= 20 raises hotspot F1 from .660 to
.757 (z>=8); the second threshold is flat between 16 and 30 (.747-.757).

Within an IR image, modules already above the anomaly threshold are ranked by blob z (then
by anomaly probability); the top one is kept, the others only if z >= --second-z. Dropped
modules get anomaly 0 so reassembly exports them as solar_panel. EO images are untouched.
Reassemble the output with scripts/pipeline.py reassemble.
"""
import argparse
import json
from pathlib import Path


def cap_image(anomaly, z, threshold, second_z):
    """Return a new anomaly list with at most one module above threshold unless z >= second_z."""
    if len(anomaly) != len(z):
        raise ValueError("length mismatch")
    above = [i for i, a in enumerate(anomaly) if a >= threshold]
    if len(above) <= 1:
        return list(anomaly)
    above.sort(key=lambda i: (z[i] if z[i] == z[i] else float("-inf"), anomaly[i]), reverse=True)
    out = list(anomaly)
    for i in above[1:]:
        if not z[i] >= second_z:
            out[i] = 0.0
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--scores", type=Path, default=Path("D:/aicup-solar/runs/wp12/test-blob-scores.json"))
    p.add_argument("--threshold", type=float, required=True, help="IR anomaly threshold used at reassembly")
    p.add_argument("--second-z", type=float, default=20.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    cache = json.loads(a.cache.read_text(encoding="utf-8"))
    scores = json.loads(a.scores.read_text(encoding="utf-8"))
    before = after = 0
    for sample_id, item in scores.items():
        r = cache["raw"][sample_id]
        before += sum(x >= a.threshold for x in r["anomaly"])
        r["anomaly"] = cap_image(r["anomaly"], item["z"], a.threshold, a.second_z)
        after += sum(x >= a.threshold for x in r["anomaly"])
    a.out.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(ir_images=len(scores), above_before=before, above_after=after, second_z=a.second_z, out=str(a.out))))


if __name__ == "__main__":
    main()
