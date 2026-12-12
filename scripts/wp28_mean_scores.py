"""WP28: average two detector score files (same modules, same geometry fingerprint) into one det file.

On the WP27 same-camera PV-HSD module set the mean of the full-frame (WP25) and masked (WP28) YOLO11s
confidences ranks better (AP .933) than either alone (.914 / .915).
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aicup_solar.detector_fusion import mean_score_records

p = argparse.ArgumentParser()
p.add_argument("--a", type=Path, required=True)
p.add_argument("--b", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if not sys.flags.isolated:
    p.error("Use python -I")
if a.out.exists():
    raise FileExistsError(a.out)
x = json.loads(a.a.read_text(encoding="utf-8")); y = json.loads(a.b.read_text(encoding="utf-8"))
out=mean_score_records(x,y)
a.out.write_text(json.dumps(out,allow_nan=False), encoding="utf-8")
print(json.dumps(dict(samples=len(out), out=str(a.out))))
