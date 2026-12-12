"""WP25: raise pseudo-colour IR modules flagged by the PV-HSD-2025 spot detector to hotspot.

Input cache must have the original (sub03) module order, e.g. the WP22 gate cache; run
scripts/wp23_split_merged.py afterwards. Only pseudo-colour IR frames are touched (on grey IR the
detector is out of domain: training-IR AP .14 vs blob z .71). Nothing is lowered.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aicup_solar.detector_fusion import apply_gate

p = argparse.ArgumentParser()
p.add_argument("--cache", type=Path, default=Path("D:/aicup-solar/runs/wp22/cache-gate-z6.json"))
p.add_argument("--det", type=Path, default=Path("D:/aicup-solar/runs/wp25/test-det-scores.json"))
p.add_argument("--scores", type=Path, default=Path("D:/aicup-solar/runs/wp12/test-blob-scores.json"))
p.add_argument("--t", type=float, required=True, help="detector confidence threshold")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--reference-cache",type=Path,default=Path("D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json"),help="Canonical geometry/order for old unfingerprinted scores")
a = p.parse_args()
if not sys.flags.isolated:p.error('Use python -I')
if a.out.exists():
    raise FileExistsError(a.out)
cache = json.loads(a.cache.read_text(encoding="utf-8"))
det = json.loads(a.det.read_text(encoding="utf-8"))
blob = json.loads(a.scores.read_text(encoding="utf-8"))
reference=json.loads(a.reference_cache.read_text(encoding='utf-8')) if any('geometry_sha256' not in item for item in [*det.values(),*blob.values()]) else None
raised=apply_gate(cache,det,blob,a.t,reference=reference)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(cache, ensure_ascii=False,allow_nan=False), encoding="utf-8")
print(json.dumps(dict(t=a.t, newly_raised=raised, out=str(a.out))))
