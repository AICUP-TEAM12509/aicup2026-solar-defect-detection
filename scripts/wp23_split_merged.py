"""WP23: split merged module quads in a raw-probability cache; halves inherit the source module's
anomaly probability and cause scores. Reassemble the output with scripts/pipeline.py reassemble.

IR only by default: on test EO close-ups, rows of cut-off border modules make whole modules look
"double" even with the neighbour guard (checked visually on the split EO frames)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shapely import wkb  # noqa: E402

from aicup_solar.merge_split import split_merged  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--cache", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--modality", nargs="+", default=["IR"], choices=["IR", "EO"])
a = p.parse_args()
if a.out.exists():
    raise FileExistsError(a.out)
cache = json.loads(a.cache.read_text(encoding="utf-8"))
samples = json.loads(cache["samples"])
count = dict(EO=0, IR=0)
for s in samples["samples"]:
    if ("IR" if "/IR/" in s["sample_id"] else "EO") not in a.modality:
        continue
    inst = s["instances"]
    raw = cache["raw"][s["sample_id"]]
    if len(raw["anomaly"]) != len(inst):
        raise ValueError(s["sample_id"])
    polys = [wkb.loads(bytes.fromhex(i["wkb"])) for i in inst]
    new, src = split_merged(polys)
    if len(new) == len(polys):
        continue
    count["IR" if "/IR/" in s["sample_id"] else "EO"] += len(new) - len(polys)
    s["instances"] = [dict(inst[j], wkb=new[k].wkb_hex if new[k] is not polys[j] else inst[j]["wkb"]) for k, j in enumerate(src)]
    raw["anomaly"] = [raw["anomaly"][j] for j in src]
    raw["causes"] = [raw["causes"][j] for j in src]
cache["samples"] = json.dumps(samples, ensure_ascii=False)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
print(json.dumps(dict(added=count, out=str(a.out))))
