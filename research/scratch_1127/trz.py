"""blob z per selected train IR module on the palette-rendered comp frames (same order as wp35 frames.json)."""
import json, sys
from pathlib import Path
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from shapely import wkb
from aicup_solar import module_split as ms
from aicup_solar.ir_blob import module_scores
fr = json.load(open("D:/aicup-solar/runs/wp35/comp/frames.json", encoding="utf-8"))
out = {}
for f in fr:
    polys = [wkb.loads(bytes.fromhex(h)) for h in f["polys"]]
    if not polys: out[f["sid"]] = dict(group=f["group"], z=[], small=[], labels=[]); continue
    b = module_scores(ms.read_rgb(f["image"]), polys)
    out[f["sid"]] = dict(group=f["group"], z=[float(x) for x in b["z"]], small=[bool(x) for x in b["small"]], labels=f["labels"])
json.dump(out, open("trz.json", "w")); print("done", len(out))
