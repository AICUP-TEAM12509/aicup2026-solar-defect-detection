"""Hotspot-hypothesis IR variants of a15 (colour IR only) + t2's EO cracks as an EO-only overlay.
hb: a15 colour hotspots on the brighter half of their frame (median palette position, in-frame rank >= .5) with blob z < 4
    -> solar_panel (tests: detector hits on bright, low-contrast modules are mostly false positives).
hw: a15 + the brightest non-hotspot colour modules (in-frame rank >= .98) -> hotspot
    (tests: annotators of ironbow frames mark whole bright/white modules)."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
S = Path(__file__).parent
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
a15 = json.loads((SUB / "a15.json").read_text(encoding="utf-8"))
t2 = json.loads((SUB / "t2.json").read_text(encoding="utf-8"))
pz = json.load(open(S / "palz.json"))
def cp(d): return {k: [dict(o) for o in v] for k, v in d.items()}
# EO-only overlay of t2
eo = cp(a15); n = 0
for k in a15:
    if "/EO/" in k:
        for i, o in enumerate(t2[k]):
            if (o["label"], o.get("reason")) != (a15[k][i]["label"], a15[k][i].get("reason")):
                eo[k][i] = dict(o); n += 1
(S / "t2eo.json").write_text(json.dumps(eo, ensure_ascii=False), encoding="utf-8"); print("t2 EO changes", n)
glob_reason = Counter(o["reason"] for k in pz for o in a15[k] if o["label"] == "hotspot").most_common(1)[0][0]
hb, hw = cp(a15), cp(a15); nb = nw = 0
for k, r in pz.items():
    assert r["lab"] == [o["label"] for o in a15[k]]
    med = np.array(r["med"]); rk = np.argsort(np.argsort(med)) / max(len(med) - 1, 1)
    fr = Counter(o["reason"] for o in a15[k] if o["label"] == "hotspot").most_common(1)
    reason = fr[0][0] if fr else glob_reason
    for i, o in enumerate(a15[k]):
        if o["label"] == "hotspot" and rk[i] >= .5 and r["zl"][i] < 4:
            hb[k][i] = dict(label="solar_panel", points=o["points"]); nb += 1
        if o["label"] != "hotspot" and rk[i] >= .98:
            hw[k][i] = dict(label="hotspot", points=o["points"], reason=reason); nw += 1
(S / "hb_ir.json").write_text(json.dumps(hb, ensure_ascii=False), encoding="utf-8")
(S / "hw_ir.json").write_text(json.dumps(hw, ensure_ascii=False), encoding="utf-8")
print("hb removed", nb, "hw added", nw)
