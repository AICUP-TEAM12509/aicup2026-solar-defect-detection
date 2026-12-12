import json, hashlib
from collections import Counter
from pathlib import Path
S = Path("C:/Users/李尼克/Desktop/testapp/aicup-solar/submissions")
g8, gp, gz = (json.loads((S / f).read_text(encoding="utf-8")) for f in ("g8.json", "g8p.json", "g8z.json"))
assert g8.keys() == gp.keys() == gz.keys()
out, dp, dz = {}, set(), set()
for k in g8:
    assert len(g8[k]) == len(gp[k]) == len(gz[k])
    row = []
    for i, (a, b, c) in enumerate(zip(g8[k], gp[k], gz[k])):
        assert a["points"] == b["points"] == c["points"]
        if b != a: dp.add((k, i))
        if c != a: dz.add((k, i))
        row.append(dict(b if b != a else c))
    out[k] = row
assert not dp & dz, len(dp & dz)
lab = lambda d: Counter(o["label"] for v in d.values() for o in v)
reasons = lambda d: {o["reason"] for v in d.values() for o in v if o.get("reason")}
assert not reasons(g8) - reasons(out)
hot_frames = [k for k in out if "/IR/" in k and any(o["label"] == "hotspot" for o in g8[k]) and not any(o["label"] == "hotspot" for o in out[k])]
p = S / "g8pz.json"
assert not p.exists()
p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(len(dp), len(dz), dict(lab(g8)), dict(lab(out)), "frames_lost_all_hot", len(hot_frames), hashlib.sha256(p.read_bytes()).hexdigest()[:8])
