import json, hashlib
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
vg = json.loads((S / "vg.json").read_text(encoding="utf-8")); vw = json.loads((S / "vw.json").read_text(encoding="utf-8"))
assert set(vg) == set(vw)
gw = {k: (vw[k] if "/IR/" in k else vg[k]) for k in vg}
# sanity: geometry identical per frame, only labels differ
for k in vg:
    assert len(vg[k]) == len(vw[k]), k
cnt = lambda d, c, m: sum(o.get("label", o.get("class")) == c for k, v in d.items() if m in k for o in v)
print({n: (cnt(d, "hotspot", "/IR/"), cnt(d, "crack", "/EO/")) for n, d in [("vg", vg), ("vw", vw), ("gw", gw)]})
print("keys", list(vg[next(iter(vg))][0].keys()))
out = S / "gw.json"; assert not out.exists()
b = json.dumps(gw, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print("sha", hashlib.sha256(b).hexdigest()[:8], len(b))
