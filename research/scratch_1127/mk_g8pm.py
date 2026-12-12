import json, hashlib, subprocess, sys, collections
import numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
g8p, a15, x1, x2 = L("g8p"), L("a15"), L("x1"), L("x2")
cols = set(json.load(open("palz.json", encoding="utf-8")))
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
pool = [(r["k"], r["i"]) for r in json.load(open("mf.json")) if r["zc9"] >= 4 and r["zpk"] < 4 and not r["hot"]]
tested = {(k, i) for k, i in pool if (H(x1, k, i) or H(x2, k, i)) and not H(a15, k, i)}
pool = sorted(set(pool) - tested)
print("pool", len(pool), "dropped tested", len(tested), "frames", len({k for k, _ in pool}))
GR = collections.Counter(o["reason"] for k in cols for o in g8p[k] if o["label"] == "hotspot")
d = {k: [dict(o) for o in v] for k, v in g8p.items()}
for k, i in pool:
    assert k in cols and d[k][i]["label"] == "solar_panel"
    rs = collections.Counter(o["reason"] for o in g8p[k] if o["label"] == "hotspot") or GR
    d[k][i] = {"label": "hotspot", "points": d[k][i]["points"], "reason": rs.most_common(1)[0][0]}
before = {o["reason"] for v in g8p.values() for o in v if o.get("reason")}; after = {o["reason"] for v in d.values() for o in v if o.get("reason")}
assert not before - after
assert all(set(o) == {"label", "points"} for v in d.values() for o in v if o["label"] == "solar_panel")
out = S / "g8pm.json"; assert not out.exists()
b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print("hotspot", sum(o["label"] == "hotspot" for v in d.values() for o in v), "sha", hashlib.sha256(b).hexdigest()[:8])
json.dump(pool, open("g8pm_pool.json", "w"))
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
print([l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l] or r.stdout[-300:] + r.stderr[-300:])
