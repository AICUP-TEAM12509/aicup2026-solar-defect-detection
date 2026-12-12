import json, numpy as np, hashlib, subprocess, sys
from collections import Counter
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
g8p, gw, a15, g8, g8z = L("g8p"), L("gw"), L("a15"), L("g8"), L("g8z")
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
cols = set(json.load(open("palz.json")))
hw = {(k, i) for k in cols for i in range(len(gw[k])) if H(gw, k, i) and not H(a15, k, i)}
sets = json.load(open("g8pi_sets.json")); iso = {tuple(x) for x in sets["iso"]}; prop = {tuple(x) for x in sets["prop"]}
zonly = {(k, i) for k in g8 for i, (a, b) in enumerate(zip(g8[k], g8z[k])) if a != b}
T = json.load(open("posc_test.json"))
fin = lambda r: [o for o in r["oth"] if np.isfinite(o[2])]
D = [(r["k"], r["i"]) for r in T if r["hot"] and len(fin(r)) >= 2 and max(o[2] for o in fin(r)) < 1]
print("D", len(D), "hw", len(set(D) & hw), "a15", sum(H(a15, k, i) for k, i in D), "iso", len(set(D) & iso), "prop", len(set(D) & prop), "zonly", len(set(D) & zonly))
D2 = sorted(set(D) - hw)
print("D minus hw", len(D2), "a15", sum(H(a15, k, i) for k, i in D2), "iso", len(set(D2) & iso), "prop", len(set(D2) & prop), "frames", len({k for k, _ in D2}))
if len(sys.argv) > 1:
    d = {k: [dict(o) for o in v] for k, v in g8p.items()}; byk = Counter(k for k, _ in D2); kept = 0
    for k, i in D2:
        d[k][i] = {"label": "solar_panel", "points": d[k][i]["points"]}
    for k in byk:  # TEXT guard: a frame that had hotspots keeps at least one
        if not any(o["label"] == "hotspot" for o in d[k]):
            i = next(i for i, _ in D2[::-1] if False) if False else max((i for kk, i in D2 if kk == k), key=lambda i: next(r["z"] for r in T if r["k"] == k and r["i"] == i))
            d[k][i] = dict(g8p[k][i]); kept += 1
    before = {o["reason"] for v in g8p.values() for o in v if o.get("reason")}; after = {o["reason"] for v in d.values() for o in v if o.get("reason")}
    assert not before - after, len(before - after)
    out = S / (sys.argv[1] + ".json"); assert not out.exists()
    b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
    print(sys.argv[1], "kept for TEXT", kept, "hotspot", sum(o["label"] == "hotspot" for v in d.values() for o in v), "sha", hashlib.sha256(b).hexdigest()[:8])
    kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
    print([l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l] or r.stdout[-300:] + r.stderr[-300:])
