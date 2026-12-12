"""g8pw = g8p minus colour hotspots whose module never reaches 98% of the frame's hottest level (train: 97-100% of labelled
hotspots do). Grey frames untouched. TEXT guard: a frame keeps its highest-rel hotspot if all would go."""
import json, sys, hashlib, subprocess
from pathlib import Path
from collections import defaultdict
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
g8p, g8, g8z = L("g8p"), L("g8"), L("g8z")
X = {(r["k"], r["i"]): r for r in json.load(open("topx.json"))}
th = float(sys.argv[2]) if len(sys.argv) > 2 else .98
D = sorted(kk for kk, r in X.items() if g8p[kk[0]][kk[1]]["label"] == "hotspot" and r["rel"] < th)
sets = json.load(open("g8pi_sets.json")); iso = {tuple(x) for x in sets["iso"]}; prop = {tuple(x) for x in sets["prop"]}
zonly = {(k, i) for k in g8 for i, (a, b) in enumerate(zip(g8[k], g8z[k])) if a != b}
print(f"rel<{th}: delete {len(D)} | overlap g8z {len(set(D) & zonly)} g8i-iso {len(set(D) & iso)} g8p-prop {len(set(D) & prop)} | frames {len({k for k, _ in D})}")
d = {k: [dict(o) for o in v] for k, v in g8p.items()}
by = defaultdict(list)
for k, i in D: by[k].append(i); d[k][i] = {"label": "solar_panel", "points": g8p[k][i]["points"]}
kept = 0
for k, ii in by.items():
    if not any(o["label"] == "hotspot" for o in d[k]):
        i = max(ii, key=lambda i: X[(k, i)]["rel"]); d[k][i] = dict(g8p[k][i]); kept += 1
grp = lambda s: {o.get("reason") for v in s.values() for o in v if o.get("reason")}
assert grp(g8p) <= grp(d)
if len(sys.argv) > 1 and sys.argv[1] != "-":
    out = S / (sys.argv[1] + ".json"); assert not out.exists()
    b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
    print(sys.argv[1], "TEXT-kept", kept, "hotspot", sum(o["label"] == "hotspot" for v in d.values() for o in v), "sha", hashlib.sha256(b).hexdigest()[:8])
    kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
    print("kit rc", r.returncode, r.stdout[-300:], r.stderr[-200:])
else:
    print("dry run, TEXT-kept", kept)
