import json, hashlib, subprocess, sys
import numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, gw, a15, b15 = L("gq"), L("gw"), L("a15"), L("b15")
cols = set(json.load(open("palz.json", encoding="utf-8")))
R = {(r["k"], r["i"]): r for r in json.load(open("edgefeat.json"))}
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
E = [("test/EO/image/test_071.jpg", 9), ("test/EO/image/test_282.jpg", 3)]
for k, i in E: assert gq[k][i]["label"] == "crack", (k, i)
hwset = {(k, i) for k in cols for i in range(len(gw[k])) if H(gw, k, i) and not H(a15, k, i)}
assert len(hwset) == 387
def build(name, eo_drop=(), ir_off=(), ir_on=(), src=None):
    out = S / (name + ".json"); assert not out.exists(), out
    d = {k: [dict(o) for o in v] for k, v in gq.items()}
    def to_panel(k, i): d[k][i] = {"label": "solar_panel", "points": d[k][i]["points"]}
    for k, i in eo_drop: assert d[k][i]["label"] == "crack"; to_panel(k, i)
    for k, i in ir_off: assert d[k][i]["label"] == "hotspot" and k in cols; to_panel(k, i)
    for k, i in ir_on:
        assert d[k][i]["label"] == "solar_panel" and k in cols
        o = src[k][i] if src is not None else None
        if o is not None and o["label"] == "hotspot" and o["points"] == d[k][i]["points"] and str(o.get("reason") or "").strip():
            d[k][i] = dict(o)
        else:
            import collections
            rs = collections.Counter(x["reason"] for x in gq[k] if x["label"] == "hotspot") or GLOBAL_R
            d[k][i] = {"label": "hotspot", "points": d[k][i]["points"], "reason": rs.most_common(1)[0][0]}
    bad = [(k, i) for k, v in d.items() for i, o in enumerate(v) if o["label"] != "solar_panel" and not str(o.get("reason") or "").strip()]
    assert not bad, bad[:3]
    assert all(set(o) == {"label", "points"} for v in d.values() for o in v if o["label"] == "solar_panel")
    hot = sum(o["label"] == "hotspot" for v in d.values() for o in v); cr = sum(o["label"] == "crack" for v in d.values() for o in v)
    b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
    print(name, "hotspot", hot, "crack", cr, "off", len(ir_off), "on", len(ir_on), "sha", hashlib.sha256(b).hexdigest()[:8])
    kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
    print("  ", [l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l] or r.stdout[-300:] + r.stderr[-300:])
m4 = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
d2 = json.load(open("D:/aicup-solar/runs/wp46/test-obj-det.json", encoding="utf-8"))
okf = [k for k in sorted(cols) if len(m4[k]["det"]) == len(gq[k])]
hwkeep = {(k, i) for (k, i) in hwset if H(gq, k, i)}
zonly = [(k, i) for k in okf for i in range(len(gq[k])) if H(gq, k, i) and (k, i) not in hwkeep and m4[k]["det"][i] < .15 and d2[k][i] < .15]
print("zonly", len(zonly), "hwkeep", len(hwkeep))
import collections
GLOBAL_R = collections.Counter(x["reason"] for k in cols for x in gq[k] if x["label"] == "hotspot")
z = np.load("ens.npz"); eidx = [tuple(x) for x in json.load(open("ens_idx.json"))["idx"]]
def swap(name):
    C, hwk, zo = z["C"], z["hwk"], z["zonly"]; e = z[name]
    t = np.sort(e[~hwk & ~zo])[::-1][C.sum() - 1]; new = (e >= t) & ~hwk & ~zo
    return [eidx[j] for j in np.nonzero(C & ~new)[0]], [eidx[j] for j in np.nonzero(new & ~C)[0]]
a05 = L("a05")
exec(sys.argv[1])
