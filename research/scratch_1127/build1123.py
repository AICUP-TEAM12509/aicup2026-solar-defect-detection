import json, hashlib, subprocess, sys
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gw, vg, a15, a25, b15 = L("gw"), L("vg"), L("a15"), L("a25"), L("b15")
cols = set(json.load(open("palz.json", encoding="utf-8")))
R = {(r["k"], r["i"]): r for r in json.load(open("edgefeat.json"))}
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
E = [("test/EO/image/test_071.jpg", 9), ("test/EO/image/test_282.jpg", 3)]
for k, i in E: assert gw[k][i]["label"] == "crack", (k, i)
hwset = {(k, i) for k in cols for i in range(len(gw[k])) if H(gw, k, i) and not H(a15, k, i)}
assert len(hwset) == 387
def build(name, eo_drop=(), ir_off=(), ir_on=(), src=None):
    out = S / (name + ".json"); assert not out.exists(), out
    d = {k: [dict(o) for o in v] for k, v in gw.items()}
    def to_panel(k, i): d[k][i] = {"label": "solar_panel", "points": d[k][i]["points"]}
    for k, i in eo_drop: assert d[k][i]["label"] == "crack"; to_panel(k, i)
    for k, i in ir_off: assert d[k][i]["label"] == "hotspot" and k in cols; to_panel(k, i)
    for k, i in ir_on:
        assert d[k][i]["label"] == "solar_panel" and k in cols and src[k][i]["label"] == "hotspot" and src[k][i]["points"] == d[k][i]["points"] and src[k][i].get("reason", "").strip()
        d[k][i] = dict(src[k][i])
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
band = [(k, i) for k in cols for i in range(len(gw[k])) if H(a15, k, i) and not H(a25, k, i)]
swap_off = [(k, i) for k in cols for i in range(len(gw[k])) if H(a15, k, i) and not H(b15, k, i)]
swap_on = [(k, i) for k in cols for i in range(len(gw[k])) if H(b15, k, i) and not H(gw, k, i)]
hwint = [(k, i) for (k, i) in sorted(hwset) if R[(k, i)]["sx"] is not None and R[(k, i)]["sx"] < .75]
exec(sys.argv[1])
