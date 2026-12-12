"""Variants on the gcb base.
gcc = gcb but EO 80-160 px quads take the CNN geometry (gce)       -> isolates CNN vs constant on that bin
gcn = gcb but EO 80-160 px quads keep the original gsw geometry    -> isolates constant vs nothing on that bin
gxc = gcb EO + gxt IR (hotspot adds of gxt moved onto gcb geometry)
gdc = gcb EO + gdp IR
Every variant asserts it differs from its base only where intended, then runs the official check."""
import json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / f"{n}.json").read_text(encoding="utf-8"))
gsw, gcb, gce = L("gsw"), L("gcb"), L("gce")
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")


def write(name, d, note):
    out = S / f"{name}.json"; assert not out.exists(), out
    b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\\Windows"})
    ok = [l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l]
    print(name, note, "sha", hashlib.sha256(b).hexdigest()[:8], {l: sum(o["label"] == l for v in d.values() for o in v) for l in ("solar_panel", "hotspot", "crack")}, ok[:1] or r.stdout[-300:] + r.stderr[-300:])


def mid(o): s = np.sqrt(abs(Polygon(o["points"]).area)); return 80 <= s < 160


for name, src in (("gcc", gce), ("gcn", gsw)):
    d = json.loads(json.dumps(gcb)); n = 0
    for k in d:
        if "/EO/" not in k: continue
        for i, o in enumerate(d[k]):
            if mid(gsw[k][i]): o["points"] = src[k][i]["points"]; n += 1
    write(name, d, f"80-160 px quads replaced: {n}")

for name, hs in (("gxc", "gxt"), ("gdc", "gdp")):
    h = L(hs); d = {}
    for k in gcb:
        if "/EO/" in k:
            assert h[k] == gsw[k], (hs, k); d[k] = gcb[k]
        else:
            assert gcb[k] == gsw[k]; d[k] = h[k]
    diff = sum(a["label"] != b["label"] for k in gsw for a, b in zip(gsw[k], h[k]))
    write(name, d, f"IR from {hs} ({diff} label changes vs gsw)")
