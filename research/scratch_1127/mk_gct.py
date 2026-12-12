"""gct = gcb but EO 80-160 px quads get (constant-fix translation) + (CNN shape residual): GPT B2.
Corner order: gbe/gce points were written in order() order of the gsw quad, so corners correspond."""
import json, hashlib, subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
from crn_data import order
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / f"{n}.json").read_text(encoding="utf-8"))
gsw, gcb, gbe, gce = L("gsw"), L("gcb"), L("gbe"), L("gce")
out = S / "gct.json"; assert not out.exists()
n = bad = 0; dw = []
for k in gcb:
    if "/EO/" not in k: continue
    for i, o in enumerate(gcb[k]):
        q0 = order(np.array(gsw[k][i]["points"], float)); s = np.sqrt(abs(Polygon(q0).area))
        if not (80 <= s < 160): continue
        dk = np.array(gbe[k][i]["points"]) - q0; dn = np.array(gce[k][i]["points"]) - q0
        assert np.abs(dk).max() < 3 and np.abs(dn).max() < 6, (k, i, dk, dn)
        q = q0 + dk.mean(0) + (dn - dn.mean(0)); p = Polygon(q)
        if not p.is_valid or p.area <= 0: bad += 1; continue
        o["points"] = [[round(float(x), 4), round(float(y), 4)] for x, y in q]; n += 1; dw.append((dn - dn.mean(0)).ravel())
dw = np.array(dw)
print("gct changed", n, "invalid kept", bad, "| CNN shape residual mean TLx..BLy", dw.mean(0).round(2), "| translation used = const")
b = json.dumps(gcb, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print("sha", hashlib.sha256(b).hexdigest()[:8], {l: sum(o["label"] == l for v in gcb.values() for o in v) for l in ("solar_panel", "hotspot", "crack")})
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
print("  ", [l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l][:1] or r.stdout[-300:] + r.stderr[-300:])
