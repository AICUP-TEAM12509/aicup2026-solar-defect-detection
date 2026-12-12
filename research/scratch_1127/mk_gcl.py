"""gcl = gcb, but EO quads with side >= 250 px (sqrt area of the original gsw quad) take the constant-bias geometry (gbe)
instead of the CNN (OOF recall-term .9921 vs .9845, CNN worse in 4/5 groups).  Labels, reasons, IR untouched."""
import json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / f"{n}.json").read_text(encoding="utf-8"))
gsw, gcb, gbe = L("gsw"), L("gcb"), L("gbe")
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
d = json.loads(json.dumps(gcb)); n = 0; nc = 0; mv = []
for k in d:
    assert len(d[k]) == len(gsw[k]) == len(gbe[k])
    for i, o in enumerate(d[k]):
        assert o["label"] == gsw[k][i]["label"] == gbe[k][i]["label"] and o.get("reason") == gsw[k][i].get("reason")
        if "/EO/" not in k:
            assert o == gsw[k][i]; continue
        s = np.sqrt(abs(Polygon(gsw[k][i]["points"]).area))
        if s >= 250:
            a, b = Polygon(o["points"]), Polygon(gbe[k][i]["points"]); mv.append(1 - a.intersection(b).area / a.union(b).area)
            o["points"] = gbe[k][i]["points"]; n += 1; nc += o["label"] == "crack"
out = S / "gcl.json"; assert not out.exists()
b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
print("replaced", n, "crack", nc, "mean 1-IoU(gcb,gcl)", round(float(np.mean(mv)), 4), "sha", hashlib.sha256(b).hexdigest()[:8],
      {l: sum(o["label"] == l for v in d.values() for o in v) for l in ("solar_panel", "hotspot", "crack")})
print([l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l][:2] or r.stdout[-400:] + r.stderr[-400:])
