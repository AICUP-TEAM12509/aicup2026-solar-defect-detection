"""gcb = hybrid EO geometry on gsw: side <25 px unchanged (no train support), 80-160 px constant pipeline-bias fix (gbe;
CNN is out of domain there on test), everything else CNN-refined (gce).  IR, labels and reasons untouched."""
import json, hashlib, subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / f"{n}.json").read_text(encoding="utf-8"))
a, be, ce = L("gsw"), L("gbe"), L("gce")
out = S / "gcb.json"; assert not out.exists()
cnt = {"keep": 0, "const": 0, "cnn": 0}
for k in a:
    assert len(a[k]) == len(be[k]) == len(ce[k])
    for i, o in enumerate(a[k]):
        assert o["label"] == be[k][i]["label"] == ce[k][i]["label"] and o.get("reason") == be[k][i].get("reason") == ce[k][i].get("reason")
        if "/EO/" not in k: assert o == be[k][i] == ce[k][i]; continue
        s = np.sqrt(abs(Polygon(o["points"]).area))
        if s < 25: cnt["keep"] += 1
        elif 80 <= s < 160: o["points"] = be[k][i]["points"]; cnt["const"] += 1
        else: o["points"] = ce[k][i]["points"]; cnt["cnn"] += 1
b = json.dumps(a, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print("gcb", cnt, "sha", hashlib.sha256(b).hexdigest()[:8], {l: sum(o["label"] == l for v in a.values() for o in v) for l in ("solar_panel", "hotspot", "crack")})
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
print("  ", [l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l] or r.stdout[-300:] + r.stderr[-300:])
