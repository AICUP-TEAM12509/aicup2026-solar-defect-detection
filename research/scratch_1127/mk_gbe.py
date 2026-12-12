"""gbe = gsw with the EO systematic corner bias removed: every EO 4-gon (panel + crack) gets its per-size-bin mean
(pred - GT) corner offset, estimated on all train OOF matched pairs (bias_EO.npy), subtracted.  IR untouched."""
import json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crn_data import order
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
name = sys.argv[1] if len(sys.argv) > 1 else "gbe"; src = sys.argv[2] if len(sys.argv) > 2 else "gsw"
B = np.load("bias_EO.npy"); BINS = [0, 25, 40, 80, 1e9]
g = json.loads((S / f"{src}.json").read_text(encoding="utf-8"))
out = S / f"{name}.json"; assert not out.exists(), out
n = sh = 0; mv = []
for k, v in g.items():
    if "/EO/" not in k: continue
    for o in v:
        q = np.array(o["points"], float)
        if len(q) != 4: continue
        q = order(q); L = np.sqrt(abs(Polygon(q).area)); b = int(np.searchsorted(BINS, L, side="right") - 1)
        q2 = q - B[b]; p = Polygon(q2); n += 1
        if b == 0 or not p.is_valid or p.area <= 0: continue
        o["points"] = [[round(float(x), 4), round(float(y), 4)] for x, y in q2]; sh += 1; mv.append(np.abs(B[b]).max())
b = json.dumps(g, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print(name, "EO quads", n, "shifted", sh, "max corner move", round(max(mv), 2), "sha", hashlib.sha256(b).hexdigest()[:8],
      "labels", {l: sum(o["label"] == l for v in g.values() for o in v) for l in ("solar_panel", "hotspot", "crack")})
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
print("  ", [l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l] or r.stdout[-300:] + r.stderr[-300:])
