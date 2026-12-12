"""Apply the final EO corner refiner (crn_EO.pt) to every EO 4-gon of a submission (panel + crack), IR untouched.
usage: apply_crn.py <out_name> [src=gsw] [clip_canonical_px=3]
Prints the distribution of predicted canonical moves and the image-space centroid shift so they can be compared
with the train OOF (label-free domain check), then writes submissions/<out_name>.json and runs the official check."""
import json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np, cv2, torch, torchvision
from torch import nn
from shapely.geometry import Polygon
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crn_data import order, crop, make_input, finish, CAN, S as CS
name = sys.argv[1]; src = sys.argv[2] if len(sys.argv) > 2 else "gsw"; CLIP = float(sys.argv[3]) if len(sys.argv) > 3 else 3.
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
IMG = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
out = SUB / f"{name}.json"; assert not out.exists(), out
HF = [1, 0, 3, 2]; VF = [3, 2, 1, 0]; dev = "cuda"
m = torchvision.models.resnet18(weights=None); m.maxpool = nn.Identity(); m.fc = nn.Linear(512, 8)
m.load_state_dict(torch.load("crn_EO.pt", map_location="cpu", weights_only=True)); m = m.to(dev).eval()


@torch.no_grad()
def pred(X):
    x = (torch.from_numpy(X).to(dev).permute(0, 3, 1, 2).float() / 255 - .45) / .25
    with torch.autocast("cuda"):
        p = m(x).float().view(-1, 4, 2)
        ph = m(x.flip(-1)).float().view(-1, 4, 2)[:, HF]; ph[..., 0] = -ph[..., 0]
        pv = m(x.flip(-2)).float().view(-1, 4, 2)[:, VF]; pv[..., 1] = -pv[..., 1]
    return ((p + ph + pv) / 3).cpu().numpy()


g = json.loads((SUB / f"{src}.json").read_text(encoding="utf-8"))
mv, cs, n, bad = [], [], 0, 0
for k, v in g.items():
    if "/EO/" not in k: continue
    bgr = cv2.imdecode(np.fromfile(str(IMG / k), np.uint8), cv2.IMREAD_COLOR); assert bgr is not None, k
    img = make_input(bgr, "EO"); idx, Q, X, Hs = [], [], [], []
    for i, o in enumerate(v):
        q = np.array(o["points"], float)
        if len(q) != 4: continue
        q = order(q); c, H = crop(img, q); idx.append(i); Q.append(q); X.append(finish(c, "EO")); Hs.append(H)
    if not X: continue
    off = pred(np.stack(X))
    for i, q, H, o in zip(idx, Q, Hs, off):
        nn_ = np.linalg.norm(o, axis=1, keepdims=True); o = np.where(nn_ > CLIP, o * CLIP / np.maximum(nn_, 1e-9), o)
        q2 = cv2.perspectiveTransform((CAN + o)[None].astype(np.float64), np.linalg.inv(H))[0]
        p = Polygon(q2); n += 1
        if not p.is_valid or p.area <= 0 or Polygon(q).intersection(p).area / p.union(Polygon(q)).area < .8: bad += 1; continue
        mv.append(np.abs(o).ravel()); cs.append((q2 - q).mean(0))
        v[i]["points"] = [[round(float(x), 4), round(float(y), 4)] for x, y in q2]
mv, cs = np.array(mv), np.array(cs)
print(name, "EO quads", n, "refined", len(mv), "rejected", bad, "| canonical |move| pct50/90/99", np.percentile(mv, [50, 90, 99]).round(2),
      "| image centroid shift mean", cs.mean(0).round(3))
b = json.dumps(g, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print("sha", hashlib.sha256(b).hexdigest()[:8], {l: sum(o["label"] == l for vv in g.values() for o in vv) for l in ("solar_panel", "hotspot", "crack")})
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\\Windows"})
print("  ", [l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l] or r.stdout[-300:] + r.stderr[-300:])
