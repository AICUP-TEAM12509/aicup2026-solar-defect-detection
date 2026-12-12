"""WP59 on PV-HSD val ('he' render, as eval56): same split polygons / masking / palette; per-module neighbour residual.
Row order must equal eval56.npz meta (checked)."""
import sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path.append(str(Path(__file__).resolve().parent))
import torch
from aicup_solar import module_split as ms
from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask
from pv_render import raw_field
from wp37_warm_module import temperature_index
from wp55s_build import he
from wp59_feat import frame_features
curve = np.load("D:/aicup-solar/runs/wp26/test_palette_curve.npy")
sp = ms.SplitNet(pretrained=False); st = torch.load("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt", weights_only=True, map_location="cpu")
sp.load_state_dict(st["model"] if "model" in st else st); sp = sp.cuda().eval()
files = [Path(l.strip()) for l in open("D:/aicup-solar/runs/wp25/val.txt", encoding="utf-8") if l.strip()]
rows = []
for n, fp in enumerate(files):
    b = fp.read_bytes(); raw = raw_field(b); rgb0 = normalise_ir_frame(ms.read_rgb(str(fp)))
    if raw is None or rgb0 is None or rgb0.shape[:2] != (512, 640): continue
    polys = predict_modules(rgb0, sp)
    if len(polys) < 2: continue
    mk = modules_mask((512, 640), polys); v = he(raw, 0)
    idx = np.clip(np.round(np.clip(v, 0, 1) * 255), 0, 255).astype(int); rgb = np.clip(np.round(curve[idx]), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); rgb = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    masked = rgb * mk[..., None]; bgr = np.ascontiguousarray(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
    T = temperature_index(bgr, curve).astype(np.float32); fg = masked.max(2) > 10
    P = [np.asarray(p.exterior.coords, np.float32)[:-1] for p in polys]
    for j, f in enumerate(frame_features(T, fg, P)): rows.append([n, j] + [f[k] for k in ("n_pk", "n_p95", "n_sh", "f_pk", "f_p95", "n_a3", "nn")])
    if n % 100 == 0: print(n, len(rows), flush=True)
np.save("wp59_pv.npy", np.array(rows, float))
Z = np.load("eval56.npz"); print("rows", len(rows), "eval56", len(Z["meta"]), "idx match", bool(np.all(np.array(rows)[:, :2] == Z["meta"][:, :2])) if len(rows) == len(Z["meta"]) else "LEN MISMATCH")
