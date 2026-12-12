"""WP54 feasibility (GPT round 5): 12-class InfraredSolarModules (ISM) classifier as a thermal-morphology expert.
  stage train : fit a small CNN on ISM 40x24 crops (12 classes, 10% held out) -> ism_cnn.pt
  stage pvhsd : PV-HSD sequence-held-out val (runs/wp25/val.txt, never trained on by any detector): our IR splitter ->
                modules, black outside, canonical 40x24 luminance crops, label = hot_spot centre inside module*0.9,
                detector scores (old y11s + masked y11s, mean) -> pv_ism.npz
  stage test  : test colour IR modules (gsw geometry) -> ism scores -> test_ism.json
  stage report: enrichment of ISM anomaly score inside the detector-miss pool (det mean < .15) on PV-HSD, correlation
                with blob z, and how many test colour candidates a PV-HSD-chosen threshold would add.
Preprocessing (same for all sources): per-crop (x - median) / max(1.4826 MAD, 2), clipped to [-4, 12]."""
import json, sys
from pathlib import Path
import numpy as np, cv2
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar")
sys.path.insert(0, str(R / "src"))
ISM = Path("D:/aicup-solar/external/infrared-solar-modules/InfraredSolarModules")
CLASSES = ['No-Anomaly', 'Cell', 'Cell-Multi', 'Cracking', 'Hot-Spot', 'Hot-Spot-Multi', 'Diode', 'Diode-Multi',
           'Shadowing', 'Vegetation', 'Soiling', 'Offline-Module']
HOTLIKE = [1, 2, 3, 4, 5]  # local heat morphologies (Cell, Cell-Multi, Cracking, Hot-Spot, Hot-Spot-Multi)
H, W = 40, 24


def prep(g):
    g = g.astype(np.float32); m = np.median(g); s = max(1.4826 * np.median(np.abs(g - m)), 2.)
    return np.clip((g - m) / s, -4, 12)


def canon(lum, quad):
    """quad -> H x W crop with the long side vertical (ISM layout)."""
    q = np.asarray(quad, np.float32)
    a, b = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]), np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
    if a > b: q = np.roll(q, 1, axis=0)  # make q0->q1 the short side
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    return cv2.warpPerspective(lum, cv2.getPerspectiveTransform(q, dst), (W, H), flags=cv2.INTER_AREA)


def net():
    import torch.nn as nn
    c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(c(1, 32), c(32, 32), nn.MaxPool2d(2), c(32, 64), c(64, 64), nn.MaxPool2d(2), c(64, 128), c(128, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(128, len(CLASSES)))


def train():
    import torch, torch.nn.functional as F
    meta = json.load(open(ISM / "module_metadata.json"))
    X = np.stack([prep(cv2.imread(str(ISM / v["image_filepath"]), cv2.IMREAD_GRAYSCALE)) for v in meta.values()])[:, None]
    y = np.array([CLASSES.index(v["anomaly_class"]) for v in meta.values()])
    rng = np.random.default_rng(0); idx = rng.permutation(len(y)); va, tr = idx[:2000], idx[2000:]
    m = net().cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(X).cuda(), torch.tensor(y).cuda()
    w = torch.tensor(1 / np.bincount(y[tr]) ** .5, dtype=torch.float32).cuda(); w = w / w.mean()
    E = 30; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=E * (len(tr) // 128 + 1))
    for e in range(E):
        m.train(); p = rng.permutation(tr)
        for i in range(0, len(p), 128):
            b = torch.tensor(p[i:i + 128]).cuda(); xb = Xt[b]
            if rng.random() < .5: xb = xb.flip(3)
            if rng.random() < .5: xb = xb.flip(2)
            xb = xb + .3 * torch.randn_like(xb)
            loss = F.cross_entropy(m(xb), yt[b], weight=w); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if e % 5 == 4 or e == E - 1:
            m.eval()
            with torch.no_grad(): pr = m(Xt[torch.tensor(va).cuda()]).argmax(1).cpu().numpy()
            yv = y[va]; print(e, "val acc", round(float((pr == yv).mean()), 3), "binary anomaly acc", round(float(((pr > 0) == (yv > 0)).mean()), 3),
                              "hotlike recall", round(float(np.isin(pr[np.isin(yv, HOTLIKE)], HOTLIKE).mean()), 3), flush=True)
    torch.save(m.state_dict(), "ism_cnn.pt")


def scorer():
    import torch
    m = net().cuda(); m.load_state_dict(torch.load("ism_cnn.pt", weights_only=True)); m.eval()
    def f(crops):
        if not len(crops): return np.zeros((0, len(CLASSES)), np.float32)
        x = torch.tensor(np.stack([prep(c) for c in crops])[:, None]).cuda()
        with torch.no_grad():
            p = sum(torch.softmax(m(v), 1) for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3))) / 4
        return p.cpu().numpy()
    return f


def pvhsd():
    import torch
    from ultralytics import YOLO
    from aicup_solar import module_split as ms
    from aicup_solar.module_cls import module_quad
    from aicup_solar.detector_fusion import associate_boxes
    from aicup_solar.ir_blob import module_scores, thermal_intensity
    from aicup_solar.pvhsd import normalise_ir_frame, predict_modules, modules_mask, yolo_records, module_labels
    sp = ms.SplitNet(pretrained=False); st = torch.load("D:/aicup-solar/runs/wp7/split/IR-fold-1.pt", weights_only=True, map_location="cpu")
    sp.load_state_dict(st["model"] if "model" in st else st); sp = sp.cuda().eval()
    dets = [YOLO("D:/aicup-solar/runs/wp25/y11s/weights/best.pt"), YOLO("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt")]
    f = scorer(); files = [Path(l.strip()) for l in open("D:/aicup-solar/runs/wp25/val.txt", encoding="utf-8") if l.strip()]
    rec = {k: [] for k in ("img", "z", "small", "label", "det", "p")}
    for n, fp in enumerate(files):
        rgb = normalise_ir_frame(ms.read_rgb(str(fp)))
        if rgb is None: continue
        Hh, Ww = rgb.shape[:2]; polys = predict_modules(rgb, sp)
        if len(polys) < 2: continue
        masked = rgb * modules_mask((Hh, Ww), polys)[..., None]; blob = module_scores(masked, polys)
        bgr = np.ascontiguousarray(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
        ds = []
        for d in dets:
            r = d.predict(bgr, conf=.02, imgsz=640, verbose=False, device=0)[0]
            ds.append(associate_boxes(polys, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())[0])
        lab = module_labels(polys, [r["center"] for r in yolo_records((fp.parent.parent / "labels" / (fp.stem + ".txt")).read_text().splitlines(), Ww, Hh)])
        lum = thermal_intensity(masked); P = f([canon(lum, module_quad(p)) for p in polys])
        for j in range(len(polys)):
            rec["img"].append(n); rec["z"].append(float(blob["z"][j])); rec["small"].append(bool(blob["small"][j])); rec["label"].append(bool(lab[j]))
            rec["det"].append(float(np.mean([d[j] for d in ds]))); rec["p"].append(P[j])
        if n % 100 == 0: print(n, len(rec["img"]), flush=True)
    np.savez("pv_ism.npz", **{k: np.array(v) for k, v in rec.items()})


def test():
    from shapely.geometry import Polygon
    from aicup_solar.module_cls import module_quad
    from aicup_solar.ir_blob import thermal_intensity
    IMG = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
    gsw = json.load(open(R / "submissions/gsw.json", encoding="utf-8")); T = json.load(open("D:/aicup-solar/runs/wp12/test-blob-scores.json", encoding="utf-8"))
    f = scorer(); out = {}
    for k, mods in gsw.items():
        if "/IR/" not in k or not T[k]["colour"]: continue
        rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(IMG / k), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        lum = thermal_intensity(rgb); out[k] = f([canon(lum, module_quad(Polygon(o["points"]))) for o in mods]).tolist()
    Path("test_ism.json").write_text(json.dumps(out), encoding="utf-8"); print("test frames", len(out))


def report():
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    d = np.load("pv_ism.npz"); ok = ~d["small"]; y = d["label"][ok]; P = d["p"][ok]; det = d["det"][ok]; z = d["z"][ok]
    s_hot = P[:, HOTLIKE].sum(1); s_any = 1 - P[:, 0]
    print("PV-HSD modules", ok.sum(), "positives", y.sum(), "| AUC all: hotlike", round(roc_auc_score(y, s_hot), 3), "anomaly", round(roc_auc_score(y, s_any), 3),
          "det", round(roc_auc_score(y, det), 3), "z", round(roc_auc_score(y, z), 3))
    print("spearman hotlike vs z", round(spearmanr(s_hot, z)[0], 3), "vs det", round(spearmanr(s_hot, det)[0], 3))
    for nm, pool in (("det<.15", det < .15), ("det<.15 & z<6", (det < .15) & (z < 6))):
        yy, ss = y[pool], s_hot[pool]
        print(f"pool {nm}: n {pool.sum()} pos {yy.sum()} base {yy.mean():.3f} AUC hotlike {roc_auc_score(yy, ss):.3f} anomaly {roc_auc_score(yy, s_any[pool]):.3f} z {roc_auc_score(yy, z[pool]):.3f}")
        for t in (.3, .5, .7, .9):
            k = ss >= t; tpr, fpr = (k & yy).sum() / max(yy.sum(), 1), (k & ~yy).sum() / max((~yy).sum(), 1)
            print(f"   hotlike>={t}: n {k.sum()} tp {(k & yy).sum()} prec {(k & yy).sum() / max(k.sum(), 1):.3f} TPR/FPR {tpr / max(fpr, 1e-9):.1f}")
    for c in range(len(CLASSES)):
        top = P.argmax(1) == c
        if top.sum(): print(f"   argmax {CLASSES[c]:15s} n {top.sum():6d} prec {y[top].mean():.3f}")
    if Path("test_ism.json").exists():
        Tt = json.load(open("test_ism.json")); M = json.load(open("D:/aicup-solar/runs/wp29c/mean-4.json", encoding="utf-8"))
        gcb = json.load(open(R / "submissions/gcb.json", encoding="utf-8")); B = json.load(open("D:/aicup-solar/runs/wp12/test-blob-scores.json", encoding="utf-8"))
        rows = []
        for k, v in Tt.items():
            dm = M[k]["det"]
            if len(dm) != len(v): continue
            for i, p in enumerate(v): rows.append((sum(p[c] for c in HOTLIKE), dm[i], gcb[k][i]["label"] == "hotspot", B[k]["z"][i]))
        A = np.array(rows, float); hot = A[:, 2] == 1
        print("test colour modules", len(A), "| hotlike mean: gcb hotspots", A[hot, 0].mean().round(3), "others", A[~hot, 0].mean().round(3),
              "| AUC hotlike for gcb-hotspot membership", round(roc_auc_score(hot, A[:, 0]), 3), "| PV-HSD same:", round(roc_auc_score(d["det"][ok] >= .15, s_hot), 3))
        for t in (.3, .5, .7, .9):
            c = (A[:, 0] >= t) & (A[:, 1] < .15) & ~hot
            print(f"   test candidates hotlike>={t} & det<.15 & not hot: {c.sum()} (z>=4 among them {(c & (A[:, 3] >= 4)).sum()}) | share of all colour non-hot {c.sum() / (~hot).sum():.3f}")


if __name__ == "__main__":
    {"train": train, "pvhsd": pvhsd, "test": test, "report": report}[sys.argv[1]]()
