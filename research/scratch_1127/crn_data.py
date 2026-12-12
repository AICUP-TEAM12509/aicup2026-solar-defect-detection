"""Corner-refiner dataset from OOF predictions (wp7 oof-best, 3-fold group CV) vs train GT.
For every 1-to-1 matched (IoU >= .5, any label) pair of 4-gons: warp the image so the PREDICTED quad maps to a fixed
square inset by M px inside an SxS crop; target = GT corners in that canonical frame minus the canonical corners.
EO input: RGB.  IR input: [z-scored grey, foreground mask (max>10), z-scored grey] so the same conversion can be applied
to the pseudo-colour test frames.  Writes crn_{EO,IR}.npz."""
import json, sys
from pathlib import Path
import cv2, numpy as np, shapely, shapely.wkb
R = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar"); sys.path.insert(0, str(R / "src"))
from aicup_solar.official_scoring import class_image
from aicup_solar.official_data import polygon
S, M = 64, 14
CAN = np.array([[M, M], [S - M, M], [S - M, S - M], [M, S - M]], np.float64)


def order(q):
    q = np.asarray(q, np.float64).reshape(4, 2); c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]  # clockwise on screen (y down)
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def ir_input(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32); fg = (bgr.max(2) > 10).astype(np.float32)
    return g, fg


def crop(img3, q):
    H = cv2.getPerspectiveTransform(q.astype(np.float32), CAN.astype(np.float32))
    return cv2.warpPerspective(img3, H, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), H


def make_input(bgr, modality):
    if modality == "EO":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    g, fg = ir_input(bgr)
    return np.dstack([g, fg * 255, g]).astype(np.float32)


def finish(c, modality):
    if modality == "EO":
        return c.astype(np.uint8)
    g = c[..., 0]; fg = c[..., 1] > 127; v = g[fg] if fg.sum() > 20 else g.ravel()
    z = np.clip((g - v.mean()) / (v.std() + 1e-3) * 40 + 128, 0, 255)
    return np.dstack([z, fg * 255, z]).astype(np.uint8)


if __name__ == "__main__":
    d = json.load(open("D:/aicup-solar/runs/wp7/pipeline/oof-best.json", encoding="utf-8"))["samples"]
    O = lambda p: type("O", (), {"polygon": p})()
    out = {m: dict(X=[], Y=[], P=[], G=[], grp=[], frame=[], lab=[]) for m in ("EO", "IR")}
    for fi, s in enumerate(d):
        mod = s["metadata"]["modality"]
        shp = json.load(open(s["metadata"]["label_path"], encoding="utf-8"))["shapes"]
        gt = [(polygon(x["points"]), np.array(x["points"], float), x["label"]) for x in shp]
        pr = [shapely.wkb.loads(bytes.fromhex(o["wkb"])) for o in s["instances"]]
        if not gt or not pr: continue
        r = class_image([O(g[0]) for g in gt], [O(p) for p in pr])
        path = s["images"]["image"]["uri"].split(":", 1)[1]
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR); img = make_input(bgr, mod)
        for i, j in r["matches"]:
            gp = gt[i][1]; pp = np.array(pr[j].exterior.coords)[:-1]
            if len(gp) != 4 or len(pp) != 4: continue
            P = order(pp); G0 = order(gp)
            G = min((np.roll(G0, k, 0) for k in range(4)), key=lambda x: np.abs(x - P).max())
            c, H = crop(img, P)
            Gc = cv2.perspectiveTransform(G[None].astype(np.float64), H)[0]
            o = out[mod]; o["X"].append(finish(c, mod)); o["Y"].append((Gc - CAN).ravel().astype(np.float32))
            o["P"].append(P.astype(np.float32)); o["G"].append(G.astype(np.float32)); o["grp"].append(s["group_id"]); o["frame"].append(fi); o["lab"].append(gt[i][2])
        if fi % 200 == 0: print(fi, {m: len(v["X"]) for m, v in out.items()}, flush=True)
    for m, o in out.items():
        np.savez_compressed(f"crn_{m}.npz", X=np.array(o["X"]), Y=np.array(o["Y"]), P=np.array(o["P"]), G=np.array(o["G"]),
                            grp=np.array(o["grp"]), frame=np.array(o["frame"]), lab=np.array(o["lab"]))
        Y = np.array(o["Y"]); print(m, len(Y), "| |target| canonical px pct", np.percentile(np.abs(Y), [50, 90, 99]).round(2))
