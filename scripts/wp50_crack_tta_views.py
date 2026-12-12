"""WP50: more official-baseline crack candidates (multi-scale / TTA runs of the PRB-FPN detector on test EO, conf >= .01)
accepted only when two overlapping views agree.

Per base EO module: score per run = max conf of crack boxes with IoU >= --min-iou; ensemble = mean over runs.
A solar_panel module becomes crack if ensemble >= --strong, or ensemble >= --weak and some linked view's module (WP49
linking, projected centroid) also has ensemble >= --weak or is already a crack. Reasons as WP48/49, reason-group guard.
Runs (prb/detect.py --classes 0 --conf-thres .01 --save-txt --save-conf, labels in YOLO xywhn + conf):
  D:/aicup-solar/runs/wp50/eo_{1280_plain,1280_aug,1600_plain,960_plain}/labels
usage: python -I scripts/wp50_crack_tta_views.py --base submissions/v1.json --weak .1 --strong .5 --out submissions/t1.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
RUNS = ["eo_1280_plain", "eo_1280_aug", "eo_1600_plain", "eo_960_plain"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path, default=Path("D:/aicup-solar/runs/wp50"))
    p.add_argument("--weak", type=float, default=.1)
    p.add_argument("--strong", type=float, default=.5)
    p.add_argument("--min-iou", type=float, default=.3)
    p.add_argument("--agg", choices=["mean", "max"], default="mean", help="combine the runs' per-module scores")
    p.add_argument("--out", type=Path)
    p.add_argument("--scan", action="store_true", help="print counts for a threshold grid and exit")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    import numpy as np
    from shapely.geometry import Polygon, box
    from wp49_crack_views import link, project, module_at, read_grey, TEST
    base = json.loads(a.base.read_text(encoding="utf-8"))
    eo = sorted(k for k in base if "/EO/" in k)
    polys = {k: [Polygon(o["points"]).buffer(0) for o in base[k]] for k in eo}
    score = {k: np.zeros((len(RUNS), len(base[k]))) for k in eo}
    for r, run in enumerate(RUNS):
        for k in eo:
            f = a.runs_dir / run / "labels" / (Path(k).stem + ".txt")
            if not f.exists():
                continue
            for line in f.read_text().split("\n"):
                if not line.strip():
                    continue
                c, x, y, w, h, conf = map(float, line.split())
                b = box((x - w / 2) * 1920, (y - h / 2) * 1080, (x + w / 2) * 1920, (y + h / 2) * 1080)
                for i, pp in enumerate(polys[k]):
                    if pp.intersects(b):
                        iou = pp.intersection(b).area / (pp.union(b).area + 1e-9)
                        if iou >= a.min_iou:
                            score[k][r, i] = max(score[k][r, i], conf)
    ens = {k: (v.max(0) if a.agg == "max" else v.mean(0)) for k, v in score.items()}
    links = link({k: read_grey(TEST / k) for k in eo})
    nb = {}
    for ka, kb, H in links:
        for i, pp in enumerate(polys[ka]):
            q = project(H, np.asarray(pp.centroid.coords[0]))
            j = module_at(polys[kb], q) if (0 <= q[0] < 1920 and 0 <= q[1] < 1080) else None
            if j is not None:
                nb.setdefault((ka, i), []).append((kb, j))

    def decide(weak, strong):
        add = []
        for k in eo:
            for i, o in enumerate(base[k]):
                if o["label"] != "solar_panel":
                    continue
                s = ens[k][i]
                if s >= strong:
                    add.append((k, i, "strong"))
                elif s >= weak and any(ens[kb][j] >= weak or base[kb][j]["label"] == "crack" for kb, j in nb.get((k, i), [])):
                    add.append((k, i, "views"))
        return add
    cur = [(k, i) for k in eo for i, o in enumerate(base[k]) if o["label"] == "crack"]
    print(json.dumps(dict(base_cracks=len(cur), base_crack_ens_pct=np.percentile([ens[k][i] for k, i in cur], [10, 25, 50, 75]).round(3).tolist(),
                          linked_modules=len(nb))))
    if a.scan:
        for weak in [.03, .05, .1, .15, .2]:
            for strong in [.3, .5, .7]:
                c = Counter(t for _, _, t in decide(weak, strong))
                print(weak, strong, dict(c))
        return
    if a.out.exists():
        raise FileExistsError(a.out)
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    add = decide(a.weak, a.strong)
    cr = Counter(o["reason"] for v in base.values() for o in v if o["label"] == "crack" and o.get("reason"))
    for k, i, _ in add:
        out[k][i]["label"] = "crack"
        kir = k.replace("/EO/", "/IR/")
        paired = kir in base and any(o["label"] in ("hotspot", "crack") for o in base[kir])
        same = Counter(o["reason"] for kk, v in base.items() if "/EO/" in kk for o in v if o["label"] == "crack" and o.get("reason")
                       and (kk.replace("/EO/", "/IR/") in base and any(x["label"] in ("hotspot", "crack") for x in base[kk.replace("/EO/", "/IR/")])) == paired)
        out[k][i]["reason"] = (same or cr).most_common(1)[0][0]
    before = {o["reason"] for v in base.values() for o in v if o.get("reason")}
    after = {o["reason"] for v in out.values() for o in v if o.get("reason")}
    if before - after:
        raise SystemExit("reason groups lost")
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(added=dict(Counter(t for _, _, t in add)), labels=dict(Counter(o["label"] for v in out.values() for o in v)), out=str(a.out))))


if __name__ == "__main__":
    main()
