"""WP48: add the official tutorial baseline detector's anomalies (PRB-FPN, run locally on the test images) to a base
submission, keeping the base geometry.

For every baseline hotspot / crack box with conf >= --thr-<class>, find the base module (solar_panel) with the highest
IoU on the same image; if IoU >= --min-iou, that module's label becomes the baseline class. Boxes that already overlap
a base anomaly, or that match no module, are ignored. One class per module is kept.
Reason of a new anomaly: the most common base reason among base anomalies of the same class whose paired image
(same test id, other modality) does / does not contain an anomaly (the training-set rule the baseline README shows),
falling back to the most common base reason of that class. A reason-group guard refuses to write if a base reason
disappears.
usage: python -I scripts/wp48_baseline_union.py --base submissions/a15.json \
         --dets D:/aicup-solar/external/official-tutorial/x/aicup_pv_baseline/outputs/detections_c05.json \
         --thr-hotspot .25 --thr-crack .25 --out submissions/b1.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def key(k):
    k = k.replace("\\", "/")
    return k.split("/")[-1], ("IR" if "/IR/" in "/" + k else "EO")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--dets", type=Path, required=True)
    p.add_argument("--thr-hotspot", type=float, default=.25)
    p.add_argument("--thr-crack", type=float, default=.25)
    p.add_argument("--min-iou", type=float, default=.3)
    p.add_argument("--classes", default="hotspot,crack")
    p.add_argument("--drop-unconfirmed", default="", help="comma classes: base anomalies of this class not matched "
                   "by a baseline box (>= thr, IoU >= min-iou) become solar_panel, unless that loses a reason group")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    from shapely.geometry import Polygon
    base = json.loads(a.base.read_text(encoding="utf-8"))
    dets = json.loads(a.dets.read_text(encoding="utf-8"))
    thr = {"hotspot": a.thr_hotspot, "crack": a.thr_crack}
    classes = set(a.classes.split(","))
    bk = {key(k): k for k in base}
    out = {k: [dict(o) for o in v] for k, v in base.items()}

    def has_anom(name, mod):
        k = bk.get((name, mod))
        return k is not None and any(o["label"] in ("hotspot", "crack") for o in out[k])

    # reason table from the base: (class, paired-has-anomaly) -> most common reason
    table, fallback = {}, {}
    for k, v in base.items():
        name, mod = key(k)
        other = "EO" if mod == "IR" else "IR"
        kb = bk.get((name, other))
        paired = kb is not None and any(o["label"] in ("hotspot", "crack") for o in base[kb])
        for o in v:
            if o["label"] in ("hotspot", "crack") and o.get("reason"):
                table.setdefault((o["label"], paired), Counter())[o["reason"]] += 1
                fallback.setdefault(o["label"], Counter())[o["reason"]] += 1
    st = Counter()
    pending = []
    for k, v in dets.items():
        kk = bk.get(key(k))
        if kk is None:
            st["no_base_key"] += 1
            continue
        polys = [Polygon(o["points"]).buffer(0) for o in out[kk]]
        for o in v["objects"]:
            if o["label"] not in classes or o["conf"] < thr[o["label"]]:
                continue
            b = Polygon(o["points"])
            ious = [(pp.intersection(b).area / (pp.union(b).area + 1e-9), i) for i, pp in enumerate(polys)]
            if not ious:
                st["no_module"] += 1
                continue
            iou, i = max(ious)
            if iou < a.min_iou:
                st["no_module"] += 1
                continue
            if out[kk][i]["label"] != "solar_panel":
                st[f"{o['label']}_already_{out[kk][i]['label']}"] += 1
                continue
            pending.append((kk, i, o["label"], o["conf"]))
    # one class per module: keep the highest-confidence baseline class
    best = {}
    for kk, i, lab, c in pending:
        if (kk, i) not in best or c > best[(kk, i)][1]:
            best[(kk, i)] = (lab, c)
    for (kk, i), (lab, c) in best.items():
        out[kk][i]["label"] = lab
        st[f"added_{lab}"] += 1
    for (kk, i), (lab, c) in best.items():
        name, mod = key(kk)
        paired = has_anom(name, "EO" if mod == "IR" else "IR")
        cnt = table.get((lab, paired)) or fallback[lab]
        out[kk][i]["reason"] = cnt.most_common(1)[0][0]
    drop = set(filter(None, a.drop_unconfirmed.split(",")))
    if drop:
        confirmed = set()
        for k, v in dets.items():
            kk = bk.get(key(k))
            if kk is None:
                continue
            polys = [Polygon(o["points"]).buffer(0) for o in out[kk]]
            for o in v["objects"]:
                if o["label"] in drop and o["conf"] >= thr[o["label"]]:
                    b = Polygon(o["points"])
                    for i, pp in enumerate(polys):
                        if out[kk][i]["label"] == o["label"] and pp.intersection(b).area / (pp.union(b).area + 1e-9) >= a.min_iou:
                            confirmed.add((kk, i))
        dropped = []
        for k, v in out.items():
            for i, o in enumerate(v):
                if o["label"] in drop and (k, i) not in confirmed and (k, i) not in best:
                    dropped.append((k, i, o["label"], o.pop("reason", None)))
                    o["label"] = "solar_panel"
        kept = {o["reason"] for v in out.values() for o in v if o.get("reason")}
        for k, i, lab, r in dropped:  # restore every dropped anomaly whose reason group would vanish
            if r is not None and r not in kept:
                out[k][i]["label"] = lab; out[k][i]["reason"] = r; st["restored_for_reason"] += 1
            else:
                st[f"dropped_{lab}"] += 1
    before = {o["reason"] for v in base.values() for o in v if o.get("reason")}
    after = {o["reason"] for v in out.values() for o in v if o.get("reason")}
    if before - after:
        raise SystemExit(f"reason groups lost: {len(before - after)}")
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(**st, labels=dict(Counter(o["label"] for v in out.values() for o in v)), out=str(a.out))))


if __name__ == "__main__":
    main()
