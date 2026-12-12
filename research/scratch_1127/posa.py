import json, sys
import numpy as np
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")


def summ(rows, name):
    v = [r for r in rows if len([o for o in r["oth"] if np.isfinite(o[2])]) >= 1]
    if not v: print(name, "none"); return
    za = np.array([np.nanmedian([o[2] for o in r["oth"]]) for r in v]); zb = np.array([np.median([o[3] for o in r["oth"]]) for r in v])
    mx = np.array([np.nanmax([o[2] for o in r["oth"]]) for r in v]); ds = np.array([np.nanmedian([o[4] for o in r["oth"]]) for r in v])
    print(f"{name:28s} n {len(v):5d} | med zat {np.median(za):5.2f} P(zat>=2) {(za >= 2).mean():.2f} P(max zat<1) {(mx < 1).mean():.2f}"
          f" | med zb {np.median(zb):5.2f} P(zb>=2) {(zb >= 2).mean():.2f} | peak dist/pitch {np.nanmedian(ds):.2f}")


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]) + .5 * (pos[:, None] == neg[None])).mean()) if len(pos) and len(neg) else float("nan")


if sys.argv[1] == "train":
    T = json.load(open("posc_train.json"))
    summ([r for r in T if r["hot"]], "train GT hot")
    summ([r for r in T if not r["hot"] and r["z"] >= 2], "train non-hot own z>=2")
    summ([r for r in T if not r["hot"] and r["z"] >= 4], "train non-hot own z>=4")
    # among own z>=2 with >=2 links: does position consistency separate as well as module-level other-view z?
    v = [r for r in T if r["z"] >= 2 and sum(np.isfinite(o[2]) for o in r["oth"]) >= 2]
    za = [np.nanmedian([o[2] for o in r["oth"]]) for r in v]; zb = [np.median([o[3] for o in r["oth"]]) for r in v]; h = np.array([r["hot"] for r in v])
    print("own z>=2, >=2 links:", len(v), "hot", int(h.sum()), "| AUC med zat", round(auc(np.array(za)[h], np.array(za)[~h]), 3), "med zb", round(auc(np.array(zb)[h], np.array(zb)[~h]), 3))
    # moving heat: other view module warm (zb>=2) but not at the projected spot (zat<1)
    mv = [r for r in v if np.median([o[3] for o in r["oth"]]) >= 2 and np.nanmedian([o[2] for o in r["oth"]]) < 1]
    print("zb>=2 but zat<1 (heat elsewhere):", len(mv), "labelled hot", sum(r["hot"] for r in mv))
    for g in sorted({r["g"] for r in T}):
        summ([r for r in T if r["hot"] and r["g"] == g], f"  {g} GT hot")
else:
    T = json.load(open("posc_test.json"))
    iso = {tuple(x) for x in json.load(open("g8pi_sets.json"))["iso"]}; prop = {tuple(x) for x in json.load(open("g8pi_sets.json"))["prop"]}
    g8, g8z = (json.loads((S / f).read_text(encoding="utf-8")) for f in ("g8.json", "g8z.json"))
    zonly = {(k, i) for k in g8 for i, (a, b) in enumerate(zip(g8[k], g8z[k])) if a != b}
    summ([r for r in T if r["hot"]], "test g8p hot")
    summ([r for r in T if r["hot"] and (r["k"], r["i"]) in prop], "test g8p prop (24.7%)")
    summ([r for r in T if r["hot"] and (r["k"], r["i"]) in iso], "test g8 iso")
    summ([r for r in T if not r["hot"] and r["z"] >= 2], "test non-hot own z>=2")
    fin = lambda r: [o for o in r["oth"] if np.isfinite(o[2])]
    for th in (0, .5, 1, 1.5):
        D = [r for r in T if r["hot"] and len(fin(r)) >= 2 and max(o[2] for o in fin(r)) < th]
        Dk = {(r["k"], r["i"]) for r in D}
        print(f"DEL hot, >=2 views, max zat<{th}: {len(D)} | in iso {len(Dk & iso)} zonly {len(Dk & zonly)} prop {len(Dk & prop)} | med own z {np.median([r['z'] for r in D]) if D else 0:.2f}")
    for lo, th in ((1.5, 2.5), (1, 2), (2, 3), (1.5, 2)):
        A = [r for r in T if not r["hot"] and r["z"] >= lo and len(fin(r)) >= 2 and min(o[2] for o in fin(r)) >= th]
        print(f"ADD non-hot own z>={lo}, >=2 views, all zat>={th}: {len(A)}")
