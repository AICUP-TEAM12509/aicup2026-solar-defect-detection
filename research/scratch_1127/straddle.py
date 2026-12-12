"""For a15 colour-IR hotspots: does the hot blob around the module's peak spill into a neighbouring module?
blob = connected pixels >= med + .5*(peak - med) containing the peak (luminance). Report share of blob pixels in
the module itself, in another module, and in no module (gap/black). Also save a contact sheet of examples."""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

S = Path(__file__).parent
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
TEST = Path("D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set")
a15 = json.loads((SUB / "a15.json").read_text(encoding="utf-8"))
peaks = {(r[0], r[1]): r for r in json.load(open(S / "col/peaks.json"))}
cols = json.loads((S / "col/cols.json").read_text())
st = Counter(); rows = []; tiles = []
for k in cols:
    im = cv2.imdecode(np.fromfile(str(TEST / k), np.uint8), cv2.IMREAD_COLOR)
    L = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = np.full(L.shape, -1, np.int32)
    for i, o in enumerate(a15[k]):
        cv2.fillPoly(lab, [np.round(np.asarray(o["points"])).astype(np.int32)], i)
    for i, o in enumerate(a15[k]):
        if o["label"] != "hotspot" or (k, i) not in peaks:
            continue
        m = lab == i
        v = np.where(m, L, -1)
        py, px = np.unravel_index(np.argmax(v), v.shape)
        med = float(np.median(L[m])); pk = float(L[py, px])
        thr = med + .5 * (pk - med)
        n, cc = cv2.connectedComponents((L >= thr).astype(np.uint8), connectivity=8)
        blob = cc == cc[py, px]
        ids = lab[blob]
        own = float(np.mean(ids == i)); other = float(np.mean((ids >= 0) & (ids != i))); none = float(np.mean(ids < 0))
        nbr = Counter(int(x) for x in ids if x >= 0 and x != i).most_common(1)
        fx = peaks[(k, i)][3]
        edge = "right" if fx > .9 else "left" if fx < .1 else "mid"
        rows.append(dict(k=k, i=i, own=own, other=other, none=none, area=int(blob.sum()), edge=edge, nbr=nbr[0][0] if nbr else None,
                         nbr_lab=a15[k][nbr[0][0]]["label"] if nbr else None))
        if len(tiles) < 48 and edge == "right" and len(rows) % 9 == 0:
            x0, y0 = max(px - 40, 0), max(py - 40, 0)
            crop = im[y0:py + 40, x0:px + 40].copy()
            ov = crop.copy()
            for j, oo in enumerate(a15[k]):
                P = np.round(np.asarray(oo["points"]) - [x0, y0]).astype(np.int32)
                cv2.polylines(ov, [P], True, (0, 255, 0) if j == i else (255, 255, 0), 1)
            cv2.circle(ov, (px - x0, py - y0), 3, (0, 0, 255), 1)
            t = np.zeros((80, 160, 3), np.uint8)
            c1 = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_NEAREST); c2 = cv2.resize(ov, (80, 80), interpolation=cv2.INTER_NEAREST)
            t[:c1.shape[0], :80] = c1; t[:c2.shape[0], 80:] = c2
            tiles.append(cv2.resize(t, (320, 160), interpolation=cv2.INTER_NEAREST))
for e in ["right", "left", "mid"]:
    sel = [r for r in rows if r["edge"] == e]
    if not sel:
        continue
    print(e, len(sel), "own", round(np.mean([r["own"] for r in sel]), 3), "other", round(np.mean([r["other"] for r in sel]), 3),
          "none", round(np.mean([r["none"] for r in sel]), 3), "blob px med", int(np.median([r["area"] for r in sel])),
          "spill>=30%", sum(r["other"] >= .3 for r in sel), "nbr labels", dict(Counter(r["nbr_lab"] for r in sel if r["other"] >= .3)))
json.dump(rows, open(S / "straddle.json", "w"))
if tiles:
    rowsimg = [np.hstack(tiles[j:j + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[j:j + 4]))) for j in range(0, len(tiles), 4)]
    cv2.imwrite(str(S / "straddle.png"), np.vstack(rowsimg))
