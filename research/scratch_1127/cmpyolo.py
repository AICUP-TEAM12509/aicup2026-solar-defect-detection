import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
from wp51_crack_yolo import module_scores, ROOT
base = json.load(open("submissions/v1.json", encoding="utf-8"))
off1280 = module_scores(base, [ROOT / "runs/wp50/eo_1280_plain/labels"])
offmax = module_scores(base, [ROOT / "runs/wp50" / r / "labels" for r in ("eo_1280_plain", "eo_1280_aug", "eo_1600_plain", "eo_960_plain")])
yo = module_scores(base, [Path(sys.argv[1])])
ks = sorted(yo)
Y = np.concatenate([yo[k] for k in ks]); O = np.concatenate([off1280[k] for k in ks]); M = np.concatenate([offmax[k] for k in ks])
L = np.concatenate([[o["label"] == "crack" for o in base[k]] for k in ks])
print("modules", len(Y), "v1 cracks", L.sum())
for t in [.5, .25, .1, .05]:
    y = Y >= t
    print(f"yolo>={t}: {y.sum()} | official1280>=.25 among: {(y & (O >= .25)).sum()} | offmax>=.05: {(y & (M >= .05)).sum()} | v1 crack: {(y & L).sum()}")
print("official1280>=.25:", (O >= .25).sum(), " of which yolo>=.05:", ((O >= .25) & (Y >= .05)).sum(), " yolo>=.25:", ((O >= .25) & (Y >= .25)).sum())
print("v1 cracks yolo score pct", np.percentile(Y[L], [10, 25, 50, 75]).round(3))
