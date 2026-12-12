import json, csv
from pathlib import Path
from collections import Counter, defaultdict
TR = Path("D:/aicup-solar/data/9_16_train_set/extracted/9_16_train_set/train")
grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open("D:/aicup-solar/data/SolarDefectDataset_supplement/extracted/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
c = defaultdict(Counter)
for mod in ["IR", "EO"]:
    for f in (TR / mod / "label").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        for s in d["shapes"]:
            if s["label"] != "solar_panel":
                c[(mod, s["label"], grp[f.stem])][s.get("reason")] += 1
for k in sorted(c):
    print(k, sum(c[k].values()), "distinct", len(c[k]))
    for r, n in c[k].most_common(3):
        print("   ", n, r)
sub = json.load(open("submissions/a15.json", encoding="utf-8"))
cols = set(json.load(open(r"%s/col/cols.json" % __import__('sys').argv[1])))
rc = Counter((("col" if k in cols else ("grey" if "/IR/" in k else "EO")), o["label"], o["reason"][:40]) for k, v in sub.items() for o in v if o.get("reason"))
for k, n in rc.most_common(12): print(n, k)
