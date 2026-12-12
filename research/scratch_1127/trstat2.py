import json, collections
from pathlib import Path
B = Path(r"D:\aicup-solar\data\9_16_train_set\extracted\9_16_train_set\train")
for m in ("IR", "EO"):
    c = collections.Counter(); fr = collections.Counter()
    for f in (B / m / "label").glob("*.json"):
        sh = json.load(open(f, encoding="utf-8"))["shapes"]; L = collections.Counter(s["label"] for s in sh)
        c.update(L); fr[tuple(sorted(k for k in L if k != "solar_panel"))] += 1
    print(m, dict(c), dict(fr))
import json
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
gq = json.loads((S / "gq.json").read_text(encoding="utf-8"))
pal = set(json.load(open("palz.json", encoding="utf-8")))
for grp, sel in (("colour", lambda k: k in pal), ("grey", lambda k: "/IR/" in k and k not in pal), ("EO", lambda k: "/EO/" in k)):
    ks = [k for k in gq if sel(k)]; cnt = collections.Counter(o["label"] for k in ks for o in gq[k])
    hpf = collections.Counter(sum(o["label"] == "hotspot" for o in gq[k]) for k in ks)
    print(grp, len(ks), dict(cnt), "hot/frame", sorted(hpf.items())[:12])
