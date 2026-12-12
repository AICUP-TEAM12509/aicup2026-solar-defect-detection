import json
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
gq, g8, g8pw, x1, a15 = (L(n) for n in ("gq", "g8", "g8pw", "x1", "a15"))
X = {(r["k"], r["i"]): r for r in json.load(open("topx.json"))}
H = lambda d, k, i: d[k][i]["label"] == "hotspot"
so = sorted(kk for kk in X if H(gq, *kk) and not H(g8, *kk) and X[kk]["rel"] >= .98 and not H(g8pw, *kk))
x1t = sorted(kk for kk in X if H(x1, *kk) and not H(a15, *kk) and X[kk]["rel"] >= .98 and not H(g8pw, *kk))
G = json.load(open("greytop.json"))
gd = sorted(((r["k"], r["i"]) for r in G if r["hot"] and r["rel"] < .98), key=lambda kk: (kk[0], -[r["rel"] for r in G if (r["k"], r["i"]) == kk][0]))
json.dump({"add": [[k, i, "gq"] for k, i in so]}, open("ed_gsw.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump({"add": [[k, i, "x1"] for k, i in x1t]}, open("ed_x1t.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump({"del": [[k, i] for k, i in gd]}, open("ed_gyd.json", "w", encoding="utf-8"), ensure_ascii=False)
print("swap-out-top", len(so), "x1t", len(x1t), "grey del", len(gd), "overlap so&x1t", len(set(so) & set(x1t)))
