exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
from collections import Counter
lo = rel < .98; top = ~lo; sat = rel >= 1.0
# frame context: how many modules of the frame reach the top
allX = json.load(open("topx.json"))
ntop = Counter(r["k"] for r in allX if r["rel"] >= .98); nmod = Counter(r["k"] for r in allX)
ft = np.array([ntop[k] / nmod[k] for k, _ in key])
d15 = m4 >= .15
fit([lo, top & ~d15 & ~sat, top & ~d15 & sat, top & d15 & ~sat, top & d15 & sat], "det<.15/>=.15 x unsat/sat")
fit([lo, top & ~d15 & (n250 < 30), top & ~d15 & (n250 >= 30), top & d15 & (n250 < 30), top & d15 & (n250 >= 30)], "det x n250<30/>=30")
fit([lo, top & ~d15 & (ft < .3), top & ~d15 & (ft >= .3), top & d15 & (ft < .3), top & d15 & (ft >= .3)], "det x frame-top-frac<.3/>=.3")
fit([lo, top & (ft < .15), top & (ft >= .15) & (ft < .4), top & (ft >= .4)], "frame-top-frac <.15/.15-.4/>=.4")
print("frame top frac pct over modules", np.percentile(ft, [10, 25, 50, 75, 90]).round(2))
for nm, m in (("g8pw hot", inw), ("non-hot top", ~inw & top)):
    print(nm, "by ft bins", [int((m & (ft >= a) & (ft < b)).sum()) for a, b in ((0, .15), (.15, .4), (.4, 1.1))],
          "| det<.15", int((m & ~d15).sum()), "det>=.15", int((m & d15).sum()), "nan det", int((m & np.isnan(m4)).sum()))
