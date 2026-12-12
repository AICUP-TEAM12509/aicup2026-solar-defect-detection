exec(open("relfit.py", encoding="utf-8").read().split("lo = rel < .98")[0])
lo = rel < .98; top = ~lo
sf = n250 / np.maximum(area, 1)
gi = json.load(open("D:/aicup-solar/runs/wp7/submissions/cand-wp12-blob8-greyonly/cand-wp12-blob8-greyonly.json", encoding="utf-8")) if False else None
print(f"{'pool':6s} {'cond%':>6s} {'nTop':>5s} {'med sf':>7s} {'sf>.05':>7s} {'sf>.15':>7s} {'med n250':>8s} {'med m4':>7s}")
for n in names:
    m, p = pools[n]; f = top[m].mean(); t = m & top
    c = p / f if f else 0
    print(f"{n:6s} {c:6.1f} {t.sum():5d} {np.median(sf[t]) if t.any() else 0:7.3f} {np.mean(sf[t] > .05) if t.any() else 0:7.2f} {np.mean(sf[t] > .15) if t.any() else 0:7.2f} {np.median(n250[t]) if t.any() else 0:8.0f} {np.nanmedian(m4[t]) if t.any() else 0:7.3f}")
for nm, m in (("g8pw hot", inw & top), ("nonhot top", ~inw & top)):
    print(nm, int(m.sum()), "sf pct", np.percentile(sf[m], [10, 25, 50, 75, 90]).round(3))
