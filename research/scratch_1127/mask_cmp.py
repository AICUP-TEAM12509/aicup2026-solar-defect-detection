exec(open("cam_pool.py", encoding="utf-8").read().split('print("gated pool')[0])
DM = {t: json.load(open(f"det_span_m_{t}.json")) for t in ("old", "agc", "cam")}
SM = {t: np.array([DM[t][k]["640"][i] for k, i in key]) for t in DM}
for t in SM: print(t, "corr unmasked-masked", np.corrcoef(SC[t], SM[t])[0, 1].round(3), "| >=.15 agree", np.mean((SC[t] >= .15) == (SM[t] >= .15)).round(4))
Pm = {t: top & ~ishot & (SM["old"] < .15) & (SM[t] >= .15) for t in ("agc", "cam")}
w5t, w5a = P["agc"], P["agc"] & P["cam"]; m5t, m5a = Pm["agc"], Pm["agc"] & Pm["cam"]
print("unmasked: w5t", w5t.sum(), "w5a", w5a.sum(), "agree share", round(w5a.sum() / w5t.sum(), 2))
print("masked  : t", m5t.sum(), "a", m5a.sum(), "agree share", round(m5a.sum() / max(m5t.sum(), 1), 2))
print("overlap w5t&m5t", (w5t & m5t).sum(), "| w5a&m5a", (w5a & m5a).sum(), "| w5a in m5t", (w5a & m5t).sum(), "| w5t-only-agc (47) in m5a", (w5t & ~w5a & m5a).sum())
print("masked agree pool overlaps", {p: int((m5a & pm).sum()) for p, (pm, pr) in pools.items() if (m5a & pm).sum()})
