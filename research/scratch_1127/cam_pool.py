exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
D = {t: json.load(open(f"det_span_{t}.json")) for t in ("old", "agc", "cam")}
SC = {t: np.array([D[t][k]["640"][i] for k, i in key]) for t in D}
gdc = L("gdc"); ishot = np.array([gdc[k][i]["label"] == "hotspot" for k, i in key])
P = {t: top & ~ishot & (SC["old"] < .15) & (SC[t] >= .15) for t in ("agc", "cam")}
print("gated pool agc", P["agc"].sum(), "cam", P["cam"].sum(), "both", (P["agc"] & P["cam"]).sum())
for t in ("agc", "cam"):
    m = P[t]; print(t, "overlaps", {n: int((m & pm).sum()) for n, (pm, p) in pools.items() if (m & pm).sum()}, "drop>=30", np.mean(drop[m] >= 30).round(2))
print("corr agc-cam all modules", np.corrcoef(SC["agc"], SC["cam"])[0, 1].round(3))
