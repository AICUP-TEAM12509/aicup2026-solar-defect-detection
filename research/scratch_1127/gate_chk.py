exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
gdc = L("gdc"); ishot = np.array([gdc[k][i]["label"] == "hotspot" for k, i in key])
print("gdc colour hotspots", ishot.sum(), "top share", np.mean(top[ishot]).round(3))
for n, (m, p) in sorted(pools.items(), key=lambda x: x[1][1]):
    if m.sum() >= 15: print(f"  {n:8s} {p:5.1f} n {m.sum():4d} top share {np.mean(top[m]):.2f}")
