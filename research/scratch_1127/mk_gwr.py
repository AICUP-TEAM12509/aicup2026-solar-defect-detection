"""gwr deletion list: gsw colour hotspots at frame top with s8>=.15 and whole-module warm (med_z >= .757)."""
exec(open("gptchk.py", encoding="utf-8").read().split("rk = lambda")[0])
medz = feat["medz"]; W = top & cur & (s8 >= .15) & (medz >= .757)
fr = {}
for kk, s, mz in zip(key, W, medz):
    if s: fr.setdefault(kk[0], []).append((mz, kk[1]))
dl = [[k, i] for k, v in fr.items() for mz, i in sorted(v)]  # least-warm first -> TEXT guard keeps it
nh = {k: sum(o["label"] == "hotspot" for o in gswf[k]) for k in fr}
print("del", len(dl), "frames", len(fr), "frames losing all", sum(nh[k] == len(fr[k]) for k in fr))
json.dump({"del": dl}, open("ed_gwr.json", "w", encoding="utf-8"))
