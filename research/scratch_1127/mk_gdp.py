"""gdp: add colour modules passing the 98% rule, not current hotspots, not in gxt, whose unsaturated surroundings fall off
steeply from the hot core (median T in the 1-3 px ring minus 6-10 px ring >= 30) = GPT A2 recall side."""
exec(open("a2add.py", encoding="utf-8").read().split("cand = top & ~cur")[0])
gxt = ld("ed_gxt.json"); gx = np.array([kk in gxt for kk in key])
sel = top & ~cur & (drop >= 30) & ~gx
gswf = L("gsw")
add = [[k, i, None] for (k, i), s in zip(key, sel) if s and gswf[k][i]["label"] == "solar_panel"]
print("sel", sel.sum(), "add", len(add), "frames", len({a[0] for a in add}))
json.dump({"add": add}, open("ed_gdp.json", "w", encoding="utf-8"))
