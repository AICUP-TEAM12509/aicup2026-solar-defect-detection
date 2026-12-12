"""g2s: gdc + the g20 additions whose saturated core is small (core <= 30 px): drop >= 20, top, not gdc hotspot."""
exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
core = np.nan_to_num(feat["core"], nan=999.); sig = np.nan_to_num(feat["sig"], nan=8.)
sel = g20 & (core <= 30)
gdc = L("gdc")
add = [[k, i, "gxt" if g else None] for (k, i), s, g in zip(key, sel, gx) if s and gdc[k][i]["label"] == "solar_panel"]
print("add", len(add), "gxt", sum(a[2] == "gxt" for a in add), "frames", len({a[0] for a in add}), "| median drop", np.median(drop[sel]).round(1), "sig<=3 share", np.mean(sig[sel] <= 3).round(2))
json.dump({"add": add}, open("ed_g2s.json", "w", encoding="utf-8"))
