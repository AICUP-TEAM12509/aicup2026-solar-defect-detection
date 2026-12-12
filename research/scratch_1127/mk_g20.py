"""g20: gdc + every colour module passing the 98% rule, not a gdc hotspot, with core falloff drop >= 20 (gdp used >= 30
and excluded gxt members).  New = drop>=30 gxt members (41) + drop 20-30 (319).  Source gxt keeps its reason."""
exec(open("a2an.py", encoding="utf-8").read().split("hi = s8 >= .15")[0])
drop = np.nan_to_num(feat["drop"], nan=0.0)
gxt = ld("ed_gxt.json"); gx = np.array([kk in gxt for kk in key]); gdp = ld("ed_gdp.json"); gd = np.array([kk in gdp for kk in key])
sel = top & ~cur & ~gd & (drop >= 20)
gdc = L("gdc")
add = [[k, i, "gxt" if g else None] for (k, i), s, g in zip(key, sel, gx) if s and gdc[k][i]["label"] == "solar_panel"]
print("sel", sel.sum(), "add", len(add), "of which gxt", sum(a[2] == "gxt" for a in add), "frames", len({a[0] for a in add}),
      "| drop>=30", int((sel & (drop >= 30)).sum()), "25-30", int((sel & (drop >= 25) & (drop < 30)).sum()), "20-25", int((sel & (drop < 25)).sum()))
json.dump({"add": add}, open("ed_g20.json", "w", encoding="utf-8"))
