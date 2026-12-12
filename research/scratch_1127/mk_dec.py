"""Write dec_sim.py = hyb_sim.py with 4 variants on EO 4-gons (side >= 25):
c0 const translation + const shape (= constant fix, LOGO)
c1 CNN translation + CNN shape (= CNN; constant fallback for unmatched)
c2 const translation + CNN shape   (GPT B2)
c3 CNN translation + const shape
translation = mean of the 4 corner moves, shape = the rest.  Also reports F1 per size bin."""
s = open("hyb_sim.py", encoding="utf-8").read()
old_start = s.index("                sd = side(order(cc)); qq = None")
old_end = s.index("                if qq is not None:")
new = """                sd = side(order(cc)); qq = None
                if sd >= 25:
                    q0 = order(cc); dk = -cons[(m, s["group_id"], sbin(sd))]
                    dn = (ref[key][0] - q0) if key in ref else dk
                    tk, tn = dk.mean(0), dn.mean(0)
                    qq = q0 + [dk, dn, tk + (dn - tn), tn + (dk - dk.mean(0))][c]
"""
s = s[:old_start] + new + s[old_end:]
# per-size-bin accounting: tag the class key with a bin of the GT-matched size -> simpler: split frames' polygons by pred size
s = s.replace('for cls in ("solar_panel", "hotspot", "crack"):\n        gt = [O(polygon(x["points"])) for x in shp if x["label"] == cls]',
              'for cls in ("solar_panel",):\n        gt = [O(polygon(x["points"])) for x in shp if x["label"] == cls]')
open("dec_sim.py", "w", encoding="utf-8").write(s)
print("ok")
