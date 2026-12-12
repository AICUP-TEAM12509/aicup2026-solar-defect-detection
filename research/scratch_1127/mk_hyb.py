"""Write hyb_sim.py = crn_sim.py (EO only) with variants: c0 CNN everywhere, c1 hybrid (gcb rule), c2 constant (LOGO),
c3 CNN alpha .75."""
s = open("crn_sim.py", encoding="utf-8").read()
s = s.replace('mods = sys.argv[1:] or ["EO", "IR"]', 'mods = ["EO"]')
b = open("bias_sim.py", encoding="utf-8").read()
s = s.replace("ref = {}", b[b.index("BINS = "):b.index("d = json.load")] + "\nref = {}", 1)
old = """                if key in ref:
                    q = Polygon(ref[key][c]); hit[(m, c)] += 1"""
new = """                sd = side(order(cc)); qq = None
                if c == 1 and sd >= 25:
                    qq = order(cc) - cons[(m, s["group_id"], sbin(sd))] if (80 <= sd < 160 or key not in ref) else ref[key][0]
                elif c == 2 and sd >= 25:
                    qq = order(cc) - cons[(m, s["group_id"], sbin(sd))]
                elif c in (0, 3) and key in ref:
                    qq = ref[key][c]
                if qq is not None:
                    q = Polygon(qq); hit[(m, c)] += 1"""
assert old in s
s = s.replace(old, new)
open("hyb_sim.py", "w", encoding="utf-8").write(s)
print("ok")
