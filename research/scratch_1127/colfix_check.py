"""Independent check of the z-chosen shifts: does module median brightness (med, excludes hot-spot peaks mostly) agree
best at the same shift? Compare rank of the chosen shift among all 25 by med correlation."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
import sys
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\scripts")
from wp49_crack_views import project
S = Path(__file__).parent
pz = json.load(open(S / "palz.json")); res = json.load(open(S / "colfix.json"))
a15 = json.loads(Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions\a15.json").read_text(encoding="utf-8"))
def rc(a, b): return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
cent = {k: np.array([Polygon(o["points"]).buffer(0).centroid.coords[0] for o in a15[k]]) for k in pz}
# re-derive all shift candidates using the stored best pairs is not enough; recompute med corr per shift via the pairs offset logic:
from colfix_lib import shifts
