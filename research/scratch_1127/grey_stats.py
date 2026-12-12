"""Training IR per group: frames, frames with hotspot, hotspots, modules, hotspot cause groups and approx. distinct
physical modules (hotspot polygons whose centroids repeat across frames are not identifiable without registration, so
report count of distinct reason sentences as a proxy).  Aggregates only."""
import sys
sys.path.insert(0, r"C:\Users\李尼克\Desktop\testapp\aicup-solar\src")
import yaml
from collections import Counter, defaultdict
from aicup_solar.official_data import read_train
from aicup_solar.causes import cause
cfg = yaml.safe_load(open(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\configs\official_paths.yaml", encoding="utf-8"))
S = [s for s in read_train(cfg) if s.metadata["modality"] == "IR"]
g = defaultdict(lambda: Counter()); causes = defaultdict(Counter); sents = defaultdict(set)
for s in S:
    G = s.group_id; hs = [i for i in s.instances if i.label == "hotspot"]
    g[G]["frames"] += 1; g[G]["mods"] += len(s.instances); g[G]["hot"] += len(hs); g[G]["fr_hot"] += bool(hs)
    for i in hs: causes[G][cause("hotspot", i.text or "")] += 1; sents[G].add(i.text)
for G in sorted(g):
    c = g[G]; print(G, dict(c), f"prev/frame {c['hot']/c['frames']:.2f} frac_frames {c['fr_hot']/c['frames']:.2f} mods/frame {c['mods']/c['frames']:.1f}", dict(causes[G]), "distinct sentences", len(sents[G]))
