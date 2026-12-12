import json, collections, sys
from shapely.geometry import Polygon
d = json.load(open('D:/aicup-solar/external/official-tutorial/x/aicup_pv_baseline/outputs/detections.json', encoding='utf-8'))
a = json.load(open(sys.argv[1], encoding='utf-8'))
print(list(d)[:2], list(a)[:2])
def key(k):
    k = k.replace('\\', '/')
    return k.split('/')[-1] + ('IR' if '/IR/' in '/' + k else 'EO')
am = {key(k): k for k in a}
st = collections.Counter(); ious = collections.defaultdict(list)
for k, v in d.items():
    kk = key(k)
    if kk not in am:
        st['nokey'] += 1; continue
    ours = [(o['label'], Polygon(o['points']).buffer(0)) for o in a[am[kk]]]
    for o in v['objects']:
        if o['label'] == 'solar_panel':
            continue
        b = Polygon(o['points'])
        best = max(((p.intersection(b).area / (p.union(b).area + 1e-9)), l) for l, p in ours) if ours else (0, 'none')
        st[(o['label'], best[1] if best[0] >= .3 else 'unmatched')] += 1
        ious[o['label']].append(round(best[0], 2))
for k, v in sorted(st.items(), key=str):
    print(k, v)
ours_cnt = collections.Counter(o['label'] for v in a.values() for o in v)
print('ours', ours_cnt)
