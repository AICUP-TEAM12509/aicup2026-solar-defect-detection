import json, sys
from collections import Counter
base = json.load(open(sys.argv[1], encoding='utf-8')); new = json.load(open(sys.argv[2], encoding='utf-8'))
col = {k.replace('IR/', 'test/IR/image/') if False else k for k in []}
det = json.load(open('D:/aicup-solar/runs/wp25/test-det-scores.json'))
colour = {k for k, v in det.items() if v['colour']}
assert base.keys() == new.keys()
diff = Counter()
for k in base:
    a = sorted(json.dumps(o, sort_keys=True) for o in base[k]); b = sorted(json.dumps(o, sort_keys=True) for o in new[k])
    if a == b: continue
    is_col = any(k.endswith(c.split('/')[-1]) and '/IR/' in k for c in colour)
    pts_a = sorted(json.dumps(o['points']) for o in base[k]); pts_b = sorted(json.dumps(o['points']) for o in new[k])
    la = Counter(o['label'] for o in base[k]); lb = Counter(o['label'] for o in new[k])
    diff[('IR' if '/IR/' in k else 'EO', 'colour' if is_col else 'grey', 'same_geom' if pts_a == pts_b else 'geom_changed', lb['hotspot'] - la['hotspot'], lb['crack'] - la['crack'])] += 1
for x, n in sorted(diff.items(), key=lambda t: -t[1])[:15]: print(x, n)
print('changed images', sum(diff.values()))
