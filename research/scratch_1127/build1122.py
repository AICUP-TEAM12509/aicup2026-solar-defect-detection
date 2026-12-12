"""Build 11-22 uploads relative to v1 (same geometry). EO and IR parts are composed independently.
EO ops: drop crack blocks (-> solar_panel, reason removed) or take EO from another file. IR ops: take IR changes from another file."""
import json, sys, hashlib
from pathlib import Path
from collections import Counter
SUB = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((SUB / f"{n}.json").read_text(encoding="utf-8"))
spec={"T":[("028",8),("054",3),("096",8),("109",8),("146",6),("242",13),("280",19),("292",10),("322",6),("327",21),("344",3),("357",28),("401",26),("644",25)],
"E":[("071",9),("282",3)],"F":[("534",130),("585",92)],"G":[("551",22)]}
v1 = L("v1")
def same_geom(a, b):
    assert set(a) == set(b)
    for k in a:
        assert len(a[k]) == len(b[k]) and all(x["points"] == y["points"] for x, y in zip(a[k], b[k])), k
def build(name, drop=(), eo_from=None, ir_from=()):
    out = {k: [dict(o) for o in v] for k, v in v1.items()}
    st = Counter()
    for b in drop:
        for n, i in spec[b]:
            k = f"test/EO/image/test_{n}.jpg"; o = out[k][i]
            assert o["label"] == "crack", (b, k, i, o["label"])
            out[k][i] = {"label": "solar_panel", "points": o["points"]}; st[f"-{b}"] += 1
    if eo_from:
        d = L(eo_from); same_geom(v1, d)
        for k in d:
            if "/EO/" not in k: continue
            for i, (x, y) in enumerate(zip(d[k], v1[k])):
                if (x["label"], x.get("reason")) != (y["label"], y.get("reason")):
                    assert y["label"] == "solar_panel" and x["label"] == "crack"
                    out[k][i] = dict(x); st[f"{eo_from}:EO+crack"] += 1
    for f in ir_from:
        d = L(f); same_geom(v1, d)
        for k in d:
            if "/IR/" not in k: continue
            for i, (x, y) in enumerate(zip(d[k], v1[k])):
                if (x["label"], x.get("reason")) != (y["label"], y.get("reason")):
                    if y["label"] == "hotspot" and x["label"] == "solar_panel":
                        continue  # other file lacks v1's 33 grey adds: keep v1's
                    out[k][i] = dict(x); st[f"{f}:IR {y['label']}->{x['label']}"] += 1
    before = {o["reason"] for v in v1.values() for o in v if o.get("reason")}
    after = {o["reason"] for v in out.values() for o in v if o.get("reason")}
    lost = before - after
    p = SUB / f"{name}.json"
    if p.exists(): raise FileExistsError(p)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    lab = Counter((("IR" if "/IR/" in k else "EO"), o["label"]) for v_k, v in out.items() for k in [v_k] for o in v)
    print(name, dict(st), {f"{m}:{l}": n for (m, l), n in sorted(lab.items())}, "reasons lost", len(lost), "sha", hashlib.sha256(p.read_bytes()).hexdigest()[:8])
for a in sys.argv[1:]:
    exec(a)
