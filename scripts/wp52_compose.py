"""WP52: compose candidate submissions that share one geometry by applying each one's label changes relative to a
common base. The three classes are scored separately (crack only on EO, hotspot only on IR), so one upload can test a
crack variant and a hotspot variant at the same time.

out = base; for each --with file (in order), every module whose label/reason differs from base is copied into out.
A module changed differently by two files is an error. Geometry must be identical to base (checked). Reason-group
guard: every reason in base must still be present.
usage: python -I scripts/wp52_compose.py --base submissions/a15.json --with submissions/t1.json submissions/m1.json --out submissions/X.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--with", dest="others", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    base = json.loads(a.base.read_text(encoding="utf-8"))
    out = {k: [dict(o) for o in v] for k, v in base.items()}
    owner, st = {}, Counter()
    for f in a.others:
        d = json.loads(f.read_text(encoding="utf-8"))
        if set(d) != set(base):
            raise SystemExit(f"{f}: keys differ from base")
        for k, v in d.items():
            if len(v) != len(base[k]) or any(x["points"] != y["points"] for x, y in zip(v, base[k])):
                raise SystemExit(f"{f}: geometry differs at {k}")
            for i, (x, y) in enumerate(zip(v, base[k])):
                if (x["label"], x.get("reason")) == (y["label"], y.get("reason")):
                    continue
                if (k, i) in owner and (out[k][i]["label"], out[k][i].get("reason")) != (x["label"], x.get("reason")):
                    raise SystemExit(f"conflict at {k}#{i}: {owner[(k, i)]} vs {f}")
                owner[(k, i)] = str(f)
                out[k][i] = dict(x)
                st[f"{f.stem}:{y['label']}->{x['label']}"] += 1
    before = {o["reason"] for v in base.values() for o in v if o.get("reason")}
    after = {o["reason"] for v in out.values() for o in v if o.get("reason")}
    if before - after:
        raise SystemExit(f"reason groups lost: {len(before - after)}")
    a.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    lab = Counter((("IR" if "/IR/" in k else "EO"), o["label"]) for k, v in out.items() for o in v)
    print(json.dumps(dict(changes=dict(st), labels={f"{m}:{l}": n for (m, l), n in sorted(lab.items())}, out=str(a.out))))


if __name__ == "__main__":
    main()
