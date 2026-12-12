"""Deterministic composite builder (GPT round 4, D): one module table, every decision explicit, nothing spliced blindly.
  python -I final_build.py <out_name> [--eo gcl] [--ir gsw] [--add gdp,gxt] [--expect <sha8>]
EO   : geometry + labels + reasons from the --eo file (one of the gcb family; IR part must equal gsw).
IR   : base labels/reasons from --ir; every --add file contributes the modules that are hotspot there and NOT hotspot in
       the IR base (label + reason copied from that file).  IR geometry must be identical in all files.
Checks: aligned module counts, geometry unchanged, no module added twice by conflicting sources, every IR frame that
had a hotspot still has one, every reason string present in the base still present, then the official checker."""
import argparse, hashlib, json, subprocess, sys
from collections import Counter
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
KIT = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
L = lambda n: json.loads((S / f"{n}.json").read_text(encoding="utf-8"))


def main():
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--eo", default="gcl"); a.add_argument("--ir", default="gsw")
    a.add_argument("--add", default=""); a.add_argument("--expect", default=""); a.add_argument("--dry", action="store_true"); a = a.parse_args()
    eo, ir, gsw = L(a.eo), L(a.ir), L("gsw"); adds = {n: L(n) for n in a.add.split(",") if n}
    assert set(eo) == set(ir) == set(gsw)
    out, src = {}, Counter()
    for k in gsw:
        if "/EO/" in k:
            assert len(eo[k]) == len(gsw[k]); out[k] = eo[k]; continue
        assert eo[k] == gsw[k], f"--eo file changes IR in {k}"
        mods = json.loads(json.dumps(ir[k])); assert len(mods) == len(gsw[k])
        for i, o in enumerate(mods): assert o["points"] == gsw[k][i]["points"], (k, i)
        taken = {}
        for n, d in adds.items():
            assert len(d[k]) == len(mods)
            for i, o in enumerate(d[k]):
                assert o["points"] == gsw[k][i]["points"], (n, k, i)
                if o["label"] == "hotspot" and mods[i]["label"] != "hotspot" and i not in taken:
                    taken[i] = n; src[n] += 1
        for i, n in taken.items(): mods[i] = json.loads(json.dumps(adds[n][k][i]))
        out[k] = mods
    # guards
    for k in gsw:
        if "/IR/" in k and any(o["label"] == "hotspot" for o in ir[k]): assert any(o["label"] == "hotspot" for o in out[k]), f"frame lost all hotspots {k}"
    rs = lambda d: {o.get("reason") for v in d.values() for o in v if o["label"] != "solar_panel"}
    assert rs(ir) - {None} <= rs(out), "a reason string disappeared"
    cnt = {l: sum(o["label"] == l for v in out.values() for o in v) for l in ("solar_panel", "hotspot", "crack")}
    b = json.dumps(out, ensure_ascii=False).encode("utf-8"); sha = hashlib.sha256(b).hexdigest()[:8]
    print(a.out, "eo", a.eo, "ir", a.ir, "adds", dict(src), cnt, "sha", sha)
    if a.expect: assert sha == a.expect, f"sha {sha} != expected {a.expect}"
    if a.dry: return
    p = S / f"{a.out}.json"; assert not p.exists(), p; p.write_bytes(b)
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(KIT / "make_submission.py"), "--check", str(p), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\\Windows"})
    print([l for l in r.stdout.splitlines() if "通過" in l or "錯誤" in l or "失敗" in l][:1] or r.stdout[-300:] + r.stderr[-300:])


if __name__ == "__main__":
    main()
