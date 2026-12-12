"""Compose a submission from g8p plus the label changes of tested files, each relative to its own base.
usage: compose.py OUT test:base [test:base ...]   e.g. compose.py g8q g8pm:g8p g8i:g8
Changed objects are copied whole from the test file (keeps reason). TEXT guard: every frame that had a hotspot keeps one."""
import json, sys, hashlib, subprocess
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
out_name, specs = sys.argv[1], [a.split(":") for a in sys.argv[2:]]
base = L("g8p"); d = {k: [dict(o) for o in v] for k, v in base.items()}
for t, b in specs:
    T, B = L(t), L(b); n = 0
    for k in T:
        assert len(T[k]) == len(B[k]) == len(base[k]), k
        for i, (x, y) in enumerate(zip(T[k], B[k])):
            assert x["points"] == y["points"] == base[k][i]["points"], (k, i)
            if x["label"] != y["label"]: d[k][i] = dict(x); n += 1
    print(t, "vs", b, "changes", n)
for k in d:
    if any(o["label"] == "hotspot" for o in base[k]) and not any(o["label"] == "hotspot" for o in d[k]):
        i = next(i for i, o in enumerate(base[k]) if o["label"] == "hotspot"); d[k][i] = dict(base[k][i]); print("TEXT guard keeps", k, i)
grp = lambda s: {o.get("reason") for v in s.values() for o in v if o.get("reason")}
assert grp(base) <= grp(d), "reason group lost"
out = S / (out_name + ".json"); assert not out.exists(), out
b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print(out_name, "hotspot", sum(o["label"] == "hotspot" for v in d.values() for o in v), "crack", sum(o["label"] == "crack" for v in d.values() for o in v), "sha", hashlib.sha256(b).hexdigest()[:8])
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
print("kit rc", r.returncode, r.stdout[-400:], r.stderr[-300:])
