"""Edit a base submission: add hotspots / delete hotspots by (k, i) lists.
usage: mk_edit.py OUT BASE edits.json     edits.json = {"add": [[k, i, source_or_null], ...], "del": [[k, i], ...]}
Adds copy the object from the source file when it is a hotspot there (keeps its reason); otherwise the frame's most
common hotspot reason (falling back to the global most common colour reason). Deletes become solar_panel.
TEXT guard: a frame that had a hotspot keeps one (the deleted one listed first in its frame). Reason groups must not shrink."""
import json, sys, hashlib, subprocess, collections
from pathlib import Path
S = Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
out_name, base_name, ed = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3], encoding="utf-8"))
base = L(base_name); d = {k: [dict(o) for o in v] for k, v in base.items()}
src = {}
GR = collections.Counter(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot" and o.get("reason"))
na = nd = 0
for k, i, s in ed.get("add", []):
    assert base[k][i]["label"] == "solar_panel", (k, i, base[k][i]["label"])
    o = None
    if s:
        if s not in src: src[s] = L(s)
        so = src[s][k][i]; assert so["points"] == base[k][i]["points"], (s, k, i)
        if so["label"] == "hotspot" and so.get("reason"): o = dict(so)
    if o is None:
        rs = collections.Counter(x["reason"] for x in base[k] if x["label"] == "hotspot" and x.get("reason")) or GR
        o = {"label": "hotspot", "points": base[k][i]["points"], "reason": rs.most_common(1)[0][0]}
    d[k][i] = o; na += 1
dl = collections.defaultdict(list)
for k, i in ed.get("del", []):
    assert base[k][i]["label"] == "hotspot", (k, i)
    d[k][i] = {"label": "solar_panel", "points": base[k][i]["points"]}; dl[k].append(i); nd += 1
kept = 0
for k, ii in dl.items():
    if not any(o["label"] == "hotspot" for o in d[k]): d[k][ii[0]] = dict(base[k][ii[0]]); kept += 1; nd -= 1
grp = lambda x: {o.get("reason") for v in x.values() for o in v if o.get("reason")}
assert grp(base) <= grp(d), "reason group lost"
out = S / (out_name + ".json"); assert not out.exists(), out
b = json.dumps(d, ensure_ascii=False).encode("utf-8"); out.write_bytes(b)
print(out_name, "from", base_name, "+", na, "-", nd, "TEXT-kept", kept, "| hotspot", sum(o["label"] == "hotspot" for v in d.values() for o in v), "sha", hashlib.sha256(b).hexdigest()[:8])
kit = Path(r"D:/aicup-solar/data/evaluation_kit/extracted/author-kit_1012")
r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(kit / "make_submission.py"), "--check", str(out), "--test-images", str(kit / "test_images.csv")],
                   capture_output=True, text=True, encoding="utf-8", env={"PYTHONUTF8": "1", "SYSTEMROOT": r"C:\Windows"})
print("kit rc", r.returncode, r.stdout[-300:], r.stderr[-200:])
