"""WP55 label fix (match scripts/wp28_pvhsd_masked.py): keep a PV-HSD box only if its centre lies inside the module mask.
The mask is the same for every render of a frame; a centre is inside if it is non-black (5x5 max channel > 12) in ANY of
that frame's saved masked renders.  Rewrites runs/<root>/{train,val}/labels in place.  Usage: fix_labels.py <root>"""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2
root = Path(sys.argv[1]); tot = kept = 0; frames_no_box = 0
for split in ("train", "val"):
    groups = defaultdict(list)
    for f in sorted((root / split / "images").glob("*.jpg")): groups[f.stem.rsplit("_", 1)[0]].append(f)
    for stem, fs in groups.items():
        ims = [cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR).max(2) for f in fs]
        inside = np.maximum.reduce([cv2.dilate(m, np.ones((5, 5), np.uint8)) for m in ims]) > 12
        H, W = inside.shape
        for f in fs:
            lp = root / split / "labels" / (f.stem + ".txt"); lines = [l for l in lp.read_text().splitlines() if l.strip()]
            keep = [l for l in lines if inside[min(int(float(l.split()[2]) * H), H - 1), min(int(float(l.split()[1]) * W), W - 1)]]
            tot += len(lines); kept += len(keep); frames_no_box += not keep
            lp.write_text("\n".join(keep) + ("\n" if keep else ""))
print(root, "boxes before", tot, "kept", kept, "removed (centre outside module mask)", tot - kept, "| label files now empty", frames_no_box)
