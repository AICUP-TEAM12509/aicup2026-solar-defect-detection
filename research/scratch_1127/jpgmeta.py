"""List JPEG marker segments (APPn sizes) for a few test IR images: does any radiometric / EXIF payload survive?"""
import sys, struct
from pathlib import Path
from collections import Counter
D = Path(sys.argv[1]); fs = sorted(D.glob("*.jpg"))
tot = Counter()
for f in fs:
    b = f.read_bytes(); i = 2; segs = []
    while i < len(b) - 4 and b[i] == 0xFF:
        m = b[i + 1]
        if m == 0xDA: break
        L = struct.unpack(">H", b[i + 2:i + 4])[0]; segs.append((hex(m), L, b[i + 4:i + 10]))
        i += 2 + L
    for m, L, h in segs: tot[(m, h[:4])] += 1
    if f in fs[:3]: print(f.name, len(b), [(m, L, h) for m, L, h in segs])
print(len(fs), tot.most_common(12))
