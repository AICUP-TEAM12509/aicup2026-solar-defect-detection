import sys, random
from pathlib import Path
import numpy as np
from PIL import Image
root = Path(sys.argv[1]); out = sys.argv[2]
fs = sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.jpg', '.png') and '/IR/' in p.as_posix().replace('\\', '/') + '/')
fs = [p for p in fs if 'IR' in p.parts]
col = []
sizes = {}
for p in fs:
    im = np.asarray(Image.open(p).convert('RGB'), np.int16)
    sizes[im.shape[:2]] = sizes.get(im.shape[:2], 0) + 1
    if np.abs(im[..., 0] - im[..., 2]).mean() > 8:
        col.append(p)
print(len(fs), 'IR', len(col), 'colour', sizes)
random.seed(1)
pick = random.sample(col, min(8, len(col)))
W, H, cols = 320, 256, 4
sheet = Image.new('RGB', (W * cols, H * 2))
for k, p in enumerate(pick):
    sheet.paste(Image.open(p).convert('RGB').resize((W, H)), ((k % cols) * W, (k // cols) * H))
sheet.save(out)
print([p.name for p in pick])
