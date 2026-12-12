import sys, random
from pathlib import Path
from PIL import Image
root, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
fs = sorted([p for p in root.rglob('*') if p.suffix.lower() in ('.jpg', '.png', '.jpeg', '.tif', '.tiff')])
print(len(fs), 'images')
random.seed(0)
pick = random.sample(fs, min(n, len(fs)))
sizes = {}
for p in fs[:400]:
    with Image.open(p) as im:
        sizes[(im.size, im.mode)] = sizes.get((im.size, im.mode), 0) + 1
print(sizes)
W, H, cols = 320, 256, 4
rows = (len(pick) + cols - 1) // cols
sheet = Image.new('RGB', (W * cols, H * rows))
for k, p in enumerate(pick):
    with Image.open(p) as im:
        sheet.paste(im.convert('RGB').resize((W, H)), ((k % cols) * W, (k // cols) * H))
sheet.save(out)
