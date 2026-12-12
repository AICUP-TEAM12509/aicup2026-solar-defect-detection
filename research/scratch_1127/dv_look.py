import random, collections, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, cv2
R = Path('D:/aicup-solar/external/dataverse_gfypqw/x')
xs = sorted(R.rglob('*.xml'))
names = collections.Counter(); sizes = collections.Counter()
recs = []
for x in xs:
    t = ET.parse(x).getroot()
    objs = [(o.findtext('name'), [int(float(o.find('bndbox').findtext(k))) for k in ('xmin', 'ymin', 'xmax', 'ymax')]) for o in t.iter('object')]
    for n, _ in objs: names[n] += 1
    recs.append((x.with_suffix('.jpg'), objs))
print(len(xs), names)
random.seed(0); pick = random.sample(recs, 12)
tiles = []
for f, objs in pick:
    im = cv2.imdecode(np.fromfile(str(f), np.uint8), 1); sizes[im.shape] += 1
    for n, (a, b, c, d) in objs: cv2.rectangle(im, (a, b), (c, d), (0, 0, 255), max(2, im.shape[1] // 300))
    tiles.append(cv2.resize(im, (320, 240)))
cv2.imwrite('C:/Users/李尼克/AppData/Local/Temp/claude/4cfb0eafb46be2f4/833bfa02-a90b-4fec-9c61-81a3d2200feb/scratchpad/dv_sheet.jpg', np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]))
print(sizes)
