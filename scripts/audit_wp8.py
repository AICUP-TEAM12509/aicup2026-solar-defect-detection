"""Write confidential per-sentence audit details only to the external run root."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aicup_solar.schema import samples_from_json
from aicup_solar.causes import cause
from aicup_solar import module_cls as mc, module_split as ms
from module_split import fold_indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    a = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("Use python -I")
    # Refuse to put a report containing real sentences in the repository.
    repo = Path(__file__).resolve().parents[1]
    if a.root.resolve().is_relative_to(repo):
        parser.error("Private audit root must be outside the repository")
    samples = samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8"))
    counts = Counter((i.label, i.text.strip()) for s in samples for i in s.instances if i.label != "solar_panel" and i.text)
    rows = [dict(label=label, text=text, cause=cause(label, text), instances=n) for (label, text), n in sorted(counts.items())]
    folds = []
    for k in range(3):
        tr, va = fold_indices(samples, k)
        train_groups = {samples[i].group_id for i in tr}
        val_groups = {samples[i].group_id for i in va}
        assert train_groups.isdisjoint(val_groups)
        folds.append(dict(fold=k, train_groups=sorted(train_groups), val_groups=sorted(val_groups),
                          training_sentences=len({(i.label, i.text) for j in tr for i in samples[j].instances if i.text})))
    summary = dict(unique=len(rows), unique_by_cause=dict(Counter(r["label"] + "/" + r["cause"] for r in rows)),
                   instances_by_cause=dict(sum((Counter({r["label"] + "/" + r["cause"]: r["instances"]}) for r in rows), Counter())), folds=folds)
    changed = [r for r in rows if r["label"] == "hotspot" and r["cause"] == "panel_break" and "電性" in r["text"]]
    summary["corrected_unique_sentences"] = len(changed)
    summary["corrected_instances"] = sum(r["instances"] for r in changed)
    ramp = np.tile(np.arange(20, 256, dtype=np.uint8), (12, 1))
    plain = mc.classifier_view(np.repeat(ramp[..., None], 3, 2), "IR").astype(float)
    palette_rows = []
    for palette in ms.COLORMAPS:
        rgb = cv2.cvtColor(cv2.applyColorMap(ramp, palette), cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        palette_rows.append(dict(opencv_palette=palette, luminance_decreases=int((np.diff(gray[0].astype(int)) < 0).sum()),
            rank_mae=float(np.abs(mc.classifier_view(rgb, "IR").astype(float) - plain).mean())))
    summary["synthetic_palette_ramp"] = palette_rows
    out = a.root / "audit-wp8"; out.mkdir(exist_ok=True)
    (out / "reason-audit-private.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
