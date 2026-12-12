"""CPU-only analysis of saved probabilities. No test labels or manual edits."""
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from aicup_solar.schema import samples_from_json
from aicup_solar.module_split import read_rgb
from aicup_solar.official_scoring import evaluate

THRESHOLDS = [.5, .3, .2, .1, .05, .02]


def anomaly_probability(instance):
    if instance.confidence is None or not np.isfinite(instance.confidence) or not 0 <= instance.confidence <= 1:
        raise ValueError("Missing/invalid confidence; cannot reconstruct probability")
    return 1-instance.confidence if instance.label == "solar_panel" else instance.confidence


def main():
    if not sys.flags.isolated: raise SystemExit("Use python -I")
    root = Path("D:/aicup-solar/runs/wp7")
    reports = {}
    curves = []
    for name, path in [("test", root / "submissions/sub03/predictions.json"), ("oof", root / "pipeline/oof-best.json")]:
        samples = [s for s in samples_from_json(path.read_text(encoding="utf-8")) if s.metadata["modality"] == "IR"]
        groups = defaultdict(list); images = defaultdict(int)
        for sample in samples:
            rgb = read_rgb(sample.images["image"].uri)
            foreground = rgb.max(2) > 10
            colorful = bool(foreground.any() and ((rgb.max(2)-rgb.min(2)>10)&foreground).sum()/foreground.sum() > .1)
            color = "pseudocolor" if colorful else "gray"
            n = len(sample.instances); size = "under10" if n < 10 else "10to49" if n < 50 else "50plus"
            values = [anomaly_probability(i) for i in sample.instances]
            for key in ["all", color, size, color+"/"+size]:
                images[key] += 1; groups[key].extend(values)
        reports[name] = {key: dict(images=images[key], modules=len(v),
            counts={str(t):int((np.array(v)>=t).sum()) for t in THRESHOLDS},
            quantiles=np.quantile(v,[0,.5,.9,.99,1]).tolist() if v else []) for key,v in groups.items()}
        if name == "oof":
            ids = {s.sample_id for s in samples}
            truth = [s for s in samples_from_json((root / "prepared/train.json").read_text(encoding="utf-8")) if s.sample_id in ids]
            for t in THRESHOLDS:
                pred = [replace(s, instances=[replace(i,label="hotspot" if anomaly_probability(i)>=t else "solar_panel") for i in s.instances]) for s in samples]
                c = evaluate(truth,pred)["per_class"]["hotspot"]
                curves.append(dict(threshold=t, **c))
    result = dict(distributions=reports, oof_curve=curves,
        identifiability="Public subset size and true labels unknown: GT count is not identifiable from F1 alone",
        idealized_global_scenarios=[dict(precision=q,predictions=117,gt=2*q*117/.072-117) for q in [.25,.5,.9,1.]])
    out = root.parent / "wp9b"; out.mkdir(exist_ok=True)
    (out / "probability-analysis.json").write_text(json.dumps(result,indent=1),encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__": main()
