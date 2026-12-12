"""WP18: replace EO crack probabilities in a probability cache with a new EO classifier.

Geometry, IR, causes and sentences are untouched. The new probabilities are rank-mapped
onto the sorted old EO probabilities, so the crack count at any EO threshold is identical
and only the ranking (which modules are called crack) changes. That isolates ranking
quality on the leaderboard's per-class crack F1. Inference is automatic; no test image is
viewed. Use python -I; output cache stays on D:.
"""
import argparse, json, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import numpy as np
import torch
import yaml
from aicup_solar import module_cache, module_split as ms, module_cls as mc
from module_cls import predict


def rank_map(new, old):
    """Values of `old` reassigned so their order follows `new` (ties broken stably)."""
    new = np.asarray(new, np.float64); old = np.asarray(old, np.float64)
    if new.shape != old.shape:
        raise ValueError("shape mismatch")
    out = np.empty_like(old); out[np.argsort(new, kind="stable")] = np.sort(old, kind="stable")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keep-old-top", type=int, default=0, help="keep the old model's N most confident modules on top, rank the rest by the new model")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    if a.out.exists():
        raise FileExistsError(a.out)
    eo = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())["classifier"]["EO"]
    size = tuple(eo["size"]); margin = eo.get("margin", mc.MARGIN)
    samples, raw, sentences, config = module_cache.loads(a.cache.read_text(encoding="utf-8"))
    model = mc.ModuleNet(pretrained=False, arch=eo.get("arch", "resnet34")).cuda()
    model.load_state_dict(torch.load(a.checkpoint, map_location="cuda")); model.eval()
    keys, new_all, old_all = [], [], []; start = time.perf_counter()
    for n, s in enumerate(samples):
        if s.metadata["modality"] != "EO" or not s.instances:
            continue
        quads = [np.asarray(i.polygon.exterior.coords[:-1], np.float32) for i in s.instances]
        view = mc.classifier_view(ms.read_rgb(s.images["image"].uri), "EO")
        crops = np.stack([mc.warp(view, q, size=size, margin=margin) for q in quads])
        new_all.append(predict(model, crops)); old_all.append(np.asarray(raw[s.sample_id]["anomaly"], np.float64)); keys.append(s.sample_id)
        if len(new_all[-1]) != len(old_all[-1]):
            raise ValueError("module count mismatch")
        if n % 100 == 0:
            print(json.dumps(dict(images=n, seconds=round(time.perf_counter() - start))), flush=True)
    sizes = [len(v) for v in new_all]; new = np.concatenate(new_all); old = np.concatenate(old_all)
    order_key = new.astype(np.float64).copy()
    if a.keep_old_top:
        order_key[np.argsort(-old, kind="stable")[:a.keep_old_top]] += 10.  # probabilities are <=1, so these rank first
    mapped = rank_map(order_key, old); offsets = np.cumsum([0] + sizes)
    for k, sid in enumerate(keys):
        raw[sid]["anomaly"] = mapped[offsets[k]:offsets[k + 1]].tolist()
    a.out.write_text(module_cache.dumps(samples, raw, sentences, config), encoding="utf-8")
    top = lambda v, c: set(np.argsort(-v)[:c].tolist())
    for t in (.1, .5):
        c = int((old >= t).sum())
        print(json.dumps(dict(threshold=t, crack_count=c, overlap_with_old=len(top(order_key, c) & top(old, c)))), flush=True)


if __name__ == "__main__":
    main()
