"""Internal description baseline and paired crops; no official text score policy."""
from dataclasses import replace
from functools import partial
import math

import numpy as np
from PIL import Image

from .schema import resolve_image, validate_sample
from .text_select import bert_f1, select_medoid


def configured_scorer(config):
    if config["kind"] == "placeholder_exact":
        return lambda candidates, references: [float(c == r) for c, r in zip(candidates, references, strict=True)]
    if config["kind"] == "bert_f1":
        return partial(bert_f1, **config["options"])
    raise ValueError(f"Unknown text scorer {config['kind']!r}")


def fit_representatives(samples, scorer, key=lambda sample, instance: instance.label):
    pools = {}
    for sample in samples:
        for instance in validate_sample(sample).instances:
            if instance.text is not None:
                pools.setdefault(key(sample, instance), []).append(instance.text)
    return {group: select_medoid(sentences, scorer=scorer).sentence for group, sentences in pools.items()}


def baseline_describe(samples, representatives, key=lambda sample, instance: instance.label, *, missing="error"):
    result = []
    for sample in samples:
        instances = []
        for instance in sample.instances:
            group = key(sample, instance)
            if group not in representatives and missing == "error":
                raise ValueError(f"{sample.sample_id}: no training description for group {group!r}")
            if missing not in ("error", "empty"):
                raise ValueError("missing must be error or empty")
            instances.append(replace(instance, text=representatives.get(group, "")))
        result.append(replace(sample, instances=instances))
    return result


def paired_crops(sample, instance, inputs, *, expansion=.1, resolver=None, jitter=None, rng=None):
    """Same clipped integer bbox for all aligned modalities; uint16 fixed scaling.

    expansion is fraction of bbox width/height added on EACH side. Source images
    must be spatially registered by the upstream adapter; dimensions alone cannot
    establish registration. Grayscale is repeated to RGB for the VLM interface.
    """
    validate_sample(sample)
    if not np.isfinite(expansion) or expansion < 0:
        raise ValueError("expansion must be finite and nonnegative")
    x0, y0, x1, y1 = instance.polygon.bounds
    if jitter:
        shift, scale = jitter.get("translation", 0), jitter.get("scale", 0)
        if not np.isfinite([shift, scale]).all() or not 0 <= shift <= 1 or not 0 <= scale < 1:
            raise ValueError("Invalid crop jitter")
        rng = np.random if rng is None else rng
        bw, bh = x1-x0, y1-y0
        cx, cy = (x0+x1)/2+rng.uniform(-shift, shift)*bw, (y0+y1)/2+rng.uniform(-shift, shift)*bh
        factor = rng.uniform(1-scale, 1+scale)
        x0, x1, y0, y1 = cx-bw*factor/2, cx+bw*factor/2, cy-bh*factor/2, cy+bh*factor/2
    dx, dy = (x1-x0)*expansion, (y1-y0)*expansion
    h, w = sample.size
    bounds = (max(0, math.floor(x0-dx)), max(0, math.floor(y0-dy)),
              min(w, math.ceil(x1+dx)), min(h, math.ceil(y1+dy)))
    left, top, right, bottom = bounds
    if right <= left or bottom <= top:
        raise ValueError(f"{sample.sample_id}: instance crop is outside image")
    from .segmentation import input_image
    images = []
    for spec in inputs:
        # Reuse the exact explicit scaling policy, then adapt 1ch to VLM RGB.
        image = resolve_image(sample, spec["name"], resolver)
        if image.ndim == 2:
            image = image[..., None]
        channels = spec.get("channels", list(range(image.shape[2])))
        if len(channels) == 1:
            spec = dict(spec, channels=channels*3)
        cropped=replace(sample,images={spec['name']:image[top:bottom,left:right]},
                        size=(bottom-top,right-left),instances=[])
        array, _ = input_image(cropped, {"inputs": [spec]})
        if array.shape[2] != 3:
            raise ValueError("VLM modality must select one or three channels")
        images.append(Image.fromarray(array, mode="RGB"))
    return images, bounds
