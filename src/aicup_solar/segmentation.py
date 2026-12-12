"""Our internal-to-Ultralytics adapter. No official competition format.

native_masks stores lossless per-instance raster targets for a custom trainer.
Legacy YOLO-text-only exports can reject topology or explicitly approximate hulls.
"""
import json
import warnings
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .geometry import clip_polygon, simplify_polygon, mask_to_polygons, polygons_to_mask
from .ledger import append_record
from .schema import Instance, resolve_image, validate_sample


def input_image(sample, config, resolver=None):
    bands, audit = [], []
    for spec in config["inputs"]:
        array = resolve_image(sample, spec["name"], resolver)
        if array.ndim == 2:
            array = array[..., None]
        channels = spec.get("channels", list(range(array.shape[2])))
        array = array[..., channels]
        scaling = spec["scaling"]
        if scaling["method"] == "identity_uint8":
            if array.dtype != np.uint8:
                raise ValueError(f"{sample.sample_id}/{spec['name']}: identity_uint8 requires uint8")
        elif scaling["method"] == "fixed_range":
            low, high = map(float, scaling["range"])
            if not np.isfinite([low, high]).all() or high <= low:
                raise ValueError("fixed_range requires finite low < high")
            array = np.rint(np.clip((array.astype(np.float64)-low)/(high-low), 0, 1)*255).astype(np.uint8)
        else:
            raise ValueError(f"Unknown scaling: {scaling}")
        bands.append(array)
        audit.append(dict(name=spec["name"], channels=channels, scaling=scaling))
    result = np.concatenate(bands, axis=2)
    if result.shape[2] not in (3, 4):
        raise ValueError("This adapter supports exactly 3 or 4 selected channels")
    return result, audit


def export_dataset(samples, fold, config, output, resolver=None):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing nonempty dataset export directory: {output}")
    observed = {i.label for s in samples for i in s.instances if i.label is not None}
    labels = config.get("class_names", sorted(observed))
    if (not isinstance(labels, list) or any(not isinstance(x, str) or not x for x in labels)
            or len(set(labels)) != len(labels) or not observed.issubset(labels)):
        raise ValueError("class_names must be unique nonempty strings covering all sample labels")
    train_labels = {i.label for index in fold.train_indices for i in samples[index].instances}
    unseen = {i.label for index in fold.val_indices for i in samples[index].instances} - train_labels
    if unseen:
        warnings.warn(f"Validation labels absent from training fold: {sorted(unseen, key=str)}", UserWarning)
    if not labels:
        raise ValueError("Training requires at least one labeled instance")
    changes, scales, sources = [], {}, {}
    policy = config.get("topology_policy", "reject")
    if policy not in ("reject", "convex_hull", "native_masks"):
        raise ValueError("Unknown topology_policy")
    channel_count = None
    for split, indices in (("train", fold.train_indices), ("val", fold.val_indices)):
        for folder in ("images", "labels", "masks"):
            (output/folder/split).mkdir(parents=True, exist_ok=True)
        for index in indices:
            sample = validate_sample(samples[index])
            image, audit = input_image(sample, config, resolver)
            if channel_count is not None and channel_count != image.shape[2]:
                raise ValueError("Inconsistent selected channel count")
            channel_count = image.shape[2]
            scales[sample.sample_id] = audit
            h, w = sample.size
            lines, masks = [], []
            for j, instance in enumerate(sample.instances):
                if instance.label is None:
                    raise ValueError(f"{sample.sample_id} instance {j}: training label is missing")
                polygon = clip_polygon(instance.polygon, w, h)
                if polygon.is_empty:
                    raise ValueError(f"{sample.sample_id} instance {j}: empty after clipping")
                if policy == "native_masks":
                    mask = polygons_to_mask(polygon, sample.size)
                    if not mask.any():
                        raise ValueError(f"{sample.sample_id} instance {j}: empty at pixel centers")
                    masks.append(mask)
                    polygon = polygon.convex_hull  # discovery/bbox metadata ONLY, not loss targets
                if not isinstance(polygon, Polygon) or polygon.interiors:
                    if policy != "convex_hull":
                        raise ValueError(f"{sample.sample_id} instance {j}: YOLO cannot encode holes/multipart; topology_policy=reject")
                    before = polygon.area
                    polygon = polygon.convex_hull
                    changes.append(dict(sample_id=sample.sample_id, instance=j,
                                        original_area=before, exported_area=polygon.area))
                points = np.asarray(polygon.exterior.coords)[:-1]/[w, h]
                lines.append(str(labels.index(instance.label))+" "+" ".join(f"{v:.12g}" for v in points.ravel()))
            stem = f"{index:08d}"
            sources[f"{split}/{stem}"] = dict(sample_id=sample.sample_id, instance_indices=list(range(len(sample.instances))))
            if policy == "native_masks":
                np.savez_compressed(output/"masks"/split/f"{stem}.npz",
                    masks=np.stack(masks) if masks else np.zeros((0, h, w), dtype=bool),
                    classes=np.asarray([labels.index(i.label) for i in sample.instances], dtype=np.int64))
            if channel_count == 3:
                ok = cv2.imwrite(str(output/"images"/split/f"{stem}.png"), image[..., ::-1])
            else:
                ok = cv2.imwritemulti(str(output/"images"/split/f"{stem}.tiff"), [image[..., c] for c in range(4)])
            if not ok:
                raise OSError("Could not write training image")
            (output/"labels"/split/f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    dataset = output/"dataset.yaml"
    dataset.write_text(yaml.safe_dump(dict(path=str(output), train="images/train", val="images/val",
                                           channels=channel_count, names=dict(enumerate(labels)),
                                           native_mask_min_area=config.get('native_mask_min_area',1),
                                           native_fill=config.get('native_fill',114))), encoding="utf-8")
    (output/"conversion.json").write_text(json.dumps(dict(scaling=scales, topology_changes=changes,
        class_names=labels, class_names_source="config" if "class_names" in config else "all_samples",
        instance_sources=sources, topology_policy=policy,
        synthetic=all(s.synthetic for s in samples)), indent=2), encoding="utf-8")
    return dataset


def _record(config, repo, operation, details):
    path = Path(config["ledger"])
    path.parent.mkdir(parents=True, exist_ok=True)
    append_record(path, repo=repo, config=json.dumps(config, sort_keys=True).encode(),
                  notes=json.dumps(dict(operation=operation, **details), ensure_ascii=False))


def train(samples, fold, config, repo, resolver=None):
    from ultralytics import YOLO
    import time
    output = Path(config["output"]).resolve()
    options = dict(config["training"])
    start = time.perf_counter()
    try:
        if options.get('resume'):raise ValueError('train_seg optimizer resume is not supported; CV resumes completed folds only')
        if config.get('topology_policy')=='native_masks' and any(options.get(k) for k in ('rect','multi_scale','cache','bgr')):
            raise ValueError('native_masks does not support rect/multi_scale/cache/bgr')
        dataset = export_dataset(samples, fold, config, output/"dataset", resolver)
        # Use actual selected channel count, including implicit channel selections.
        if yaml.safe_load(dataset.read_text(encoding="utf-8"))["channels"] == 4:
            options.update(hsv_h=0, hsv_s=0, hsv_v=0)
        model = YOLO(config["model"])
        trainer_options = {}
        if config.get("topology_policy") == "native_masks":
            from .mask_dataset import NativeMaskTrainer
            options.update(overlap_mask=False, mask_ratio=1, rect=False)
            trainer_options["trainer"] = NativeMaskTrainer
        model.train(data=str(dataset), project=str(output), name="train", exist_ok=False, **trainer_options, **options)
        result = dict(weights=str(model.trainer.best), seconds=time.perf_counter()-start,
            amp_enabled=bool(model.trainer.amp),ema_updates=int(model.trainer.ema.updates))
        if config.get('topology_policy')=='native_masks':
            result['native_mosaic_end']=model.trainer.train_loader.dataset.hyp.mosaic
        _record(config, repo, "train_seg", dict(status="success", **result))
        return result
    except Exception as exc:
        _record(config, repo, "train_seg", dict(status="failed", error=repr(exc)))
        raise


def predict(samples, config, weights, repo, resolver=None):
    if "tta" in config or "ensemble_models" in config or "mask_threshold" in config["prediction"]:
        from .seg_ensemble import predict_probabilities, instantiate
        from .provenance import attach
        probabilities,source = predict_probabilities(samples, config, config.get("ensemble_models", weights), repo, resolver,return_source=True)
        options = {k: config["prediction"][k] for k in ("conf", "mask_threshold", "min_area", "simplify_tolerance") if k in config["prediction"]}
        return attach(instantiate(samples, probabilities, **options),'segmentation',source)
    from ultralytics import YOLO
    import time
    predictions = []
    start = time.perf_counter()
    try:
        from .seg_ensemble import ensemble_source
        from .provenance import attach,check_artifacts
        provenance=ensemble_source(config,[weights])
        model = YOLO(str(weights))
        for sample in samples:
            sample = validate_sample(sample)
            image, _ = input_image(sample, config, resolver)
            # Ultralytics ndarray 3ch API expects BGR; multichannel expects declared order.
            source = image[..., ::-1].copy() if image.shape[2] == 3 else image
            options = dict(config["prediction"])
            tolerance = options.pop("simplify_tolerance", 0)
            min_area = options.pop("min_area", 0)
            if not np.isfinite([tolerance, min_area]).all() or min_area < 0 or tolerance < 0:
                raise ValueError("Invalid postprocessing values")
            options["retina_masks"] = True  # native image grid, retain holes/components
            from .native_preprocess import NativeSegmentationPredictor,predictor_factory
            if config.get('topology_policy')=='native_masks':options['rect']=False
            result = model.predict(source,predictor=predictor_factory(NativeSegmentationPredictor,config), verbose=False, **options)[0]
            instances = []
            if result.masks is not None:
                for mask, confidence, cls in zip(result.masks.data, result.boxes.conf, result.boxes.cls):
                    if tuple(mask.shape) != tuple(sample.size):
                        raise ValueError("Expected native-size retina mask")
                    polygon = unary_union(mask_to_polygons(mask.cpu().numpy()))
                    polygon = clip_polygon(simplify_polygon(polygon, tolerance), sample.size[1], sample.size[0])
                    if not polygon.is_empty and polygon.area >= min_area:
                        instances.append(Instance(polygon, label=result.names[int(cls)], confidence=float(confidence)))
            predictions.append(replace(sample, instances=instances))
        check_artifacts(provenance['artifacts'])
        predictions=attach(predictions,'segmentation',provenance)
        _record(config, repo, "predict_seg", dict(status="success", seconds=time.perf_counter()-start,
                                                weights=str(weights), samples=len(samples)))
        return predictions
    except Exception as exc:
        _record(config, repo, "predict_seg", dict(status="failed", error=repr(exc)))
        raise
