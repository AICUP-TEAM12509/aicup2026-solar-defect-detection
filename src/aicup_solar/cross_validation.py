"""Resumable OOF and strict outer holdout for postprocessor selection."""
import hashlib
import itertools
import json
import os
from pathlib import Path
from .schema import samples_to_json
from .split import grouped_folds
from .segmentation import train
from .seg_ensemble import predict_probabilities, instantiate, save_cache, load_cache
from .seg_ensemble import ensemble_source
from .provenance import attach,check_artifacts,artifacts


def dataset_digest(samples):
    """Descriptor JSON alone cannot detect images overwritten at the same URI."""
    from .schema import ImageSource
    digest=hashlib.sha256(samples_to_json(samples).encode())
    uris=sorted({image.uri for sample in samples for image in sample.images.values() if isinstance(image,ImageSource)})
    for uri in uris:
        prefix=next((p for p in ('npy:','rgbfile:') if uri.startswith(p)),None)
        if prefix is None:raise ValueError('OOF lazy fingerprint requires explicit local npy: or rgbfile: source')
        digest.update(uri.encode());digest.update(bytes.fromhex(sha(uri[len(prefix):])))
    return digest.digest()


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def run_oof(samples, config, repo, *, train_fn=train, predict_fn=predict_probabilities):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    classes = config.get("class_names", sorted({i.label for s in samples for i in s.instances if i.label is not None}))
    config = config | {"class_names": classes}
    signature = hashlib.sha256(dataset_digest(samples)+json.dumps(config, sort_keys=True).encode())
    for file in sorted(Path(__file__).parent.glob("*.py")):
        signature.update(file.name.encode()+file.read_bytes())
    identity = signature.hexdigest()
    manifest_path = root/"oof-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["fingerprint"] != identity:
            raise ValueError("OOF data/config/implementation changed; use a new output directory")
    else:
        manifest = dict(fingerprint=identity, class_names=classes, folds={})
        atomic_json(manifest_path, manifest)
    split = config["split"]
    folds = grouped_folds(samples, split["n_splits"], seed=split["seed"])
    probabilities = [None]*len(samples)
    sources=[None]*len(samples)
    for index, fold in enumerate(folds):
        key = str(index)
        directory = root/f"fold-{index}"
        directory.mkdir(exist_ok=True)
        fold_config = config | {"output": str(directory)}
        state = manifest["folds"].get(key)
        if state is None:
            # A crash mid-training leaves an incomplete dataset; don't pretend it completed.
            # A new attempt directory preserves failed artifacts without recursive deletion.
            attempts = len(list(directory.glob("attempt-*")))
            fold_config["output"] = str(directory/f"attempt-{attempts}")
            result = train_fn(samples, fold, fold_config, repo)
            state = dict(training=result, weights_sha256=sha(result["weights"]),
                         train_ids=[samples[i].sample_id for i in fold.train_indices],
                         val_ids=[samples[i].sample_id for i in fold.val_indices])
            manifest["folds"][key] = state
            atomic_json(manifest_path, manifest)
        if sha(state["training"]["weights"]) != state["weights_sha256"]:
            raise ValueError("Completed fold weights changed")
        validation = [samples[i] for i in fold.val_indices]
        cache = directory/"probabilities.npz"
        if "cache_sha256" not in state:
            if predict_fn is predict_probabilities:
                values,source = predict_fn(validation,fold_config,state['training']['weights'],repo,return_source=True)
            else:
                source=ensemble_source(fold_config,state['training']['weights'])
                values=predict_fn(validation,fold_config,state['training']['weights'],repo)
                check_artifacts(source['artifacts'])
            state['prediction_source']=source
            temporary = directory/"probabilities.tmp.npz"
            save_cache(temporary, validation, values)
            os.replace(temporary, cache)
            state["cache_sha256"] = sha(cache)
            atomic_json(manifest_path, manifest)
        elif sha(cache) != state["cache_sha256"]:
            raise ValueError("Completed fold cache changed")
        values = load_cache(cache, validation)
        if 'prediction_source' not in state:raise ValueError('Legacy OOF cache lacks inference lineage; use a new run')
        check_artifacts(state['prediction_source']['artifacts'])
        for i, value in zip(fold.val_indices, values, strict=True):
            if probabilities[i] is not None: raise ValueError("Duplicate OOF sample")
            probabilities[i] = value
            sources[i]=state['prediction_source']|dict(oof_fold=index,run_fingerprint=identity)
    if any(value is None for value in probabilities):
        raise ValueError("Missing OOF samples")
    options = {k: config["prediction"][k] for k in ("conf", "mask_threshold", "min_area", "simplify_tolerance") if k in config["prediction"]}
    predictions = instantiate(samples, probabilities, **options)
    manifest_artifact=artifacts([manifest_path])
    predictions=[attach([s],'segmentation',source|dict(artifacts=source['artifacts']+manifest_artifact))[0]
                 for s,source in zip(predictions,sources,strict=True)]
    (root/"oof-predictions.json").write_text(samples_to_json(predictions), encoding="utf-8")
    return predictions, probabilities, manifest


def search_holdout(tuning, tuning_probabilities, report, report_probabilities, grid, score_fn):
    if {s.sample_id for s in tuning} & {s.sample_id for s in report}:
        raise ValueError("Tuning/report sample overlap")
    known = {s.group_id for s in tuning if s.group_id is not None}
    if known & {s.group_id for s in report if s.group_id is not None}:
        raise ValueError("Tuning/report group overlap")
    keys = sorted(grid)
    rows = []
    # Geometry depends on threshold/tolerance, not confidence/area filters.
    # Large native masks make re-rasterizing for every grid row prohibitively slow.
    from dataclasses import replace
    import inspect
    geometry_cache={}
    for values in itertools.product(*(grid[k] for k in keys)):
        parameters = dict(zip(keys, values))
        bound=inspect.signature(instantiate).bind(tuning,tuning_probabilities,**parameters)
        bound.apply_defaults()
        options={k:bound.arguments[k] for k in ('conf','mask_threshold','min_area','simplify_tolerance')}
        instantiate([],[],**options) # preserve public validation, including invalid grid entries
        key=options['mask_threshold'],options['simplify_tolerance']
        if key not in geometry_cache:
            geometry_cache[key]=instantiate(tuning,tuning_probabilities,conf=0,min_area=0,
                mask_threshold=key[0],simplify_tolerance=key[1])
        predictions=[replace(s,instances=[replace(i) for i in s.instances if i.confidence>=options['conf'] and i.polygon.area>=options['min_area']]) for s in geometry_cache[key]]
        value = score_fn(tuning, predictions)
        rows.append(dict(parameters=parameters, tuning_score=float(value)))
    if not rows or not all(__import__('math').isfinite(r["tuning_score"]) for r in rows):
        raise ValueError("Empty/nonfinite search")
    best = max(rows, key=lambda row: row["tuning_score"])
    # Report set is evaluated ONCE, after selection. No per-grid holdout scores.
    report_score = score_fn(report, instantiate(report, report_probabilities, **best["parameters"]))
    return dict(grid=rows, selected=best["parameters"], heldout_score=float(report_score),
                tuning_ids=[s.sample_id for s in tuning], report_ids=[s.sample_id for s in report])


def nested_search(samples, config, repo, score_fn):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    outer = grouped_folds(samples, config["split"]["n_splits"], seed=config["split"]["seed"])[config.get("outer_fold", 0)]
    tuning = [samples[i] for i in outer.train_indices]
    report = [samples[i] for i in outer.val_indices]
    classes = config.get("class_names", sorted({i.label for s in samples for i in s.instances if i.label is not None}))
    inner_config = config | {"output": str(root/"inner"), "class_names": classes,
                             "split": config["split"] | {"n_splits": config.get("inner_folds", 2)}}
    _, tuning_probabilities, _ = run_oof(tuning, inner_config, repo)
    # One common training pool excludes ALL outer report labels from every tuned model.
    final_config = config | {"output": str(root/"outer"), "class_names": classes}
    state_path = root/"outer-state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["data_sha"] != hashlib.sha256(dataset_digest(samples)+json.dumps(config, sort_keys=True).encode()).hexdigest():
            raise ValueError("Outer configuration changed")
        if sha(state["weights"]) != state["weights_sha"]: raise ValueError("Outer weights changed")
    else:
        result = train(samples, outer, final_config, repo)
        state = dict(weights=result["weights"], weights_sha=sha(result["weights"]),
                     data_sha=hashlib.sha256(dataset_digest(samples)+json.dumps(config, sort_keys=True).encode()).hexdigest())
        atomic_json(state_path, state)
    report_probabilities = predict_probabilities(report, final_config, state["weights"], repo)
    if min(config["search_grid"].get("conf", [1])) < config["prediction"]["conf"]:
        raise ValueError("Search confidence below candidate extraction floor")
    result = search_holdout(tuning, tuning_probabilities, report, report_probabilities, config["search_grid"], score_fn)
    atomic_json(root/"search-results.json", result)
    return result
