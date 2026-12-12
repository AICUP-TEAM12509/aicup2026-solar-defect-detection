"""End-to-end: split modules -> classify -> root-cause sentence. Run with python -I.

  oof   out-of-fold predictions for every training image, scored with the
        reimplemented official metric (fold k models never saw fold k groups)
  test  final models on the test set, exported and checked with the official tool
No step reads a test label or edits a prediction by hand.
"""
import argparse, json, sys, time
from collections import Counter
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, yaml
from shapely.geometry import Polygon
from aicup_solar import module_split as ms, module_cls as mc
from aicup_solar.causes import cause as cause_of, CAUSES
from aicup_solar.schema import samples_from_json, samples_to_json, Instance
from aicup_solar.official_scoring import evaluate
from aicup_solar.official_export import OfficialExporter
from aicup_solar.reason_proxy import ReasonMatrix
from aicup_solar import provenance
from aicup_solar.submission import export_submission
from aicup_solar import module_cache
from aicup_solar.anomaly_augment import peer_medians,relative_view
from aicup_solar.relative_thermal import thermal_features,fuse_probability
from module_split import fold_indices, REPO
from module_cls import predict as classify, ANOMALY

CONFIG_PATH = REPO / 'configs/pipeline.yaml'
CONFIG_VALUES = None


def classifier_identity(identity,expected):
    """New checkpoints declare their input contract; legacy weights do not."""
    if identity is None:return
    actual=dict(arch=identity['arch'],size=list(identity['bank']['size']),margin=identity['bank']['margin'],
                relative=identity.get('recipe')=='relative',classes=identity.get('classes',1),task=identity.get('task','binary'))
    if expected['task']=='cause':actual['cause_names']=identity.get('cause_names')
    if actual!=expected:raise ValueError(f'Classifier input contract mismatch: {actual} != {expected}')


def load_net(net, path,expected=None):
    state = torch.load(path, weights_only=True,map_location='cpu')
    if expected is not None:classifier_identity(state.get('identity'),expected)
    net.load_state_dict(state["model"] if "model" in state else state)  # splitter checkpoints wrap the weights
    return net.cuda().eval()


class Models:
    def __init__(self, root, modality, tag):
        """tag: 'fold0'..'fold2' or 'final'."""
        self.modality = modality; self.names = CAUSES[ANOMALY[modality]]
        split_tag = "fold-1" if tag == "final" else tag
        classifier = settings()["classifier"][modality]; self.size = tuple(classifier["size"]); suffix = classifier["suffix"]
        if tag!='final' and any(classifier.get(k) for k in ['anomaly_checkpoint','cause_checkpoint']):
            raise ValueError('Final checkpoint overrides cannot be used for OOF')
        def path(key,default):
            value=Path(classifier.get(key,default));return value if value.is_absolute() else root/value
        paths=[root/'split'/f'{modality}-{split_tag}.pt',path('anomaly_checkpoint',Path('cls')/f'{modality}{suffix}-{tag}.pt'),
               path('cause_checkpoint',Path('cls')/f'{modality}{suffix}-cause-{tag}.pt')]
        self.margin=classifier.get('margin',mc.MARGIN);self.relative=classifier.get('relative',False)
        self.cause_size=tuple(classifier.get('cause_size',self.size));self.cause_margin=classifier.get('cause_margin',mc.MARGIN)
        self.cause_relative=classifier.get('cause_relative',False)
        self.thermal_weight=float(classifier.get('thermal_weight',0)) if modality=='IR' else 0.
        if not 0<=self.thermal_weight<=1:raise ValueError('Thermal weight must be in [0,1]')
        if tag!='final' and self.thermal_weight not in [0,1]:raise ValueError('Fitted fusion weights need outer-fold calibration; use source validation entrypoint')
        self.thermal_records={}
        self.sources = provenance.artifacts(paths)
        if self.thermal_weight:
            self.sources+=provenance.artifacts([REPO/'src/aicup_solar/relative_thermal.py',REPO/'src/aicup_solar/thermal_palette.py',REPO/'src/aicup_solar/module_cls.py'])
        self.split = load_net(ms.SplitNet(pretrained=False), paths[0])
        arch=classifier.get('arch','resnet34');cause_arch=classifier.get('cause_arch','resnet34')
        self.cls = load_net(mc.ModuleNet(pretrained=False,arch=arch), paths[1],
            dict(arch=arch,size=list(self.size),margin=self.margin,relative=self.relative,classes=1,task='binary'))
        self.cause = load_net(mc.ModuleNet(classes=len(self.names), pretrained=False,arch=cause_arch), paths[2],
            dict(arch=cause_arch,size=list(self.cause_size),margin=self.cause_margin,relative=self.cause_relative,classes=len(self.names),task='cause',cause_names=self.names))


def classifier_crops(view,quads,size,margin,relative=False):
    crops=np.stack([mc.warp(view,quad,size=size,margin=margin) for quad in quads])
    if relative:
        peers=peer_medians(crops)
        crops=np.stack([relative_view(crop,peer) for crop,peer in zip(crops,peers)])
    return crops


def cached_quads(polygons):
    if any(p.geom_type!='Polygon' or len(p.exterior.coords)!=5 or len(p.interiors) for p in polygons):raise ValueError('Module geometry cache requires hole-free quadrilaterals')
    return [np.asarray(p.exterior.coords[:-1],np.float32) for p in polygons]


def representative_sentences(matrix, training):
    """Training-only max-over-other-references proxy; hidden official refs unknown."""
    pools = {}
    for sample in training:
        for inst in sample.instances:
            if inst.label != "solar_panel" and inst.text:
                pools.setdefault((inst.label, cause_of(inst.label, inst.text.strip())), []).append(inst.text.strip())
    count = settings().get("reason_selection", {}).get("reference_count", 4)
    return {key: matrix.max_reference_medoid(texts, count) for key, texts in pools.items()}, {key: sorted(set(texts)) for key, texts in pools.items()}


def predict_sample(sample, models, params):
    """Returns (instances, anomaly probabilities). Labels are decided later so thresholds can be tuned without re-running networks."""
    rgb = ms.read_rgb(sample.images["image"].uri)
    image = ms.working_image(rgb, models.modality)
    quads = ms.split_modules(image, ms.predict_interior(models.split, image), models.modality, **params)
    if not quads:
        return [], np.zeros(0), np.zeros((0, len(models.names)))
    points=[q for q,_ in quads]
    anomaly,causes=classify_quads(rgb,points,models,sample.sample_id)
    return [Polygon(q) for q, _ in quads],anomaly,causes


def classify_quads(rgb,points,models,sample_id=None):
    if not len(points):return np.zeros(0),np.zeros((0,len(models.names)))
    view = mc.classifier_view(rgb, models.modality)
    crops=classifier_crops(view,points,models.size,models.margin,models.relative)
    same=(models.cause_size==models.size and models.cause_margin==models.margin and models.cause_relative==models.relative)
    cause_crops=crops if same else classifier_crops(view,points,models.cause_size,models.cause_margin,models.cause_relative)
    anomaly=classify(models.cls,crops)
    if getattr(models,'thermal_weight',0):
        heat,features,z,metadata=thermal_features(rgb,points)
        original=anomaly.copy();anomaly=fuse_probability(anomaly,heat,models.thermal_weight,metadata['usable_relative'])
        models.thermal_records[sample_id]=dict(classifier=original.tolist(),heat=heat.tolist(),features=features.tolist(),z=z.tolist(),metadata=metadata)
    return anomaly,classify(models.cause,cause_crops)


def assemble(sample, polygons, anomaly, causes, threshold, names, label, sentences):
    if not len(polygons) == len(anomaly) == len(causes):
        raise ValueError(f"{sample.sample_id}: polygon/probability count mismatch")
    if not np.isfinite(anomaly).all() or not np.isfinite(causes).all():
        raise ValueError(f"{sample.sample_id}: nonfinite classifier probabilities")
    instances = []
    for polygon, p, c in zip(polygons, anomaly, causes):
        if not polygon.is_valid or polygon.area <= 0:
            continue
        if p >= threshold:
            # only causes that have a training sentence can be emitted
            order = [names[k] for k in np.argsort(-c, kind="stable") if (label, names[k]) in sentences]
            instances.append(Instance(polygon, label, sentences[(label, order[0])] if order else None, float(p)))
        else:
            instances.append(Instance(polygon, "solar_panel", None, float(1 - p)))
    return replace(sample, instances=instances)


def run(samples, indices, models, params, log):
    out = {}
    start = time.perf_counter()
    for n, i in enumerate(indices):
        out[i] = predict_sample(samples[i], models, params)
        if n % 100 == 0:
            print(json.dumps(dict(stage=log, images=n, seconds=round(time.perf_counter() - start, 1))), flush=True)
    return out


def settings():
    import copy
    return copy.deepcopy(CONFIG_VALUES) if CONFIG_VALUES is not None else yaml.safe_load(CONFIG_PATH.read_text())


def split_params(a, modality=None):
    values = settings()["split"]
    return values if modality is None else values[modality]


def oof(a):
    samples = samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8"))
    with np.load(a.root / "reason-matrix.npz") as z:
        matrix = ReasonMatrix(z["texts"].tolist(), z["scores"])
    out = a.root / "pipeline"; out.mkdir(exist_ok=True)
    raw = {}; fold_sentences = {}; references = {}
    for fold in range(3):
        train_idx, val_idx = fold_indices(samples, fold)
        fold_sentences[fold], _ = representative_sentences(matrix, [samples[i] for i in train_idx])
        for modality in ("EO", "IR"):
            models = Models(a.root, modality, f"fold{fold}")
            chosen = [i for i in val_idx if samples[i].metadata["modality"] == modality]
            for i, value in run(samples, chosen, models, split_params(a, modality), f"fold{fold}-{modality}").items():
                raw[i] = (fold, modality, value)
            del models; torch.cuda.empty_cache()
    _, all_refs = representative_sentences(matrix, samples)
    cause_fn = lambda key, j, obj: (obj.label, cause_of(obj.label, obj.text.strip()))
    truth_map = {s.sample_id: s.instances for s in samples}
    rows = []; best = None
    for te in a.thr_eo:
        for ti in a.thr_ir:
            pred = []
            for i, sample in enumerate(samples):
                fold, modality, (polygons, anomaly, causes) = raw[i]
                pred.append(assemble(sample, polygons, anomaly, causes, te if modality == "EO" else ti, CAUSES[ANOMALY[modality]], ANOMALY[modality], fold_sentences[fold]))
            # optimistic text proxy: the hidden references contain the training sentences of the true cause
            result = evaluate(samples, pred, cause=cause_fn, references=all_refs, scorer=matrix.single)
            row = dict(thr_eo=te, thr_ir=ti, score=round(result["score"], 4), **result["details"],
                       per_class={k: dict(recall=round(v["recall"], 4), precision=round(v["precision"], 4), gt=v["gt"], pred=v["pred"]) for k, v in result["per_class"].items()},
                       text_means={str(k): (None if v is None else round(v, 3)) for k, v in result["text"]["means"].items()}, text_matched={str(k): v for k, v in result["text"]["matched_counts"].items()})
            folds = {}
            for fold in range(3):
                keys = [s.sample_id for i, s in enumerate(samples) if raw[i][0] == fold]
                r = evaluate(truth_map, {s.sample_id: s.instances for s in pred}, subset=keys, cause=cause_fn, references=all_refs, scorer=matrix.single)
                folds[fold] = dict(score=round(r["score"], 4), **r["details"])
            row["folds"] = folds; rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
            if best is None or row["score"] > best[0]:
                best = (row["score"], pred)
    (out / "oof-report.json").write_text(json.dumps(dict(split=split_params(a), rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "oof-best.json").write_text(samples_to_json(best[1]), encoding="utf-8")


def test(a):
    out = a.root / "submissions" / a.name
    path = out / f"{a.name}.json"
    if path.exists() or (out / "predictions.json").exists():
        raise FileExistsError(f"Refusing to overwrite a previous run: {out}")
    config = yaml.safe_load((REPO / "configs/official_paths.yaml").read_text())
    samples = samples_from_json((a.root / "prepared/test.json").read_text(encoding="utf-8"))
    geometry=None
    if getattr(a,'geometry_cache',None):
        cached,cached_raw,sentences,cached_config=module_cache.loads(a.geometry_cache.read_text(encoding='utf-8'))
        geometry={s.sample_id:s for s in cached}
        if set(geometry)!={s.sample_id for s in samples}:raise ValueError('Geometry cache IDs mismatch')
        if cached_config['split']!=settings()['split'] or cached_config['reason_selection']!=settings()['reason_selection']:raise ValueError('Geometry cache split/sentence settings mismatch')
        for sample in samples:
            if geometry[sample.sample_id].size!=sample.size or geometry[sample.sample_id].images!=sample.images:raise ValueError('Geometry cache image identity mismatch')
        reason_sources=provenance.artifacts([a.geometry_cache,a.root/'prepared/test.json'])
    else:
        reason_sources = provenance.artifacts([a.root / "reason-matrix.npz", a.root / "prepared/train.json",a.root/'prepared/test.json'])
        train = samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8"))
        with np.load(a.root / "reason-matrix.npz") as z:
            matrix = ReasonMatrix(z["texts"].tolist(), z["scores"])
        sentences, _ = representative_sentences(matrix, train)
    pred = [None] * len(samples)
    raw_cache = {}
    thermal_records={}
    thresholds = dict(EO=a.thr_eo[0], IR=a.thr_ir[0])
    effective_config=settings();effective_config['anomaly_threshold']=thresholds
    for modality in ("EO", "IR"):
        chosen = [i for i, s in enumerate(samples) if s.metadata["modality"] == modality]
        if geometry is not None and a.tag=='final' and not getattr(a,'force_reclassify',False) and cached_config['classifier'][modality]==settings()['classifier'][modality]:
            source=dict(artifacts=reason_sources,config_sha256=provenance.config_sha(effective_config),modality=modality,cached_classifier_reuse=True)
            for ordinal,i in enumerate(chosen):
                old=geometry[samples[i].sample_id];r=cached_raw[old.sample_id]
                if a.limit and ordinal>=a.limit:
                    item=replace(old,instances=[]);raw_cache[old.sample_id]=dict(anomaly=[],causes=[],names=r['names'])
                else:
                    item=assemble(old,[x.polygon for x in old.instances],np.array(r['anomaly']),np.array(r['causes']),thresholds[modality],r['names'],ANOMALY[modality],sentences)
                    raw_cache[old.sample_id]=r
                pred[i]=provenance.attach([item],'classifier_cache_reuse',source)[0]
            print(json.dumps(dict(stage='classifier_cache_reuse',modality=modality,images=len(chosen))),flush=True)
            continue
        models = Models(a.root, modality, a.tag)
        if a.limit:  # wiring smoke only: remaining images stay empty
            for i in chosen[a.limit:]:
                pred[i] = replace(samples[i], instances=[])
            chosen = chosen[:a.limit]
        if geometry is None:outputs=run(samples, chosen, models, split_params(a, modality), f"test-{modality}")
        else:
            outputs={}
            for ordinal,i in enumerate(chosen):
                polygons=[x.polygon for x in geometry[samples[i].sample_id].instances]
                points=cached_quads(polygons)
                anomaly,causes=classify_quads(ms.read_rgb(samples[i].images['image'].uri),points,models,samples[i].sample_id)
                outputs[i]=(polygons,anomaly,causes)
                if ordinal%100==0:print(json.dumps(dict(stage='cached_geometry_'+modality,images=ordinal)),flush=True)
        for i, (polygons, anomaly, causes) in outputs.items():
            pred[i] = assemble(samples[i], polygons, anomaly, causes, thresholds[modality], models.names, ANOMALY[modality], sentences)
            raw_cache[samples[i].sample_id] = dict(anomaly=anomaly.tolist(), causes=causes.tolist(), names=models.names)
        # Include empty smoke outputs too, and hash the reason matrix that was loaded.
        source = dict(artifacts=models.sources + reason_sources,
                      config_sha256=provenance.config_sha(effective_config), tag=a.tag, modality=modality)
        own = [i for i, s in enumerate(samples) if s.metadata["modality"] == modality]
        attached = provenance.attach([pred[i] for i in own], "module_pipeline", source)
        for i, sample in zip(own, attached):
            pred[i] = sample
            raw_cache.setdefault(sample.sample_id, dict(anomaly=[], causes=[], names=models.names))
        thermal_records.update(getattr(models,'thermal_records',{}))
        del models; torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw-probabilities.json").write_text(module_cache.dumps(pred, raw_cache, sentences, effective_config), encoding="utf-8")
    if thermal_records:(out/'thermal-components.json').write_text(json.dumps(thermal_records,allow_nan=False),encoding='utf-8')
    (out / "predictions.json").write_text(samples_to_json(pred), encoding="utf-8")
    exporter = OfficialExporter(config["kit"])
    export_submission(samples, out / "predictions.json", exporter, path,
        config=dict(max_text_length=500, require_text=False, require_confidence=False, coordinate_tolerance=1000000),
        config_bytes=json.dumps(effective_config, sort_keys=True).encode(), repo=REPO, ledger=a.root / "pipeline/ledger.jsonl")
    import hashlib
    counts = Counter(i.label for s in pred for i in s.instances)
    summary = dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size, checker=exporter.last_check, objects=dict(counts),
                   images_with_anomaly={m: sum(any(i.label != "solar_panel" for i in s.instances) for s in pred if s.metadata["modality"] == m) for m in ("EO", "IR")},
                   empty_images=sum(not s.instances for s in pred), parameters=effective_config, models=a.tag, limit=a.limit)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"); print(json.dumps(summary, ensure_ascii=False))


def reassemble(a):
    samples, raw, sentences, config = module_cache.loads(a.cache.read_text(encoding="utf-8"))
    thresholds = dict(EO=a.thr_eo[0], IR=a.thr_ir[0])
    pred=[]
    for s in samples:
        r=raw[s.sample_id]; m=s.metadata['modality']
        item=assemble(s,[i.polygon for i in s.instances],np.array(r['anomaly']),np.array(r['causes']),thresholds[m],r['names'],ANOMALY[m],sentences)
        item=provenance.attach([item],'reassembly',dict(artifacts=provenance.artifacts([a.cache]),thresholds=thresholds))[0]
        pred.append(item)
    out=a.root/'submissions'/a.name; out.mkdir(parents=True,exist_ok=True)
    path=out/(a.name+'.json')
    if path.exists(): raise FileExistsError(path)
    predictions=out/'predictions.json'; predictions.write_text(samples_to_json(pred),encoding='utf-8')
    exporter=OfficialExporter(yaml.safe_load((REPO/'configs/official_paths.yaml').read_text())['kit'])
    config['anomaly_threshold']=thresholds
    export_submission(samples,predictions,exporter,path,config=dict(max_text_length=500,require_text=False,require_confidence=False,coordinate_tolerance=1000000),
        config_bytes=json.dumps(config,sort_keys=True).encode(),repo=REPO,ledger=a.root/'pipeline/ledger.jsonl')
    summary=dict(sha256=provenance.file_sha(path),objects=dict(Counter(i.label for s in pred for i in s.instances)),checker=exporter.last_check,thresholds=thresholds)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))


def main():
    global CONFIG_PATH,CONFIG_VALUES
    p = argparse.ArgumentParser(); p.add_argument("command", choices=["oof", "test", "reassemble"])
    p.add_argument('--cache',type=Path)
    p.add_argument('--geometry-cache',type=Path,help='Reuse verified module-cache polygons and frozen sentences; re-run classifiers only')
    p.add_argument('--force-reclassify',action='store_true',help='Re-run even unchanged classifiers when verifying cache equivalence')
    p.add_argument('--config',type=Path,default=CONFIG_PATH)
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7")); p.add_argument("--name", default="submission")
    p.add_argument("--tag", default="final"); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--thr-eo", dest="thr_eo", type=float, nargs="+"); p.add_argument("--thr-ir", dest="thr_ir", type=float, nargs="+")
    a = p.parse_args()
    if not sys.flags.isolated:
        p.error("Use python -I")
    CONFIG_PATH=a.config;CONFIG_VALUES=yaml.safe_load(CONFIG_PATH.read_text(encoding='utf-8'))
    a.thr_eo=a.thr_eo if a.thr_eo is not None else [settings()['anomaly_threshold']['EO']]
    a.thr_ir=a.thr_ir if a.thr_ir is not None else [settings()['anomaly_threshold']['IR']]
    if a.command!='oof' and (len(a.thr_eo)!=1 or len(a.thr_ir)!=1 or not all(0<=v<=1 for v in a.thr_eo+a.thr_ir)):
        p.error('test/reassemble require one threshold per modality in [0,1]')
    if a.command=='reassemble' and a.cache is None: p.error('--cache required')
    {"oof": oof, "test": test, "reassemble": reassemble}[a.command](a)


if __name__ == "__main__":
    main()
