import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from aicup_solar.segmentation import input_image, export_dataset, train, predict
from aicup_solar.synthetic import generate_samples
from aicup_solar.split import grouped_folds
from aicup_solar.scoring import (evaluate, placeholder_greedy_iou, placeholder_detection_f1,
    placeholder_exact_text, placeholder_macro_mean, weighted_total)

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('channels',[3,4])
@pytest.mark.parametrize('tamper',[False,True])
def test_standard_predict_preserves_provenance_and_records_only_final_status(tmp_path,monkeypatch,channels,tamper):
    from types import SimpleNamespace
    import ultralytics
    from aicup_solar.provenance import lineage
    weight=tmp_path/'model.pt';weight.write_bytes(b'original')
    config=yaml.safe_load((REPO/'configs/seg_smoke.yaml').read_text())
    config['ledger']=str(tmp_path/'ledger.jsonl')
    if channels==3:config['inputs']=config['inputs'][:1]
    calls=[]
    class Model:
        def __init__(self,path):assert Path(path)==weight
        def predict(self,image,**options):
            assert image.shape[2]==channels and options['retina_masks']
            calls.append(image.shape)
            if tamper:weight.write_bytes(b'changed')
            return [SimpleNamespace(masks=None)]
    monkeypatch.setattr(ultralytics,'YOLO',Model)
    samples=generate_samples(2,seed=7)
    if tamper:
        with pytest.raises(ValueError,match='changed'):predict(samples,config,weight,REPO)
    else:
        output=predict(samples,config,weight,REPO)
        source=lineage(output)[0]['branches']['segmentation']
        assert len(source['members'])==1 and len(source['artifacts'])==1 and len(calls)==2
    rows=[json.loads(line) for line in Path(config['ledger']).read_text().splitlines()]
    assert len(rows)==1 and json.loads(rows[0]['notes'])['status']==('failed' if tamper else 'success')


def test_explicit_scaling_channel_order_and_topology(tmp_path):
    from ultralytics.utils.patches import imread
    import cv2
    samples = generate_samples(12, seed=7)
    config = yaml.safe_load((REPO/"configs/seg_smoke.yaml").read_text())
    image, audit = input_image(samples[0], config)
    np.testing.assert_array_equal(image[..., :3], samples[0].images["rgb"])
    expected = np.rint(samples[0].images["ir"].astype(float)/65535*255).astype(np.uint8)
    np.testing.assert_array_equal(image[..., 3], expected)
    assert audit[1]["scaling"]["method"] == "fixed_range"
    bad = dict(config, inputs=[dict(name="ir", scaling={"method": "identity_uint8"})])
    with pytest.raises(ValueError, match="requires uint8"):
        input_image(samples[0], bad)
    fold = grouped_folds(samples, 3, seed=42)[0]
    with pytest.raises(ValueError, match="holes/multipart"):
        export_dataset(samples, fold, dict(config, topology_policy="reject"), tmp_path/"reject")
    dataset = export_dataset(samples, fold, config, tmp_path/"accepted")
    audit = json.loads((dataset.parent/"conversion.json").read_text())
    assert audit["topology_changes"]
    with pytest.raises(FileExistsError, match="nonempty"):
        export_dataset(samples, fold, config, dataset.parent)
    idx = fold.train_indices[0]
    np.testing.assert_array_equal(imread(dataset.parent/"images/train"/f"{idx:08d}.tiff", cv2.IMREAD_UNCHANGED), input_image(samples[idx], config)[0])
    rgb_config = dict(config, inputs=config["inputs"][:1])
    rgb_dataset = export_dataset(samples, fold, rgb_config, tmp_path/"rgb")
    stored_bgr = cv2.imread(str(rgb_dataset.parent/"images/train"/f"{idx:08d}.png"))
    np.testing.assert_array_equal(stored_bgr[..., ::-1], samples[idx].images["rgb"])
    assert yaml.safe_load(rgb_dataset.read_text())["channels"] == 3


@pytest.mark.slow
def test_synthetic_segmentation_end_to_end():
    """Real CUDA train/predict, placeholder score only. Artifacts stay on data disk."""
    import time
    config = yaml.safe_load((REPO/"configs/seg_smoke.yaml").read_text())
    stamp = str(time.time_ns())
    root = Path(os.environ.get("AICUP_DATA_ROOT", "D:/aicup-solar" if os.name == "nt" else "/mnt/d/aicup-solar"))
    config["model"] = str(root/"yolo11n-seg.pt")
    config["output"] = str(root/"runs"/f"wp3-seg-{stamp}")
    config["ledger"] = config["output"]+"/ledger.jsonl"
    samples = generate_samples(12, seed=7)
    fold = grouped_folds(samples, 3, seed=42)[0]
    result = train(samples, fold, config, REPO)
    truth = [samples[i] for i in fold.val_indices]
    predictions = predict(truth, config, result["weights"], REPO)
    assert all(p.sample_id == g.sample_id for p, g in zip(predictions, truth))
    assert any(p.instances for p in predictions)
    score = evaluate(truth, predictions, matcher=placeholder_greedy_iou,
        localization=placeholder_detection_f1, text=placeholder_exact_text,
        combine=weighted_total(1, 1), aggregate=placeholder_macro_mean,
        scoring_name="placeholder_synthetic_wiring", is_placeholder=True)
    report = dict(**result, placeholder_score=score, predictions=sum(len(p.instances) for p in predictions))
    Path(config["output"], "e2e.json").write_text(json.dumps(report, indent=2))
    rows = [json.loads(line) for line in Path(config["ledger"]).read_text().splitlines()]
    assert len(rows) == 2 and all(json.loads(r["notes"])["status"] == "success" for r in rows)
    print(json.dumps(dict(seconds=result["seconds"], predictions=report["predictions"], output=config["output"])))
