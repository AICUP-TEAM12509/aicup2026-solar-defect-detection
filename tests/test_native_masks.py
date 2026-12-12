import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import yaml
from shapely.geometry import box, Polygon
from aicup_solar.schema import Instance
from aicup_solar.synthetic import generate_samples
from aicup_solar.split import Fold
from aicup_solar.segmentation import export_dataset
from aicup_solar.geometry import polygons_to_mask


def test_global_classes_rare_fold_and_exact_native_masks(tmp_path):
    samples = generate_samples(4, seed=2)
    shape = box(0, 0, 1, 1).union(box(10, 10, 25, 25).difference(box(13, 13, 20, 20)))
    samples[0] = replace(samples[0], instances=[Instance(shape, "common")])
    samples[1] = replace(samples[1], instances=[Instance(box(20, 20, 30, 30), "rare")])
    samples = samples[:2]
    config = yaml.safe_load(Path("configs/seg_smoke.yaml").read_text()) | {"topology_policy": "native_masks"}
    for index in range(2):
        fold = Fold((index,), (1-index,))
        with pytest.warns(UserWarning, match="absent"):
            path = export_dataset(samples, fold, config, tmp_path/str(index))
        metadata = json.loads((path.parent/"conversion.json").read_text())
        assert metadata["class_names"] == ["common", "rare"]
        for split, i in (("train", index), ("val", 1-index)):
            with np.load(path.parent/"masks"/split/f"{i:08d}.npz") as saved:
                expected = polygons_to_mask(samples[i].instances[0].polygon, samples[i].size)
                actual = saved["masks"][0]
                assert np.logical_and(expected, actual).sum()/np.logical_or(expected, actual).sum() == 1
                np.testing.assert_array_equal(actual, expected)
    explicit = config | {"class_names": ["rare", "common"]}
    with pytest.warns(UserWarning):
        path = export_dataset(samples, Fold((0,), (1,)), explicit, tmp_path/"explicit")
    assert yaml.safe_load(path.read_text())["names"] == {0: "rare", 1: "common"}
    from aicup_solar.mask_dataset import NativeMaskDataset
    from ultralytics.cfg import get_cfg
    data = yaml.safe_load(path.read_text())
    dataset = NativeMaskDataset(img_path=str(path.parent/"images/train"), data=data,
        task="segment", imgsz=128, augment=False, hyp=get_cfg(), rect=False)
    np.testing.assert_array_equal(dataset[0]["masks"][0].numpy(), polygons_to_mask(shape, (128, 128)))


@pytest.mark.slow
def test_native_mask_actual_training():
    import os, time
    from aicup_solar.segmentation import train, predict
    from aicup_solar.split import grouped_folds
    root = Path(os.environ.get("AICUP_DATA_ROOT", "D:/aicup-solar" if os.name == "nt" else "/mnt/d/aicup-solar"))
    config = yaml.safe_load(Path("configs/seg_smoke.yaml").read_text())
    config.update(topology_policy="native_masks", output=str(root/"runs"/f"wp4-native-{time.time_ns()}"),
                  ledger=str(root/"runs/wp4-ledger.jsonl"), model=str(root/"yolo11n-seg.pt"))
    samples = generate_samples(12, seed=7)
    fold = grouped_folds(samples, 3, seed=42)[0]
    report = train(samples, fold, config, Path(__file__).resolve().parents[1])
    predictions = predict([samples[i] for i in fold.val_indices], config, report["weights"], Path.cwd())
    assert any(p.instances for p in predictions)
    Path(config["output"], "smoke.json").write_text(json.dumps(report))
    print(report)
