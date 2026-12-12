"""Synthetic contracts for the isolated WP8 resolution experiment."""
from types import SimpleNamespace
import numpy as np
import pytest
from shapely.geometry import box
from aicup_solar import module_split as ms
from aicup_solar.schema import Sample, Instance, ImageSource
from test_wp8_audit import script


def test_dataset_keeps_explicit_resolution_and_shrink(monkeypatch):
    cli = script("module_split")
    image = np.full((96, 128, 3), 180, np.uint8)
    sample = Sample("synthetic", {"image": ImageSource("rgbfile:unused", image.shape, "uint8")}, image.shape[:2],
                    [Instance(box(32, 24, 64, 48))], synthetic=True)
    monkeypatch.setattr(ms, "read_rgb", lambda uri: image)
    original = ms.targets; calls = []
    def tracked(polygons, shape, scale, shrink):
        calls.append((scale, shrink))
        return original(polygons, shape, scale, shrink)
    monkeypatch.setattr(ms, "targets", tracked)
    ds = cli.Crops([sample], "IR", 64, 1, 42, scale=3, shrink=4.5)
    x, y = ds[0]
    assert x.shape == (3, 64, 64) and y.shape == (2, 64, 64)
    assert 2.4 <= calls[0][0] <= 3.75 and calls[0][1] == 4.5
    assert ms.SCALE["IR"] == 2  # the production default did not change


def test_tag_and_overwrite_protect_existing_checkpoint(tmp_path):
    cli = script("module_split")
    existing = cli.checkpoint(tmp_path, "IR", 2)
    existing.parent.mkdir(); existing.write_bytes(b"retained model")
    assert cli.checkpoint(tmp_path, "IR", 2, "-wp8-x3") != existing
    with pytest.raises(FileExistsError, match="overwrite"):
        cli.train(SimpleNamespace(root=tmp_path, modality="IR", fold=2, tag=""))
    assert existing.read_bytes() == b"retained model"


def test_min_seed_and_area_operate_independently():
    image = np.zeros((32, 40, 3), np.uint8); image[8:20, 10:24] = 180
    p = np.zeros((32, 40), np.float32); p[12:14, 14:16] = .98
    kwargs = dict(seed_threshold=.97, max_distance=20, min_area=24)
    assert len(ms.split_modules(image, p, "IR", min_seed=4, **kwargs)) == 1
    assert not ms.split_modules(image, p, "IR", min_seed=5, **kwargs)
    assert not ms.split_modules(image, p, "IR", min_seed=4, min_area=169, max_distance=20)
    assert not ms.split_modules(image, p, "IR", min_seed=4, min_area=24, max_distance=20, seed_threshold=.99)


def test_explicit_scale_does_not_mutate_default():
    rgb = np.zeros((8, 10, 3), np.uint8)
    assert ms.working_image(rgb, "IR", scale=3).shape == (24, 30, 3)
    assert ms.working_image(rgb, "IR").shape == (16, 20, 3)


def test_oof_cache_does_not_create_seeds_by_half_precision_rounding(tmp_path, monkeypatch):
    import json
    cli = script("module_split")
    image = np.full((24, 30, 3), 200, np.uint8)
    sample = Sample("synthetic", {"image": ImageSource("rgbfile:unused", image.shape, "uint8")}, image.shape[:2],
                    [Instance(box(3, 3, 20, 20), "solar_panel")], synthetic=True)
    class FakeModel:
        def cuda(self): return self
        def eval(self): return self
        def load_state_dict(self, state): pass
    monkeypatch.setattr(ms, "SplitNet", lambda **kwargs: FakeModel())
    monkeypatch.setattr(cli.torch, "load", lambda *args, **kwargs: {"model": {}, "args": {"scale": "1", "shrink": "3"}})
    monkeypatch.setattr(cli, "load_samples", lambda *args: ([sample], [0]))
    monkeypatch.setattr(cli, "fold_indices", lambda *args: ([], [0]))
    monkeypatch.setattr(ms, "read_rgb", lambda *args: image)
    probability = np.full(image.shape[:2], .96999, np.float32)
    assert (probability < .97).all() and (probability.astype(np.float16).astype(np.float32) > .97).all()
    monkeypatch.setattr(ms, "predict_interior", lambda *args: probability)
    (tmp_path / "split").mkdir()
    a = SimpleNamespace(root=tmp_path, modality="EO", fold=2, limit=0, tag="", output_tag="-synthetic", scale=1, shrink=3,
                        seed_t=[.97], grow=[0], fg=[10], dist=[8], min_seed=[6], min_area=[24], mode="assign", no_refine=False, one_at_a_time=False)
    cli.oof(a)
    report = json.loads((tmp_path / "split/EO-synthetic-fold2-oof-report.json").read_text())
    assert report[0]["pred"] == 0
    # Two scores round to the same four decimals. The truly better first
    # combination must survive a later, slightly worse polygon.
    sample.instances[0].polygon = box(-.5, -.5, 29.5, 23.5)
    probability[:] = .98
    a.grow = [0, -.0001]
    cli.oof(a)
    from aicup_solar.schema import samples_from_json
    best = samples_from_json((tmp_path / "split/EO-synthetic-fold2-oof.json").read_text())
    assert best[0].instances[0].polygon.equals_exact(sample.instances[0].polygon, 1e-6, normalize=True)
