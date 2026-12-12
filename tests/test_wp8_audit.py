"""Synthetic-only contracts for the module pipeline; never embed private text."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest
from shapely.geometry import box, Polygon
from aicup_solar import module_cls as mc, module_split as ms
from aicup_solar.causes import cause
from aicup_solar.schema import Sample


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(path))
    try:
        spec = importlib.util.spec_from_file_location("wp8_" + name, path / (name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize("value,expected", [(0, 0), (10, 0), (11, 136), (255, 136)])
def test_ir_constant_and_black_view(value, expected):
    result = mc.classifier_view(np.full((8, 12, 3), value, np.uint8), "IR")
    assert result.shape == (8, 12, 3) and result.dtype == np.uint8
    assert (result == expected).all()


def test_ir_single_foreground_pixel():
    rgb = np.zeros((8, 12, 3), np.uint8); rgb[3, 4] = [200, 0, 0]
    result = mc.classifier_view(rgb, "IR")
    assert (result[3, 4] == 136).all() and np.count_nonzero(result) == 3


def test_explicit_panel_break_precedes_conductivity_substring():
    assert cause("hotspot", "測試：模組板破裂處導電性降低") == "panel_break"
    assert cause("hotspot", "測試：內部電性失常") == "internal"


@pytest.mark.parametrize("fold", [-2, 3, 99])
def test_invalid_fold_cannot_silently_train_on_every_sample(fold):
    with pytest.raises(ValueError, match="fold must"):
        script("module_split").fold_indices([], fold)


@pytest.mark.parametrize("label", [0., 1.])
def test_classifier_sampler_handles_single_class_training(label):
    ds = script("module_cls").Crops(np.full((2, 12, 16, 3), 100, np.uint8), np.full(2, label), 0., 20, 42)
    for i in range(20):
        x, y = ds[i]
        assert x.shape == (3, 12, 16) and y.item() == label


def test_assemble_rejects_truncation_and_nonfinite_values():
    pipeline = script("pipeline")
    sample = Sample("synthetic", {"image": np.zeros((8, 12, 3), np.uint8)}, (8, 12), synthetic=True)
    kwargs = dict(threshold=.5, names=["a", "b"], label="crack", sentences={("crack", "a"): "synthetic A"})
    with pytest.raises(ValueError, match="count mismatch"):
        pipeline.assemble(sample, [box(1, 1, 4, 4)], [], [], **kwargs)
    with pytest.raises(ValueError, match="nonfinite"):
        pipeline.assemble(sample, [box(1, 1, 4, 4)], [np.nan], [[.5, .5]], **kwargs)
    assert not pipeline.assemble(sample, [], [], [], **kwargs).instances
    invalid = Polygon([(0, 0), (1, 1), (2, 2)])
    assert not pipeline.assemble(sample, [invalid], [.8], [[.5, .5]], **kwargs).instances
    result = pipeline.assemble(sample, [box(1, 1, 4, 4)], [.8], [np.array([.5, .5])], **kwargs)
    assert result.instances[0].text == "synthetic A"


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_quad_growth_is_working_pixels_and_scale_restored(monkeypatch, scale):
    monkeypatch.setitem(ms.SCALE, "IR", scale)
    image = np.zeros((50, 60, 3), np.uint8); image[10:30, 12:42] = 200
    probability = np.zeros((50, 60), np.float32); probability[12:28, 14:40] = 1
    q0 = ms.split_modules(image, probability, "IR", grow=0, max_distance=8, refine=False)[0][0]
    q1 = ms.split_modules(image, probability, "IR", grow=1, max_distance=8, refine=False)[0][0]
    np.testing.assert_allclose(Polygon(q0).bounds, np.array([11.5, 9.5, 41.5, 29.5]) / scale)
    np.testing.assert_allclose(np.array(Polygon(q1).bounds) - Polygon(q0).bounds, np.array([-1, -1, 1, 1]) / scale)


def test_removed_seeds_and_empty_foreground_return_empty():
    image = np.zeros((10, 10, 3), np.uint8)
    assert not ms.split_modules(image, np.ones((10, 10)), "EO")
    image[:] = 200; p = np.zeros((10, 10)); p[5, 5] = 1
    assert not ms.split_modules(image, p, "EO", min_seed=2)


def test_pipeline_refuses_overwrite_before_loading_data_or_models(tmp_path):
    from types import SimpleNamespace
    out = tmp_path / "submissions/existing"; out.mkdir(parents=True)
    path = out / "predictions.json"; path.write_text("retained", encoding="utf-8")
    with pytest.raises(FileExistsError, match="previous run"):
        script("pipeline").test(SimpleNamespace(root=tmp_path, name="existing"))
    assert path.read_text(encoding="utf-8") == "retained"
