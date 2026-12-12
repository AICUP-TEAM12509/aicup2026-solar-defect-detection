from dataclasses import replace
import json

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from aicup_solar.schema import ImageSource, Instance, Sample, resolve_image, samples_from_json, samples_to_json, validate_sample
from aicup_solar.synthetic import generate_samples


def test_lossless_arrays_geometry_and_lazy_source():
    geometry = unary_union([box(0, 0, 5, 5).difference(box(1, 1, 2, 2)), box(7, 7, 9, 9)])
    array = np.arange(200, dtype=">u2").reshape(10, 20)[:, ::2]
    sample = Sample("example", {"ir": array, "lazy": ImageSource("opaque://source", (10, 10, 3), "uint8")},
                    (10, 10), [Instance(geometry, "任意標籤", "描述", .4)], None, True, {"values": [1, None, True, .5]})
    restored = samples_from_json(samples_to_json([sample]))[0]
    assert samples_to_json([restored]) == samples_to_json([sample])
    assert restored.images["ir"].dtype.str == array.dtype.str
    np.testing.assert_array_equal(restored.images["ir"], array)
    assert shapely.to_wkb(restored.instances[0].polygon) == shapely.to_wkb(geometry)
    assert restored.images["lazy"] == sample.images["lazy"]
    with pytest.raises(ValueError, match="example.*lazy.*resolver"):
        resolve_image(restored, "lazy")
    assert resolve_image(restored, "lazy", lambda _: np.zeros((10, 10, 3), np.uint8)).shape == (10, 10, 3)
    with pytest.raises(ValueError, match="shape/dtype"):
        resolve_image(restored, "lazy", lambda _: np.zeros((10, 10), np.uint16))


def test_validation_context_repair_and_immutable_input():
    bow = Polygon([(0, 0), (4, 4), (0, 4), (4, 0)])
    sample = Sample("bad-geometry", {"x": np.zeros((10, 10), np.uint8)}, (10, 10), [Instance(bow)])
    fixed = validate_sample(sample)
    assert fixed.instances[0].polygon.is_valid and not sample.instances[0].polygon.is_valid
    with pytest.raises(ValueError, match="bad-geometry.*instance 0"):
        samples_to_json([sample])
    with pytest.raises(ValueError, match="bad-geometry.*instance 0"):
        validate_sample(replace(sample, instances=[Instance(Polygon())]))
    with pytest.raises(ValueError, match="bad-geometry.*image 'x'"):
        validate_sample(replace(sample, images={"x": np.zeros((2, 3))}))
    with pytest.raises(ValueError, match="nonfinite"):
        validate_sample(replace(sample, images={"x": np.full((10, 10), np.nan)}))


def test_json_corruption_duplicate_ids_and_synthetic_determinism():
    first, second = generate_samples(8, seed=42), generate_samples(8, seed=42)
    assert samples_to_json(first) == samples_to_json(second)
    assert samples_to_json(first) != samples_to_json(generate_samples(8, seed=43))
    assert all(s.synthetic and s.images["ir"].dtype == np.uint16 for s in first)
    assert len({i.label for s in first for i in s.instances}) == 3
    with pytest.raises(ValueError, match="duplicate"):
        samples_to_json([first[0], first[0]])
    payload = json.loads(samples_to_json(first))
    payload["samples"][0]["images"]["rgb"]["data"] = "AA=="
    with pytest.raises(ValueError, match="synthetic-0000.*byte count"):
        samples_from_json(json.dumps(payload))
