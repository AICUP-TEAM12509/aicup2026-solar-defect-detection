import numpy as np
from aicup_solar.thermal_contrast import contrast_heat


def test_local_hot_tail_can_be_detected_on_cooler_module_without_labels():
    x=np.array([[220,235,.1],[219,233,.1],[221,234,.1],[80,190,.01]])
    score=contrast_heat(x);assert score[-1]>score[:-1].max()
    np.testing.assert_array_equal(x,np.array([[220,235,.1],[219,233,.1],[221,234,.1],[80,190,.01]]))


def test_empty_or_single_visible_module_is_neutral():
    assert not contrast_heat(np.zeros((3,3))).any()
    assert not contrast_heat(np.array([[50,200,.1]])).any()
    assert len(contrast_heat(np.empty((0,3))))==0
