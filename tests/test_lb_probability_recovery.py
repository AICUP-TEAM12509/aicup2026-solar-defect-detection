import importlib.util
from pathlib import Path
import pytest
from shapely.geometry import box
from aicup_solar.schema import Instance


def test_saved_confidence_restores_binary_probability():
    spec=importlib.util.spec_from_file_location('lb_analysis',Path(__file__).parents[1]/'scripts/analyze_lb_probabilities.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.anomaly_probability(Instance(box(0,0,1,1),'solar_panel',confidence=.8)) == pytest.approx(.2)
    assert mod.anomaly_probability(Instance(box(0,0,1,1),'hotspot',confidence=.8)) == .8
    for confidence in [None,float('nan'),-1,2]:
        with pytest.raises(ValueError): mod.anomaly_probability(Instance(box(0,0,1,1),'hotspot',confidence=confidence))
