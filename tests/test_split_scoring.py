from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from shapely.geometry import box

from aicup_solar.schema import Instance, Sample
from aicup_solar.split import grouped_folds
from aicup_solar.scoring import (Match, evaluate, placeholder_greedy_iou, placeholder_detection_f1,
                                 placeholder_exact_text, placeholder_macro_mean, weighted_total)


def sample(identity, group=None, labels=("a", "b")):
    return Sample(identity, {"x": np.zeros((12, 12), np.uint8)}, (12, 12),
                  [Instance(box(i*4, 0, i*4+3, 3), label, label) for i, label in enumerate(labels)], group)


def test_placeholder_iou_threshold_is_inclusive():
    instances=sample('edge',labels=('a',)).instances
    assert len(placeholder_greedy_iou(instances,instances,threshold=1.))==1


def test_weighted_total_normalizes_unequal_weights():
    assert weighted_total(1,3)(.2,.6)==pytest.approx(.5)


def test_grouped_stratification_reproducible_no_leakage():
    samples = [sample(str(i), f"g{i//2}") for i in range(12)]
    folds = grouped_folds(samples, 3, seed=7)
    assert folds == grouped_folds(samples, 3, seed=7)
    assert sorted(i for fold in folds for i in fold.val_indices) == list(range(12))
    for fold in folds:
        assert len(fold.val_indices) == 4
        assert {samples[i].group_id for i in fold.train_indices}.isdisjoint({samples[i].group_id for i in fold.val_indices})


def test_missing_groups_rare_labels_and_impossible_requests():
    samples = [sample(str(i), labels=("rare" if i == 0 else "common",)) for i in range(6)]
    with pytest.warns(UserWarning) as captured:
        folds = grouped_folds(samples, 3)
    assert any("Missing group" in str(w.message) for w in captured)
    assert any("rare" in str(w.message) for w in captured)
    assert all(f.val_indices for f in folds)
    with pytest.raises(ValueError, match="independent groups"):
        grouped_folds([replace(s, group_id="same") for s in samples], 3)
    samples[0].group_id = samples[1].group_id = "known"
    with pytest.warns(UserWarning):
        folds = grouped_folds(samples, 3)
    assert all((0 in f.val_indices) == (1 in f.val_indices) for f in folds)


def evaluation(truth, pred, **kwargs):
    defaults = dict(matcher=placeholder_greedy_iou, localization=placeholder_detection_f1,
                    text=placeholder_exact_text, combine=weighted_total(1, 1), aggregate=placeholder_macro_mean,
                    scoring_name="placeholder_demo", is_placeholder=True)
    return evaluate(truth, pred, **(defaults | kwargs))


def test_injected_metrics_id_alignment_and_details():
    a, b = sample("a"), sample("b", labels=())
    result = evaluation([a, b], [b, a])
    assert result["is_placeholder"] and result["overall"]["localization"] == 1
    assert result["overall"]["text"] == .5
    assert len(result["classes"]) == 2 and result["classes"][0]["matched_count"] == 1
    custom = evaluation([a], [a], localization=lambda g, p, m: 10, text=lambda g, p, m: 2,
                        combine=lambda l, t: l-t)
    assert custom["overall"]["total"] == 8
    with pytest.raises(ValueError, match="ID mismatch"):
        evaluation([a, b], [a])
    with pytest.raises(ValueError, match="one-to-one"):
        evaluation([a], [a], matcher=lambda g, p: [Match(0, 0), Match(0, 1)])
    with pytest.raises(ValueError, match="nonfinite"):
        evaluation([a], [a], text=lambda *args: float("nan"))


def test_cross_class_projection_and_unmatched_instances():
    gt = sample("x", labels=("a",))
    pred = sample("x", labels=("b",))
    result = evaluation([gt], [pred], matcher=partial(placeholder_greedy_iou, class_aware=False))
    assert len(result["samples"][0]["cross_label_matches"]) == 1
    assert all(r["matched_count"] == 0 for r in result["classes"])
    disjoint = replace(pred, instances=[Instance(box(8, 8, 10, 10), "a")])
    row = evaluation([gt], [disjoint])["samples"][0]
    assert row["unmatched_gt"] == [0] and row["unmatched_pred"] == [0]
