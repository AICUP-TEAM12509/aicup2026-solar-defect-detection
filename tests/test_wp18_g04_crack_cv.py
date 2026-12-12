import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wp18_g04_crack_cv as w  # noqa: E402


def rows_groups():
    rows = np.array([[i // 2, i % 2, int(i in (0, 6, 12))] for i in range(24)])
    return rows, np.array(["G04"] * 18 + ["G01"] * 6)


def test_image_folds_stratify_crack_images():
    rows, groups = rows_groups()
    fold = w.image_folds(rows, groups)
    assert set(fold) == set(range(9))
    assert sorted(fold[i] for i in (0, 3, 6)) == [0, 1, 2]


def test_cluster_folds_keep_near_duplicates_together():
    rows, groups = rows_groups()
    base = np.uint64(0)
    hashes = {i: np.uint64(0xFFFF << (6 * (i // 3))) for i in range(9)}  # triplets identical, triplets far apart
    fold = w.cluster_folds(rows, groups, hashes, max_bits=8)
    for t in range(3):
        assert len({fold[3 * t + j] for j in range(3)}) == 1
    assert len(set(fold.values())) == 3


def test_best_f1():
    f1, t = w.best_f1(np.array([1, 0, 1, 0]), np.array([.9, .8, .7, .1]))
    assert f1 == pytest.approx(.8) and t == pytest.approx(.7)


def test_rank_map_keeps_values_and_follows_new_order():
    import wp18_crack_candidate as c
    old = np.array([.5, .2, .8, .05]); new = np.array([.3, .9, .1, .2])
    out = c.rank_map(new, old)
    assert sorted(out) == sorted(old)
    assert list(np.argsort(out)) == list(np.argsort(new))
    assert (out >= .1).sum() == (old >= .1).sum()


def test_sqrt_group_weights_shares():
    g = np.array(["G04"] * 9 + ["G01"] * 4 + ["G07"] * 1)
    w_ = w.sqrt_group_weights(g); share = {k: w_[g == k].sum() / w_.sum() for k in ("G04", "G01", "G07")}
    assert share["G04"] / share["G01"] == pytest.approx(3 / 2) and share["G01"] / share["G07"] == pytest.approx(2)
