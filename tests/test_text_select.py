import numpy as np
import pytest

from aicup_solar.text_select import select_medoid, bert_f1


def overlap(candidates, references):
    return [len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
            for a, b in zip(candidates, references)]


def test_medoid_and_complete_matrix():
    result = select_medoid(["a", "ab", "b"], overlap)
    assert result.sentence == "ab" and result.index == 1
    np.testing.assert_allclose(result.scores, [[1, .5, 0], [.5, 1, .5], [0, .5, 1]])
    np.testing.assert_allclose(result.means, [.25, .5, .25])


def test_direction_and_diagonal_exclusion():
    result = select_medoid(["a", "b"], lambda c, r: [100, .1, .9, 0])
    assert result.index == 1
    np.testing.assert_allclose(result.means, [.1, .9])


def test_singleton_duplicates_empty_and_ties():
    assert select_medoid(["a"], overlap).sentence == "a"
    assert select_medoid(["", "a", "a"], overlap).index == 1
    assert select_medoid([""], overlap).scores.shape == (1, 1)
    assert select_medoid(["a", "a"], overlap).index == 0
    for sentences in ([], [1]):
        with pytest.raises(ValueError):
            select_medoid(sentences, overlap)
    with pytest.raises(ValueError):
        select_medoid(["a"])
    with pytest.raises(ValueError):
        select_medoid(["a"], lambda c, r: [np.nan])
    np.testing.assert_array_equal(bert_f1(["", ""], ["", "a"], lang="en"), [1, 0])


@pytest.mark.slow
def test_real_bert_score():
    result = select_medoid(["a solar panel", "a panel", "a solar panel"],
                           model_type="distilbert-base-uncased", num_layers=5,
                           lang="en", rescale_with_baseline=False, device="cpu")
    assert result.index in (0, 2) and np.isfinite(result.scores).all()
