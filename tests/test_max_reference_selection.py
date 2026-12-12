import itertools
import numpy as np
import pytest
from aicup_solar.reason_proxy import ReasonMatrix


def matrix():
    return ReasonMatrix(list("abcd"), np.array([
        [1, .95, .6, .1], [.95, 1, .6, .1], [.6, .6, 1, .7], [.1, .1, .7, 1]]))


def test_pairwise_medoid_is_not_max_over_other_references():
    m = matrix()
    assert m.medoid(list("abcd")) == "c"
    assert m.max_reference_medoid(list("dcba")) == "a"
    texts, utilities = m.max_reference_utilities(list("abcd"))
    np.testing.assert_allclose(utilities, [.95, .95, .7, .7])
    assert texts == list("abcd")


@pytest.mark.parametrize("count", [1, 2, 4])
def test_exact_expected_max_matches_exhaustive_reference_sampling(count):
    m = matrix(); population = list("aabcd")
    texts, utilities = m.max_reference_utilities(population, count)
    for text, actual in zip(texts, utilities):
        others = [t for t in population if t != text]
        expected = np.mean([m.single(text, refs) for refs in itertools.product(others, repeat=count)])
        assert actual == pytest.approx(expected)


def test_duplicate_candidate_cannot_match_itself():
    m = matrix()
    _, a = m.max_reference_utilities(list("abcd"), 2)
    _, b = m.max_reference_utilities(list("a" * 100 + "bcd"), 2)
    assert a[0] == b[0]  # all copies of candidate a were excluded
    assert m.max_reference_medoid(["a", "a"]) == "a"
    with pytest.raises(ValueError): m.max_reference_medoid([])
    for count in [0, -1, True, 1.5]:
        with pytest.raises(ValueError): m.max_reference_medoid(["a", "b"], count)


def test_equal_optima_keep_the_existing_pairwise_representative():
    m = ReasonMatrix(list("abc"), [[1, .9, .2], [.9, 1, .9], [.2, .9, 1]])
    assert m.medoid(list("abc")) == "b"
    assert m.max_reference_medoid(list("abc")) == "b"


def test_pipeline_representatives_use_the_new_objective():
    from test_wp8_audit import script
    from aicup_solar.schema import Sample, Instance
    from shapely.geometry import box
    sample = Sample("synthetic", {"image": np.zeros((8, 12, 3), np.uint8)}, (8, 12),
                    [Instance(box(1, 1, 4, 4), "crack", text) for text in "abcd"], synthetic=True)
    selected, references = script("pipeline").representative_sentences(matrix(), [sample])
    assert selected[("crack", "conductive")] == "a"
    assert references[("crack", "conductive")] == list("abcd")
