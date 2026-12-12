from shapely.geometry import box

from aicup_solar.merge_split import split_merged


def grid(n, w=20, h=34):
    return [box(x * w, 0, x * w + w - 1, h) for x in range(n)]


def test_double_width_quad_is_split_into_two_modules():
    polys = grid(13) + [box(300, 0, 339, 34)]  # two 20x34 modules merged side by side
    out, src = split_merged(polys)
    assert len(out) == 15 and src[-2:] == [13, 13]
    for p in out[-2:]:
        assert abs(p.area - polys[0].area) / polys[0].area < .1


def test_normal_modules_are_untouched():
    polys = grid(14)
    out, src = split_merged(polys)
    assert src == list(range(14)) and all(a.equals(b) for a, b in zip(out, polys))


def test_frames_with_few_modules_are_untouched():
    polys = grid(6) + [box(200, 0, 239, 34)]
    assert split_merged(polys)[1] == list(range(7))
