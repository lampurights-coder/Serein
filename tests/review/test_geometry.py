from itertools import product

import pytest

from serein.matching.geometry import Transform, clip_box


@pytest.mark.parametrize("exif,angle", product(range(1, 9), (0, 90, 180, 270)))
def test_all_orientations(exif, angle):
    transform = Transform((321, 765), (109, 234), exif, angle)
    box = (20, 22, 15, 24)
    crop = transform.box(box, origin=(3, 7))
    assert transform.box(crop, inverse=True, origin=(3, 7)) == pytest.approx(box)
    assert sorted(round(x) for x, _ in [transform.forward(a, b) for a,b in
                  ((0,0),(321,0),(0,765),(321,765))]) == [0,0,109,109]


def test_clip():
    assert clip_box((-1, 5, 10, 10), (20, 10)) == (0, 5, 9, 5)
