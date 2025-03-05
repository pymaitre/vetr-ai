"""Test module for mask conversion into contours."""

import numpy as np

from tiling_python.contours.conversion import (
    get_contours_from_multipolygon,
    get_multipolygon_from_mask_slide,
)

from .utils import read_test_slide


def test_multipolygon():
    slide = read_test_slide(1)
    contours = get_contours_from_multipolygon(get_multipolygon_from_mask_slide(slide))
    assert len(contours) == 1
    np.testing.assert_array_equal(
        contours[0],
        np.array(
            [
                [0.5, 0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0.5],
                [1, 0, -0.5, 0, 1, 1.5, 1, 1, 1],
            ],
        ),
    )
