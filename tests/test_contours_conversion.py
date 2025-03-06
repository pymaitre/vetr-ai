"""Test module for mask conversion into contours."""

import numpy as np
import pytest

import shapely

from tiling_python.contours.conversion import (
    get_contours_from_mask,
    get_contours_from_multipolygon,
    get_multipolygon_from_mask_slide,
)
from tiling_python.utils import get_array_from_slide_region

from .utils import read_test_slide


def test_get_contours_from_mask_top_left():
    region_contour = np.array(
        [
            [0.5, 0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0.5],
            [1, 0, -0.5, 0, 1, 1.5, 1, 1, 1],
        ],
    ).T
    mask = np.zeros((10, 5), dtype=np.uint8)
    mask[:1, :2] = 1
    contours = get_contours_from_mask(mask)
    assert len(contours) == 1
    np.testing.assert_array_equal(contours[0], region_contour)


def test_get_contours_from_mask_bottom_left():
    region_contour = np.array(
        [
            [0.5, 0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0.5],
            [1, 0, -0.5, 0, 1, 1.5, 1, 1, 1],
        ],
    ).T
    region_contour[:, 0] += 9
    mask = np.zeros((10, 5), dtype=np.uint8)
    mask[-1:, :2] = 1
    contours = get_contours_from_mask(mask)
    assert len(contours) == 1
    np.testing.assert_array_equal(contours[0], region_contour)


@pytest.mark.parametrize("test_image_number", [1, 2])
def test_multipolygon_whole_image(test_image_number):
    slide = read_test_slide(test_image_number)
    region_contour = get_contours_from_mask(
        get_array_from_slide_region(slide, (0, 0, *slide.level_dimensions[0]))[:, :, 0]
    )[0]
    contours = get_contours_from_multipolygon(get_multipolygon_from_mask_slide(slide))
    print(contours)
    assert len(contours) == 1
    np.testing.assert_array_equal(
        contours[0],
        region_contour,
    )


@pytest.mark.parametrize("tile_size", [3, 5])
@pytest.mark.parametrize("test_image_number", [1, 2])
def test_multipolygon_tiled(test_image_number, tile_size):
    slide = read_test_slide(test_image_number)
    reference_contour = get_multipolygon_from_mask_slide(slide)
    contours = get_contours_from_multipolygon(
        get_multipolygon_from_mask_slide(slide, tile_size=tile_size)
    )
    assert len(contours) == 1
    assert shapely.equals(
        reference_contour, get_multipolygon_from_mask_slide(slide, tile_size=tile_size)
    )
