"""Test module for mask conversion into contours."""

import numpy as np
import pytest
import shapely

from vetr_ai import get_mask_array_from_slide_region
from vetr_ai.contours import (
    get_connected_segmentation_from_mask,
    get_contours_from_multipolygon,
    get_multipolygon_from_contours,
    get_multipolygon_from_mask_array,
    get_multipolygon_from_mask_slide,
)
from vetr_ai.contours.conversion import get_segmentations_from_mask

from .utils import read_test_slide


def get_polygon_around_point(x: int, y: int) -> shapely.Polygon:
    """Generate a `shapely.Polygon` around a single pixel."""
    return shapely.Polygon(
        [
            [x - 0.5, y],
            [x, y + 0.5],
            [x + 0.5, y],
            [x, y - 0.5],
        ],
    )


def test_get_connected_segmentation_from_mask_top_left():
    region_contour = np.array(
        [
            [1, 0, -0.5, 0, 1, 1.5, 1, 1, 1],
            [0.5, 0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0.5],
        ],
    ).T
    mask = np.zeros((10, 5), dtype=np.uint8)
    mask[:1, :2] = 1
    contours = get_connected_segmentation_from_mask(mask, class_id=0)
    assert shapely.equals(contours.polygon, shapely.Polygon(region_contour))


def test_get_connected_segmentation_from_mask_bottom_left():
    region_contour = np.array(
        [
            [1, 0, -0.5, 0, 1, 1.5, 1, 1, 1],
            [0.5, 0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0.5],
        ],
    ).T
    region_contour[:, 1] += 9
    mask = np.zeros((10, 5), dtype=np.uint8)
    mask[-1:, :2] = 1
    contours = get_connected_segmentation_from_mask(mask, class_id=0)
    assert shapely.equals(contours.polygon, shapely.Polygon(region_contour))


def test_get_connected_segmentation_from_mask_top_left_threshold():
    area_threshold = 2
    region_contour = np.array(
        [
            [1, 0, -0.5, 0, 1, 1.5, 1, 1, 1],
            [0.5, 0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0.5],
        ],
    ).T
    mask = np.zeros((10, 5), dtype=np.uint8)
    mask[:1, :2] = 1  # shapely area is 1.5
    contours = get_connected_segmentation_from_mask(mask, class_id=0, area_threshold=area_threshold)
    assert not shapely.equals(contours.polygon, shapely.Polygon(region_contour))


@pytest.mark.parametrize("test_image_number", range(3))
def test_multipolygon_whole_image(test_image_number):
    slide = read_test_slide(test_image_number)
    region_contour = get_connected_segmentation_from_mask(
        get_mask_array_from_slide_region(slide, (0, 0, *slide.level_dimensions[0])), class_id=0
    ).array
    contours = get_contours_from_multipolygon(get_multipolygon_from_mask_slide(slide, class_id=0))
    assert len(contours) == 1
    np.testing.assert_array_equal(
        contours[0],
        region_contour,
    )


@pytest.mark.parametrize("tile_size", [3, 5])
@pytest.mark.parametrize("test_image_number", range(5))
def test_multipolygon_tiled_slide(test_image_number, tile_size):
    contours_number = 1
    if test_image_number in [3, 4]:
        contours_number = 2
    slide = read_test_slide(test_image_number)
    reference_contour = get_multipolygon_from_mask_slide(slide, class_id=0)
    multipoly = get_multipolygon_from_mask_slide(slide, class_id=0, tile_size=tile_size)
    contours = get_contours_from_multipolygon(multipoly)
    assert len(contours) == contours_number
    assert shapely.equals(reference_contour, multipoly)
    assert multipoly.is_valid


@pytest.mark.parametrize("tile_size", [3, 5])
@pytest.mark.parametrize("test_image_number", range(5))
def test_multipolygon_tiled_array(test_image_number, tile_size):
    contours_number = 1
    if test_image_number in [3, 4]:
        contours_number = 2
    slide = read_test_slide(test_image_number)
    mask = get_mask_array_from_slide_region(slide, region=(0, 0, *slide.level_dimensions[0]))
    reference_contour = get_multipolygon_from_mask_slide(slide, class_id=0)
    multipoly = get_multipolygon_from_mask_array(mask, class_id=0, tile_size=tile_size)
    contours = get_contours_from_multipolygon(multipoly)
    assert len(contours) == contours_number
    assert shapely.equals(reference_contour, multipoly)
    assert multipoly.is_valid


@pytest.mark.parametrize("tile_size", [3, 5])
@pytest.mark.parametrize("test_image_number", [1, 2])
def test_multipolygon_tiled_nonzero_origin(test_image_number, tile_size):
    slide = read_test_slide(test_image_number)

    reference_mask = get_mask_array_from_slide_region(slide, (0, 0, *slide.level_dimensions[0]))[
        2:, 3:
    ]
    reference_mask = (reference_mask >= 1).astype(np.uint8)
    reference_contours = [get_connected_segmentation_from_mask(reference_mask, class_id=0).array]
    reference_contour_union = get_multipolygon_from_contours(reference_contours)

    multipoly = get_multipolygon_from_mask_slide(
        slide, class_id=0, tile_size=tile_size, origin=(3, 2)
    )
    contours = get_contours_from_multipolygon(multipoly)
    assert len(contours) == 1
    assert shapely.equals(reference_contour_union, multipoly)
    assert multipoly.is_valid


@pytest.mark.parametrize("point", [(0, 0), (3, 4)])
@pytest.mark.parametrize("array_shape", [(10, 10), (10, 8)])
@pytest.mark.parametrize("top_left_padding", range(1, 3))
@pytest.mark.parametrize("bottom_right_padding", range(3))
def test_get_segmentations_from_mask_single_pixel(
    point, array_shape, top_left_padding, bottom_right_padding
):
    x, y = point
    array = np.zeros(array_shape)
    array[y, x] = 1
    contour = get_segmentations_from_mask(
        array,
        class_id=0,
        top_left_padding=top_left_padding,
        bottom_right_padding=bottom_right_padding,
    )[0]
    generated_contour = contour.polygon
    true_contour = get_polygon_around_point(x, y)
    assert shapely.equals(generated_contour, true_contour)


@pytest.mark.parametrize("array_shape", [(10, 10), (10, 8)])
@pytest.mark.parametrize("top_left_padding", range(3))
@pytest.mark.parametrize("bottom_right_padding", range(1, 3))
def test_get_segmentations_from_mask_bottom_right(
    array_shape, top_left_padding, bottom_right_padding
):
    array = np.zeros(array_shape)
    array[-1, -1] = 1
    array[-1, -2] = 1
    array[-2, -1] = 1
    array[-2, -2] = 1
    contour = get_segmentations_from_mask(
        array,
        class_id=0,
        top_left_padding=top_left_padding,
        bottom_right_padding=bottom_right_padding,
    )[0]
    generated_contour = contour.polygon
    h, w = array_shape
    true_contour = shapely.Polygon(
        [
            [w - 2.5, h - 1],
            [w - 2.5, h - 2],
            [w - 2, h - 2.5],
            [w - 1, h - 2.5],
            [w - 0.5, h - 2],
            [w - 0.5, h - 1],
            [w - 1, h - 0.5],
            [w - 2, h - 0.5],
        ],
    )
    assert shapely.equals(generated_contour, true_contour)


@pytest.mark.parametrize("array_shape", [(10, 10), (10, 8)])
@pytest.mark.parametrize("top_left_padding", range(1, 3))
@pytest.mark.parametrize("bottom_right_padding", range(1, 3))
def test_get_segmentations_from_mask_top_right(array_shape, top_left_padding, bottom_right_padding):
    array = np.zeros(array_shape)
    array[0, -1] = 1
    array[0, -2] = 1
    contour = get_segmentations_from_mask(
        array,
        class_id=0,
        top_left_padding=top_left_padding,
        bottom_right_padding=bottom_right_padding,
    )[0]
    generated_contour = contour.polygon
    _, w = array_shape
    true_contour = shapely.Polygon(
        [
            [w - 1, 0.5],
            [w - 2, 0.5],
            [w - 2.5, 0],
            [w - 2, -0.5],
            [w - 1, -0.5],
            [w - 0.5, 0],
        ],
    )
    assert shapely.equals(generated_contour, true_contour)


def test_get_segmentations_from_mask_empty():
    """Test that an empty mask returns an empty list of contours."""
    array = np.zeros((10, 10))
    contours = get_segmentations_from_mask(array, class_id=0)
    assert contours == []


def test_get_segmentations_from_mask_with_hole():
    """Test that the area of a region with a hole is correct."""
    array = np.zeros((10, 10))
    width = 3
    height = 3
    left_x = 1
    top_y = 2
    array[left_x : left_x + width, top_y : top_y + height] = 1
    array[2, 3] = 0
    exterior, interior = get_segmentations_from_mask(array, class_id=0)
    concatenated_contour = exterior.concatenate(interior)
    assert exterior.polygon.area == width * height - 0.5
    assert interior.polygon.area == 0.5
    assert concatenated_contour.polygon.area == exterior.polygon.area - interior.polygon.area


def test_get_segmentations_from_mask_with_two_holes():
    """Test that the area of a region with two holes is correct."""
    array = np.zeros((10, 10))
    width = 5
    height = 5
    left_x = 1
    top_y = 2
    array[left_x : left_x + width, top_y : top_y + height] = 1
    array[2, 3] = 0
    array[4, 5] = 0
    segms = get_segmentations_from_mask(array, class_id=0)
    exterior = segms[0]
    interiors = segms[1:]
    concatenated_contour = exterior
    for hole in interiors:
        concatenated_contour = concatenated_contour.concatenate(hole)
    assert exterior.polygon.area == width * height - 0.5
    for hole in interiors:
        assert hole.polygon.area == 0.5
    assert concatenated_contour.polygon.area == exterior.polygon.area - 1


def test_get_segmentations_from_mask_with_peak_in_hole():
    """Test that the area of a region with an peak inside a hole is correct."""
    array = np.zeros((10, 10))
    width = 5
    height = 5
    left_x = 1
    top_y = 2
    array[left_x : left_x + width, top_y : top_y + height] = 1
    array[left_x + 1 : left_x + width - 1, top_y + 1 : top_y + height - 1] = 0
    array[3, 4] = 1
    exterior, hole, inner_segm = get_segmentations_from_mask(array, class_id=0)
    concatenated_contour = exterior.concatenate(hole).concatenate(inner_segm)
    assert exterior.polygon.area == width * height - 0.5
    assert hole.polygon.area == (width - 2) * (height - 2) - 0.5
    assert inner_segm.polygon.area == 0.5
    assert (
        concatenated_contour.polygon.area
        == exterior.polygon.area - hole.polygon.area + inner_segm.polygon.area
    )
