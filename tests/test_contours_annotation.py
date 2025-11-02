"""Test module for annotation abstractions."""

import numpy as np
import pytest
import shapely

from vetr_ai.contours import Segmentation


@pytest.mark.parametrize("ndim", [1, 3])
def test_segmentation_from_wrong_dimensional_array(ndim):
    """One/Three-dimensional arrays are not supported."""
    np.random.seed(0)
    array_shape = [10] * ndim
    segmentation_array = np.random.random(array_shape)
    with pytest.raises(ValueError):
        _ = Segmentation.from_array(segmentation_array)


@pytest.mark.parametrize("size", [1, 3])
def test_segmentation_from_x_array(size):
    """The second dimension must me equal to 2."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, size))
    with pytest.raises(ValueError):
        _ = Segmentation.from_array(segmentation_array)


def test_segmentation_array():
    """Valid array of shape (num_vertices, 2) converted into a `np.array`."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, 2))
    segmentation = Segmentation.from_array(segmentation_array)
    np.allclose(segmentation.array[:, 0], segmentation.array[:, -1])
    np.allclose(segmentation.array[:-1], segmentation_array)


def test_segmentation_polygon():
    """Valid array of shape (num_vertices, 2) converted into a `shapely.Polygon`."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, 2))
    segmentation = Segmentation.from_array(segmentation_array)
    for i in range(2):
        np.allclose(segmentation.polygon.exterior.xy[i][0], segmentation.polygon.exterior.xy[i][-1])
        np.allclose(segmentation.polygon.exterior.xy[i][:-1], segmentation_array[:, i])


def test_segmentation_concatenate():
    """Concatenate two segmentations."""
    np.random.seed(0)
    first_segmentation_array = np.random.random((10, 2))
    second_segmentation_array = np.random.random((10, 2)) + 5
    first_segmentation = Segmentation.from_array(first_segmentation_array)
    second_segmentation = Segmentation.from_array(second_segmentation_array)
    concatenated_segmentation = first_segmentation.concatenate(second_segmentation)
    for point in concatenated_segmentation.array:
        assert bool(point in first_segmentation_array) != bool(
            point in second_segmentation_array
        ), "Each point the the concatenated contour must belong to (only) one of the two original contours."
    np.testing.assert_allclose(
        first_segmentation.polygon.area + second_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )


def test_segmentation_concatenate_empty():
    """Concatenate an empty segmentation with one segmentation."""
    np.random.seed(0)
    second_segmentation_array = np.random.random((10, 2))
    first_segmentation = Segmentation(shapely.Polygon())
    second_segmentation = Segmentation.from_array(second_segmentation_array)
    concatenated_segmentation = first_segmentation.concatenate(second_segmentation)
    for point in concatenated_segmentation.array:
        assert bool(
            point in second_segmentation_array
        ), "Each point the the concatenated contour must belong to (only) one of the two original contours."
    np.testing.assert_allclose(
        first_segmentation.polygon.area + second_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )
    concatenated_segmentation = second_segmentation.concatenate(first_segmentation)
    for point in concatenated_segmentation.array:
        assert bool(
            point in second_segmentation_array
        ), "Each point the the concatenated contour must belong to (only) one of the two original contours."
    np.testing.assert_allclose(
        first_segmentation.polygon.area + second_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )


def test_segmentation_concatenate_two_empty():
    """Concatenate two empty segmentations."""
    first_segmentation = Segmentation(shapely.Polygon())
    second_segmentation = Segmentation(shapely.Polygon())
    concatenated_segmentation = first_segmentation.concatenate(second_segmentation)
    np.testing.assert_allclose(
        first_segmentation.polygon.area + second_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )
    assert concatenated_segmentation.polygon.is_empty


@pytest.mark.parametrize("xoff", np.linspace(-10, 10, 5))
@pytest.mark.parametrize("yoff", np.linspace(-10, 10, 5))
def test_segmentation_translate(xoff, yoff):
    """Translate a segmentation."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, 2))
    original_segmentation = Segmentation.from_array(segmentation_array)
    translated_segmentation = original_segmentation.translate(xoff=xoff, yoff=yoff)
    np.testing.assert_allclose(
        translated_segmentation.array, original_segmentation.array + (xoff, yoff)
    )
