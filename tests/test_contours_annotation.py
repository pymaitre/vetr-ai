"""Test module for annotation abstractions."""

import numpy as np
import pytest
import shapely

from vetr_ai.contours import Segmentation


@pytest.fixture
def original_segmentation() -> Segmentation:
    """Random segmentation used in tests."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, 2))
    return Segmentation.from_array(segmentation_array, class_id=0)


@pytest.mark.parametrize("ndim", [1, 3])
def test_segmentation_from_wrong_dimensional_array(ndim):
    """One/Three-dimensional arrays are not supported."""
    np.random.seed(0)
    array_shape = [10] * ndim
    segmentation_array = np.random.random(array_shape)
    with pytest.raises(ValueError):
        _ = Segmentation.from_array(segmentation_array, class_id=0)


@pytest.mark.parametrize("size", [1, 3])
def test_segmentation_from_x_array(size):
    """The second dimension must me equal to 2."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, size))
    with pytest.raises(ValueError):
        _ = Segmentation.from_array(segmentation_array, class_id=0)


def test_segmentation_array():
    """Valid array of shape (num_vertices, 2) converted into a `np.array`."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, 2))
    segmentation = Segmentation.from_array(segmentation_array, class_id=0)
    np.allclose(segmentation.array[:, 0], segmentation.array[:, -1])
    np.allclose(segmentation.array[:-1], segmentation_array)


def test_segmentation_polygon():
    """Valid array of shape (num_vertices, 2) converted into a `shapely.Polygon`."""
    np.random.seed(0)
    segmentation_array = np.random.random((10, 2))
    segmentation = Segmentation.from_array(segmentation_array, class_id=0)
    for i in range(2):
        np.allclose(segmentation.polygon.exterior.xy[i][0], segmentation.polygon.exterior.xy[i][-1])
        np.allclose(segmentation.polygon.exterior.xy[i][:-1], segmentation_array[:, i])


def test_segmentation_concatenate(original_segmentation: Segmentation):
    """Concatenate two segmentations."""
    np.random.seed(0)
    second_segmentation_array = np.random.random((10, 2)) + 5
    second_segmentation = Segmentation.from_array(second_segmentation_array, class_id=0)
    concatenated_segmentation = original_segmentation.concatenate(second_segmentation)
    for point in concatenated_segmentation.array:
        assert bool(point in original_segmentation.array) != bool(
            point in second_segmentation_array
        ), "Each point the the concatenated contour must belong to (only) one of the two original contours."
    np.testing.assert_allclose(
        original_segmentation.polygon.area + second_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )


def test_segmentation_concatenate_empty(original_segmentation: Segmentation):
    """Concatenate an empty segmentation with one segmentation."""
    np.random.seed(0)
    second_segmentation_array = np.random.random((10, 2))
    first_segmentation = Segmentation(shapely.Polygon(), class_id=0)
    concatenated_segmentation = first_segmentation.concatenate(original_segmentation)
    for point in concatenated_segmentation.array:
        assert bool(
            point in second_segmentation_array
        ), "Each point the the concatenated contour must belong to (only) one of the two original contours."
    np.testing.assert_allclose(
        first_segmentation.polygon.area + original_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )
    concatenated_segmentation = original_segmentation.concatenate(first_segmentation)
    for point in concatenated_segmentation.array:
        assert bool(
            point in second_segmentation_array
        ), "Each point the the concatenated contour must belong to (only) one of the two original contours."
    np.testing.assert_allclose(
        first_segmentation.polygon.area + original_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )


def test_segmentation_concatenate_two_empty():
    """Concatenate two empty segmentations."""
    first_segmentation = Segmentation(shapely.Polygon(), class_id=0)
    second_segmentation = Segmentation(shapely.Polygon(), class_id=0)
    concatenated_segmentation = first_segmentation.concatenate(second_segmentation)
    np.testing.assert_allclose(
        first_segmentation.polygon.area + second_segmentation.polygon.area,
        concatenated_segmentation.polygon.area,
    )
    assert concatenated_segmentation.is_empty
    assert concatenated_segmentation.polygon.is_empty


def test_segmentation_concatenate_two_different_classes():
    """Cannot concatenate two segmentations with different class ids."""
    first_segmentation = Segmentation(shapely.Polygon(), class_id=0)
    second_segmentation = Segmentation(shapely.Polygon(), class_id=1)
    with pytest.raises(ValueError):
        first_segmentation.concatenate(second_segmentation)


@pytest.mark.parametrize("xoff", np.linspace(-10, 10, 5))
@pytest.mark.parametrize("yoff", np.linspace(-10, 10, 5))
def test_segmentation_translate(original_segmentation: Segmentation, xoff, yoff):
    """Translate a segmentation."""
    translated_segmentation = original_segmentation.translate(xoff=xoff, yoff=yoff)
    np.testing.assert_allclose(
        translated_segmentation.array, original_segmentation.array + (xoff, yoff)
    )


def test_segmentation_is_copied_from_polygon(original_segmentation: Segmentation):
    """A new segmentation should be a copy."""
    new_segmentation = Segmentation(original_segmentation.polygon, class_id=0)
    assert not original_segmentation.is_empty
    assert not new_segmentation.is_empty
    new_segmentation.polygon = shapely.Polygon()
    assert not original_segmentation.is_empty
    assert new_segmentation.is_empty


def test_segmentation_is_copied_from_array(original_segmentation: Segmentation):
    """A new segmentation should be a copy."""
    new_segmentation = Segmentation.from_array(original_segmentation.array, class_id=0)
    assert not original_segmentation.is_empty
    assert not new_segmentation.is_empty
    new_segmentation.polygon = shapely.Polygon()
    assert not original_segmentation.is_empty
    assert new_segmentation.is_empty


def test_segmentation_is_copied_from_concatenate(original_segmentation: Segmentation):
    """A new segmentation should be a copy."""
    new_segmentation = Segmentation(shapely.Polygon(), class_id=0).concatenate(
        original_segmentation
    )
    assert not original_segmentation.is_empty
    assert not new_segmentation.is_empty
    new_segmentation.polygon = shapely.Polygon()
    assert not original_segmentation.is_empty
    assert new_segmentation.is_empty

    new_segmentation = original_segmentation.concatenate(
        Segmentation(shapely.Polygon(), class_id=0)
    )
    assert not original_segmentation.is_empty
    assert not new_segmentation.is_empty
    new_segmentation.polygon = shapely.Polygon()
    assert not original_segmentation.is_empty
    assert new_segmentation.is_empty

    new_segmentation = original_segmentation.concatenate(original_segmentation)
    assert not original_segmentation.is_empty
    assert not new_segmentation.is_empty
    new_segmentation.polygon = shapely.Polygon()
    assert not original_segmentation.is_empty
    assert new_segmentation.is_empty


def test_segmentation_is_copied_from_translate(original_segmentation: Segmentation):
    """A new segmentation should be a copy."""
    new_segmentation = original_segmentation.translate(1.5, 2)
    assert not original_segmentation.is_empty
    assert not new_segmentation.is_empty
    new_segmentation.polygon = shapely.Polygon()
    assert not original_segmentation.is_empty
    assert new_segmentation.is_empty
