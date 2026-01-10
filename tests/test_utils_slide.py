"""Test module for openslide utils."""

import numpy as np
import pytest
from openslide import OpenSlide, open_slide
from PIL import Image

from vetr_ai import get_array_from_slide_region

from .utils import read_test_slide


@pytest.fixture
def slide() -> OpenSlide:
    """
    Slide used for tests in this module.

    The slide has shape (20, 40) (width < height)
    First four rows (on R channel):
    1 1 1 1 1 1 1 1 0 0 0 0 ...
    all other rows are zero.
    """
    return read_test_slide(0)


@pytest.fixture
def mock_rgba_array():
    """Fully white/empty array."""
    image_array = np.zeros((10, 20, 4), dtype=np.uint8)
    image_array[:2, :2, 3] = 1
    image_array[:2, :2, :3] = 255
    return image_array


def test_slide_shape(slide: OpenSlide):
    """slide 1 has shape (20, 40) (width < height)."""
    assert slide.level_dimensions[0] == (20, 40)


def test_read_top_left_region(slide: OpenSlide):
    """Check values in the top left region.

    first four rows (on R channel):
    1 1 1 1 1 1 1 1 0 0 0 0 ...
    all other rows are zero/
    """
    reference_top_left_region = np.asarray(slide.read_region((1, 0), 0, (8, 20)).convert("RGB"))
    top_left_region = get_array_from_slide_region(slide, (1, 0, 8, 20))
    assert top_left_region.shape == (20, 8, 3)
    assert np.all(top_left_region[4:, :, 0] == 0)
    assert np.all(top_left_region[:4, 7:, 0] == np.zeros((4, 1)))
    assert np.all(top_left_region[:4, :7, 0] == np.ones((4, 7)))
    assert np.all(reference_top_left_region == top_left_region)


def test_read_top_left_region_rescaled(slide: OpenSlide):
    top_left_region = get_array_from_slide_region(slide, (1, 0, 8, 20), out_size=(4, 10))
    assert top_left_region.shape == (10, 4, 3)
    assert np.all(top_left_region[2:, :, 0] == 0)
    assert np.all(top_left_region[:2, 4:, 0] == np.zeros((2, 1)))
    assert np.all(top_left_region[:2, :4, 0] == np.ones((2, 4)))


@pytest.mark.parametrize("resize", [True, False])
def test_read_rgba_image_to_rgb(resize, mock_rgba_array, tmp_path):
    """Read RGBA tiff image and check if it is correctly converted to RGB."""
    tiff_path = tmp_path / "rgba.tiff"
    Image.fromarray(mock_rgba_array).save(tiff_path)  # fully white/empty image
    slide = open_slide(tiff_path)
    arr_size = (10, 20)
    if resize:
        out_size = (5, 10)
        rgb_array = get_array_from_slide_region(
            slide, (0, 0, *arr_size[::-1]), color_mode="RGB", out_size=out_size[::-1]
        )
        arr_size = out_size
    else:
        rgb_array = get_array_from_slide_region(slide, (0, 0, *arr_size[::-1]), color_mode="RGB")
    assert rgb_array.shape == (*arr_size, 3)
    np.testing.assert_equal(rgb_array, np.ones_like(rgb_array) * 255)


@pytest.mark.parametrize("resize", [True, False])
def test_read_rgba_image_to_rgba(resize, mock_rgba_array, tmp_path):
    """Read RGBA tiff image and check if it is correctly converted to RGBA."""
    tiff_path = tmp_path / "rgba.tiff"
    Image.fromarray(mock_rgba_array).save(tiff_path)  # fully white/empty image
    slide = open_slide(tiff_path)
    arr_size = (10, 20)
    expected_array = mock_rgba_array
    if resize:
        out_size = (5, 10)
        rgba_array = get_array_from_slide_region(
            slide, (0, 0, *arr_size[::-1]), color_mode="RGBA", out_size=out_size[::-1]
        )
        arr_size = out_size
        expected_array = expected_array[::2, ::2]
    else:
        rgba_array = get_array_from_slide_region(slide, (0, 0, *arr_size[::-1]), color_mode="RGBA")
    assert rgba_array.shape == (*arr_size, 4)
    np.testing.assert_equal(rgba_array, expected_array)


def test_read_rgba_image_to_other(mock_rgba_array, tmp_path):
    """Read RGBA tiff image and check if it is correctly converted to other.

    Other color spaces are currently unsupported.
    """
    tiff_path = tmp_path / "rgba.tiff"
    Image.fromarray(mock_rgba_array).save(tiff_path)  # fully white/empty image
    slide = open_slide(tiff_path)
    with pytest.raises(ValueError):
        _ = get_array_from_slide_region(slide, (0, 0, 20, 10), color_mode="L")
