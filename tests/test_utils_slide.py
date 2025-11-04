"""Test module for openslide utils."""

import numpy as np
import pytest
from openslide import OpenSlide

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
