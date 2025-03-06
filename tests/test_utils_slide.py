"""Test module for openslide utils."""

import numpy as np

from .utils import read_test_slide


def test_slide_shape():
    # slide 1 has shape (5, 10) (width < height)
    slide = read_test_slide(1)
    assert slide.level_dimensions[0] == (5, 10)


def test_read_top_left_region():
    # slide 1 has shape (5, 10) (width < height)
    # first row (on R channel):
    # 1 1 0 0 0
    # all other rows are zero
    slide = read_test_slide(1)
    top_left_region = np.asarray(slide.read_region((1, 0), 0, (2, 5)).convert("RGB"))
    assert top_left_region.shape == (5, 2, 3)
    assert np.all(top_left_region[1:, :, 0] == 0)
    assert np.all(top_left_region[0, :, 0] == [1, 0])
