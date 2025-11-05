"""Utility functions for test modules."""

from pathlib import Path

import numpy as np
from openslide import OpenSlide, open_slide

TEST_IMAGES_DIR = Path(__file__).parent / "contours"


def read_test_slide(image_number: int) -> OpenSlide:
    return open_slide(TEST_IMAGES_DIR / f"test{image_number}.tiff")


def get_random_contour(num_points: int, min_values: tuple[int, int], max_values: tuple[int, int]):
    np.random.seed(0)
    true_mins = []
    true_maxs = []
    contour = []
    for mi, ma in zip(min_values, max_values):
        points = np.random.rand(num_points)
        points *= ma - mi
        points += mi
        assert np.allclose(points.min(), mi, atol=1)
        assert np.allclose(points.max(), ma, atol=1)
        true_mins.append(points.min())
        true_maxs.append(points.max())
        contour.append(points)
    return np.asarray(contour).T, true_mins, true_maxs
