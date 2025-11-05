"""Utility functions for test modules."""

from pathlib import Path

import numpy as np
from openslide import OpenSlide, open_slide

from vetr_ai.contours import Segmentation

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


def draw_segmentation_around_square(left_x: int, top_y: int, size: int) -> Segmentation:
    """Generate a Segmentation around a square mask."""
    right_x = left_x + size - 1
    bottom_y = top_y + size - 1
    contour = [(x, top_y - 0.5) for x in range(left_x, right_x + 1)]
    contour.extend([(right_x + 0.5, y) for y in range(top_y, bottom_y + 1)])
    contour.extend([(x, bottom_y + 0.5) for x in range(right_x, left_x - 1, -1)])
    contour.extend([(left_x - 0.5, y) for y in range(bottom_y, top_y - 1, -1)])
    return Segmentation.from_array(np.asarray(contour))
