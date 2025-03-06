"""Utility functions for dealing with Openslide slides."""

import numpy as np
from openslide import OpenSlide


def get_array_from_slide_region(
    slide: OpenSlide,
    region: tuple[int, int, int, int],
    slide_level: int = 0,
    color_mode: str = "RGB",
):
    """
    Generate a numpy array from a slide region.

    :param slide: slide from which to read the region.
    :type slide: OpenSlide
    :param region: region to read, with the following format: (origin_x, origin_y, width, height).
    :type region: tuple[int, int, int, int]
    :param slide_level: Defaults to 0 (the highest resolution).
    :type slide_level: int
    :param color_mode: Color mode and number of channels to read from the slide. Defaults to "RGB".
    :type color_mode: str
    :return: numpy array with pixel data for the region of shape (height, width, color_channels).
    :rtype: np.ndarray
    """
    return np.asarray(slide.read_region(region[:2], slide_level, region[2:]).convert(color_mode))


def get_mask_array_from_slide_region(
    slide: OpenSlide,
    region: tuple[int, int, int, int],
    slide_level: int = 0,
) -> np.ndarray:
    """
    Generate a numpy array for the mask from a slide region.

    Mask data are saved on the red channel of RGB images.
    :param slide: slide from which to read the region.
    :type slide: OpenSlide
    :param region: region to read, with the following format: (origin_x, origin_y, width, height).
    :type region: tuple[int, int, int, int]
    :param slide_level: Defaults to 0 (the highest resolution).
    :type slide_level: int
    :param color_mode: Color mode and number of channels to read from the slide. Defaults to "RGB".
    :type color_mode: str
    :return: numpy array with pixel data for the region mask of shape (height, width).
    :rtype: np.ndarray
    """
    return get_array_from_slide_region(slide=slide, region=region, slide_level=slide_level)[:, :, 0]
