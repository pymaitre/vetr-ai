"""Utility functions for dealing with Openslide slides."""

from typing import Optional

import numpy as np
from openslide import OpenSlide
from PIL import Image


def get_array_from_slide_region(
    slide: OpenSlide,
    region: tuple[int, int, int, int],
    slide_level: int = 0,
    color_mode: str = "RGB",
    out_size: Optional[tuple[int, int]] = None,
    resampling: Image.Resampling = Image.Resampling.BILINEAR,
):
    """
    Generate a numpy array from a slide region.

    Args:
        slide (OpenSlide): slide from which to read the region.
        region (tuple[int, int, int, int]): region to read, with
            the following format: (origin_x, origin_y, width, height).
        slide_level (int): Defaults to 0 (the highest resolution).
        color_mode (str): Color mode and number of channels to read
            from the slide. Defaults to "RGB".
            Supported values are:
                - RGB
                - RGBA

    Returns:
        np.ndarray: numpy array with pixel data for the region
        of shape (height, width, color_channels).
    """
    if color_mode not in ["RGB", "RGBA"]:
        raise ValueError(
            f"Chosen color mode ({color_mode}) is currently unsupported "
            "Supported values are: 'RGB' and 'RGBA'."
        )
    slide_region = slide.read_region(region[:2], slide_level, region[2:])
    if out_size:
        slide_region = slide_region.resize(out_size, resampling)
    if color_mode == "RGBA":
        return np.asarray(slide_region.convert(color_mode))
    rgba_slide_region = Image.new("RGBA", slide_region.size, "WHITE")
    rgba_slide_region.paste(slide_region, (0, 0), slide_region)
    # directly cut alpha channel instead of calling `convert()`
    return np.asarray(rgba_slide_region)[:, :, :3]


def get_mask_array_from_slide_region(
    slide: OpenSlide,
    region: tuple[int, int, int, int],
    slide_level: int = 0,
    out_size: Optional[tuple[int, int]] = None,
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
    :return: numpy array with pixel data for the region mask of shape (height, width).
    :rtype: np.ndarray
    """
    return get_array_from_slide_region(
        slide=slide,
        region=region,
        slide_level=slide_level,
        out_size=out_size,
        resampling=Image.Resampling.NEAREST,
    )[:, :, 0]
