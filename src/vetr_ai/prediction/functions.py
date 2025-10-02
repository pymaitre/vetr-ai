"""Functions used for prediction by YOLO."""

import warnings

import numpy as np
from openslide import OpenSlide
from skimage.draw import polygon
from tqdm import tqdm

from vetr_ai import get_array_from_slide_region


def color_background(model, slide: OpenSlide, coordinates: list[tuple[int, int, int, int]]):
    """Apply a green color to the tiles predicted as background."""
    for coord in tqdm(coordinates, initial=1):
        tile = get_array_from_slide_region(slide=slide, region=coord)
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=FutureWarning)
            results = model(tile)
        if not results[0].masks:
            tile = np.repeat(
                np.repeat(np.array([[[0, 255, 0]]]), coord[3], axis=0), coord[2], axis=1
            ).astype(np.uint8)
        yield tile


def highlight_tissue(model, slide: OpenSlide, coordinates: list[tuple[int, int, int, int]]):
    """Apply a green color to the tiles predicted as background."""
    for coord in tqdm(coordinates, initial=1):
        tile = get_array_from_slide_region(slide=slide, region=coord)
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=FutureWarning)
            results = model(tile)
        if results[0].masks:
            mask = np.zeros_like(tile)
            for r in results:
                for cont in r.masks.xy:
                    filled_indices_x, filled_indices_y = polygon(
                        cont[:, 0], cont[:, 1], shape=mask.shape[:2]
                    )
                    mask[filled_indices_y, filled_indices_x, 1] = 255
            mask = mask / 2 + tile / 2
            yield mask.astype(np.uint8)
        else:
            yield tile
