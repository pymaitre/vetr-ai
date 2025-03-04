"""Functions used for prediction by YOLO."""

import warnings

from openslide import OpenSlide
from tqdm import tqdm
import numpy as np


def color_background(model, slide: OpenSlide, coordinates: list[tuple[int, int, int, int]]):
    """Apply a green color to the tiles predicted as background."""
    for coord in tqdm(coordinates, initial=1):
        tile = slide.read_region(coord[:2], 0, coord[2:]).convert("RGB")
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=FutureWarning)
            results = model(tile)
        if len(results.pred[0]) == 0:
            tile = np.repeat(
                np.repeat(np.array([[[0, 255, 0]]]), coord[3], axis=0), coord[2], axis=1
            ).astype(np.uint8)
        else:
            tile = np.asarray(tile)[:, :, :3]
        yield tile
