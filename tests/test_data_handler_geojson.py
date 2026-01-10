"""Tests for geojson tiles."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vetr_ai.dataset import GeojsonTile, Region
from vetr_ai.utils import Instance


@pytest.fixture
def pyramidal_pickle_image_path() -> Path:
    """Path of the image with hole used by this test module."""
    return Path(__file__).parent / "panda" / "train_images" / "0006a.tiff"


def test_bounds_in_annotation_df(pyramidal_pickle_image_path: Path):
    """Check if segmentation bounds are added to the annotations dataframe."""
    tile = GeojsonTile(
        name=pyramidal_pickle_image_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=pyramidal_pickle_image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0)),
    )
    extremes = []
    for index in tile.annotations_df.index:
        perimeter_x, perimeter_y = tile.annotations_df.loc[index, "geometry"].exterior.coords.xy
        minx, maxx = np.min(perimeter_x).item(), np.max(perimeter_x).item()
        miny, maxy = np.min(perimeter_y).item(), np.max(perimeter_y).item()
        extremes.append({"minx": minx, "miny": miny, "maxx": maxx, "maxy": maxy})
    extremes = pd.DataFrame(extremes)
    pd.testing.assert_frame_equal(tile.annotations_df[["minx", "miny", "maxx", "maxy"]], extremes)
