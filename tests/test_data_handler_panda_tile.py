"""Test module for the panda_tile."""

from pathlib import Path

import numpy as np
import pytest
import shapely

from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.tile import PandaYoloTile, Region


@pytest.fixture
def image_path() -> Path:
    """Path of the image used by this test module."""
    return Path(__file__).parent / "panda" / "train_images" / "0001a.tiff"


def test_tile_image(image_path: Path):
    tile_size = (5, 5)
    tile = PandaYoloTile(
        name=image_path.stem,
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data()
    assert tile.image.mode == "RGB"
    assert tile.image.size == tile_size


@pytest.mark.parametrize("tile_size", [(5, 5), (5, 4)])
def test_tile_label_detection(image_path: Path, tile_size):
    tile = PandaYoloTile(
        name=image_path.stem,
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.detection,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data()
    labels = tile.label.split("\n")
    assert len(labels) == 1
    label = labels[0]
    class_identifier, contour = label.split(" ", 1)
    assert int(class_identifier) == 0
    contour = [float(x) for x in contour.split(" ")]
    bounding_box_centre_x = contour[0] * tile_size[0]
    bounding_box_centre_y = contour[1] * tile_size[1]
    bounding_box_width = contour[2] * tile_size[0]
    bounding_box_height = contour[3] * tile_size[1]
    assert bounding_box_centre_x == 0.5
    assert bounding_box_centre_y == 0.5
    assert bounding_box_width == 1
    assert bounding_box_height == 1


@pytest.mark.parametrize("tile_size", [(5, 5), (5, 4)])
def test_tile_label_segmentation(image_path: Path, tile_size):
    tile = PandaYoloTile(
        name=image_path.stem,
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data()
    labels = tile.label.split("\n")
    assert len(labels) == 1
    label = labels[0]
    class_identifier, contour = label.split(" ", 1)
    assert int(class_identifier) == 0
    contour = [float(x) for x in contour.split(" ")]
    generated_contour = shapely.Polygon(np.array(contour).reshape(-1, 2) * tile_size)
    true_contour = shapely.Polygon([[0, 0.5], [0.5, 0], [1, 0.5], [0.5, 1]])
    assert shapely.equals(generated_contour, true_contour)
