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


@pytest.fixture
def hole_image_path() -> Path:
    """Path of the image with hole used by this test module."""
    return Path(__file__).parent / "panda" / "train_images" / "0005a.tiff"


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
    assert bounding_box_centre_x == 3.5
    assert bounding_box_centre_y == 2.5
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
    true_contour = shapely.Polygon([[3, 2.5], [3.5, 2], [4, 2.5], [3.5, 3]])
    assert shapely.equals(generated_contour, true_contour)


def draw_segmentation_around_square(left_x, top_y, size):
    from vetr_ai.contours import Segmentation

    right_x = left_x + size - 1
    bottom_y = top_y + size - 1
    contour = [(x, top_y - 0.5) for x in range(left_x, right_x + 1)]
    contour.extend([(right_x + 0.5, y) for y in range(top_y, bottom_y + 1)])
    contour.extend([(x, bottom_y + 0.5) for x in range(right_x, left_x - 1, -1)])
    contour.extend([(left_x - 0.5, y) for y in range(bottom_y, top_y - 1, -1)])
    return Segmentation.from_array(np.asarray(contour))


def test_full_tile_label_segmentation(hole_image_path: Path, tile_size=(25, 20)):
    tile = PandaYoloTile(
        name=hole_image_path.stem,
        tile_number=0,
        base_dir=hole_image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data()
    labels = tile.label.split("\n")
    assert len(labels) == 1
    class_identifier, contour = labels[0].split(" ", 1)
    assert int(class_identifier) == 0
    contour = np.array([float(x) for x in contour.split(" ")]).reshape(-1, 2)
    assert tile.segmentation.polygon.area == (10**2 - 0.5) - (6**2 - 0.5) + (2**2 - 0.5)
    seg = draw_segmentation_around_square(4, 5, 10)
    seg = seg.concatenate(draw_segmentation_around_square(5, 7, 6))
    seg = seg.concatenate(draw_segmentation_around_square(8, 9, 2))
    assert tile.segmentation.polygon.area == seg.polygon.area
    unique_points_generated_segmentation = np.unique(tile.segmentation.array, axis=1)
    unique_points_true_segmentation = np.unique(seg.array, axis=1)
    for point in unique_points_true_segmentation:
        assert point in unique_points_generated_segmentation
    for point in unique_points_generated_segmentation:
        assert point in unique_points_true_segmentation
