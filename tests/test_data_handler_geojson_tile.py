"""Test module for the geojson_tile."""

from pathlib import Path

import numpy as np
import pytest
import shapely

from vetr_ai.contours import Segmentation
from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.tile import GeojsonYoloTile, Region

from .image_generator import draw_segmentation_around_square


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
    tile = GeojsonYoloTile(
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
    tile = GeojsonYoloTile(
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
    tile = GeojsonYoloTile(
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


def test_full_tile_label_segmentation(hole_image_path: Path, tile_size=(25, 20)):
    tile = GeojsonYoloTile(
        name=hole_image_path.stem,
        tile_number=0,
        base_dir=hole_image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data()
    labels = tile.label.split("\n")
    assert len(labels) == 2
    class_identifier, contour = labels[0].split(" ", 1)
    assert int(class_identifier) == 0
    contour = np.array([float(x) for x in contour.split(" ")]).reshape(-1, 2)
    expected_area = (10**2 - 0.5) - (6**2 - 0.5) + (2**2 - 0.5)
    assert sum([x.polygon.area for x in tile.segmentations]) == expected_area
    seg = draw_segmentation_around_square(4, 5, 10)
    seg = seg.concatenate(draw_segmentation_around_square(5, 7, 6))
    seg = seg.concatenate(draw_segmentation_around_square(8, 9, 2))
    assert sum([x.polygon.area for x in tile.segmentations]) == seg.polygon.area
    generated_segmentation = Segmentation(shapely.Polygon())
    for s in tile.segmentations:
        generated_segmentation = generated_segmentation.concatenate(
            Segmentation.from_array(s.array)
        )
    unique_points_generated_segmentation = np.unique(generated_segmentation.array, axis=1)
    unique_points_true_segmentation = np.unique(seg.array, axis=1)
    for point in unique_points_true_segmentation:
        assert point in unique_points_generated_segmentation, point
    for point in unique_points_generated_segmentation:
        assert point in unique_points_true_segmentation
