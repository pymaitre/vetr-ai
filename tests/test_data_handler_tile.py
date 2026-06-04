"""Test module for the panda and geojson tiles."""

import pickle
import shutil
from pathlib import Path
from typing import Type

import geopandas as gpd
import numpy as np
import pytest
import shapely
from PIL import Image

from vetr_ai.contours import Segmentation
from vetr_ai.data_handler import YoloDataHandler
from vetr_ai.dataset import GeojsonTile, Region, TiffTile, Tile
from vetr_ai.dataset.classes import LabelClasses
from vetr_ai.utils import Instance

from .image_generator import draw_segmentation_around_square


@pytest.fixture
def image_path() -> Path:
    """Path of the image used by this test module."""
    return Path(__file__).parent / "panda" / "train_images" / "0001a.tiff"


@pytest.fixture
def hole_image_path() -> Path:
    """Path of the image with hole used by this test module."""
    return Path(__file__).parent / "panda" / "train_images" / "0005a.tiff"


@pytest.fixture
def pyramidal_pickle_image_path() -> Path:
    """Path of the image with hole used by this test module."""
    return Path(__file__).parent / "panda" / "train_images" / "0006a.tiff"


@pytest.mark.parametrize("tile_type", [GeojsonTile, TiffTile])
def test_tile_image(image_path: Path, tile_type: Type[Tile]):
    tile_size = (5, 5)
    tile = tile_type(
        name=image_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data(classes={"benign_tissue": [1]})
    true_image = np.asarray(Image.open(image_path))[:5, :5]
    assert np.asarray(tile.image).shape[:-1] == tile_size
    assert np.all(true_image == np.asarray(tile.image))


@pytest.mark.parametrize("tile_type", [GeojsonTile, TiffTile])
def test_written_tile_image(image_path: Path, tile_type: Type[Tile], tmp_path: Path):
    tile_size = (5, 5)
    tile = tile_type(
        name=image_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data(classes={"benign_tissue": [1]})
    (tmp_path / "images").mkdir(parents=True, exist_ok=True)
    (tmp_path / "labels").mkdir(parents=True, exist_ok=True)
    YoloDataHandler(
        input_data_directory=image_path.parents[1],
        output_path=tmp_path,
        instance=Instance.segmentation,
    ).save_tile(tile, tmp_path)
    true_image = np.asarray(Image.open(image_path))[:5, :5]
    written_image = Image.open(tmp_path / "images" / f"{tile.name}_{tile.tile_number}.png")
    assert written_image.mode == "RGB"
    assert written_image.size == tile_size
    assert np.all(true_image == np.asarray(written_image))


@pytest.mark.parametrize("tile_size", [(5, 5), (5, 4)])
@pytest.mark.parametrize("tile_type", [GeojsonTile, TiffTile])
def test_tile_label_detection(image_path: Path, tile_size, tile_type: Type[Tile]):
    tile = tile_type(
        name=image_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.detection,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data(classes={"benign_tissue": [1]})
    labels = YoloDataHandler.generate_label(tile, Instance.detection).split("\n")
    class_ids = [int(l.split(" ", 1)[0]) for l in labels if l.strip()]
    assert set(class_ids).issubset({0, 1})
    assert len(class_ids) >= 1
    label = labels[0]
    class_identifier, contour = label.split(" ", 1)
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
@pytest.mark.parametrize("tile_type", [GeojsonTile, TiffTile])
def test_tile_label_segmentation(image_path: Path, tile_size, tile_type: Type[Tile]):
    tile = tile_type(
        name=image_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data(classes={"benign_tissue": [1]})
    labels = YoloDataHandler.generate_label(tile, Instance.segmentation).split("\n")
    class_ids = [int(l.split(" ", 1)[0]) for l in labels if l.strip()]
    assert set(class_ids).issubset({0, 1})
    label = labels[0]
    class_identifier, contour = label.split(" ", 1)
    assert int(class_identifier) == LabelClasses.benign_tissue.value
    contour = [float(x) for x in contour.split(" ")]
    generated_contour = shapely.Polygon(np.array(contour).reshape(-1, 2) * tile_size)
    true_contour = shapely.Polygon([[3, 2.5], [3.5, 2], [4, 2.5], [3.5, 3]])
    assert shapely.equals(generated_contour, true_contour)


@pytest.mark.parametrize("tile_type", [GeojsonTile, TiffTile])
def test_full_tile_label_segmentation(
    hole_image_path: Path, tile_type: Type[Tile], tile_size=(25, 20)
):
    tile = tile_type(
        name=hole_image_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=hole_image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data(classes={"benign_tissue": [1]})
    labels = YoloDataHandler.generate_label(tile, Instance.segmentation).split("\n")
    if isinstance(tile, TiffTile):
        class_ids = [int(l.split(" ", 1)[0]) for l in labels if l.strip()]
        assert set(class_ids).issubset({0, 1})
    elif isinstance(tile, GeojsonTile):
        assert len(labels) == 2
    else:
        raise NotImplementedError

    for label in labels:
        class_identifier, contour = label.split(" ", 1)
        assert int(class_identifier) == LabelClasses.benign_tissue.value
        assert len([float(x) for x in contour.split(" ")]) % 2 == 0

    expected_area = (10**2 - 0.5) - (6**2 - 0.5) + (2**2 - 0.5)
    assert sum([x.polygon.area for x in tile.segmentations]) == expected_area

    true_segmentation = draw_segmentation_around_square(4, 5, 10)
    true_segmentation = true_segmentation.concatenate(draw_segmentation_around_square(5, 7, 6))
    true_segmentation = true_segmentation.concatenate(draw_segmentation_around_square(8, 9, 2))
    assert sum([x.polygon.area for x in tile.segmentations]) == true_segmentation.polygon.area

    generated_segmentation = Segmentation(
        shapely.Polygon(), class_id=LabelClasses.benign_tissue.value
    )
    for s in tile.segmentations:
        generated_segmentation = generated_segmentation.concatenate(
            Segmentation.from_array(s.array, class_id=LabelClasses.benign_tissue.value)
        )
    unique_points_generated_segmentation = np.unique(generated_segmentation.array, axis=1)
    unique_points_true_segmentation = np.unique(true_segmentation.array, axis=1)
    for point in unique_points_true_segmentation:
        assert point in unique_points_generated_segmentation
    for point in unique_points_generated_segmentation:
        assert point in unique_points_true_segmentation


def test_different_segmentation_types(hole_image_path: Path, tmp_path: Path):
    tile_size = (25, 20)
    image_slide_path = tmp_path / "train_images" / "dummy.tiff"
    image_slide_path.parent.mkdir(exist_ok=True, parents=True)
    label_path = tmp_path / "train_labels" / f"{image_slide_path.stem}.geojson"
    label_path.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy(hole_image_path, image_slide_path)

    single_poly = shapely.Polygon([(0, 0), (1, 0), (1, 1)])
    multi_poly = shapely.MultiPolygon([single_poly, shapely.Polygon([(5, 5), (5, 6), (6, 6)])])
    other_poly = shapely.Polygon([(10, 10), (11, 10), (11, 11)])
    point = shapely.Point((14, 14))
    data = {
        "name": ["benign_tissue", "benign_tissue", "benign_tissue", "benign_tissue"],
        "geometry": [multi_poly, single_poly, other_poly, point],
    }
    gpd.GeoDataFrame(data).to_file(label_path)
    tile = GeojsonTile(
        image_slide_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=image_slide_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0), size=tile_size),
    )
    tile.read_data()
    YoloDataHandler.generate_label(tile, Instance.segmentation).split("\n")


@pytest.mark.parametrize("tile_type", [GeojsonTile, TiffTile])
@pytest.mark.parametrize("read_data", [True, False])
def test_pickle_dump_load(
    tile_type: Type[Tile], read_data: bool, pyramidal_pickle_image_path: Path
):
    """Check if tiles can be dumped/loaded to/from pickle."""
    tile = tile_type(
        name=pyramidal_pickle_image_path.stem,
        file_format=".tiff",
        tile_number=0,
        base_dir=pyramidal_pickle_image_path.parents[1],
        instance=Instance.segmentation,
        region=Region(origin=(0, 0)),
    )
    if read_data:
        tile.read_data(classes={"tissue": [1]})
    binary_tile = pickle.dumps(tile)
    read_tile = pickle.loads(binary_tile)
    assert isinstance(read_tile, tile_type)
