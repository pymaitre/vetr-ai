"""Test module for the data_handler used for YOLO models."""

from pathlib import Path
from typing import Type

import numpy as np
import pytest
import shapely

from vetr_ai.data_handler import YoloDataHandler
from vetr_ai.dataset import GeojsonTile, TiffTile, Tile
from vetr_ai.dataset.classes import LabelClasses
from vetr_ai.preprocessing import full_res_preprocess, process_full_resolution_slide
from vetr_ai.utils import Instance

from .image_generator import generate_pyramidal_mask


@pytest.fixture
def panda_dataset_path() -> Path:
    """Path of the dummy panda-like dataset used in this module."""
    return Path(__file__).parent / "panda"


@pytest.mark.parametrize(
    "instance",
    [
        Instance.detection,
        Instance.segmentation,
    ],
)
@pytest.mark.parametrize("num_workers", [1, 2])
def test_base_handler_split(
    num_workers: int, panda_dataset_path: Path, instance: Instance, tmp_path: Path
):
    classes = [LabelClasses.tissue, LabelClasses.benign_tissue]
    train_size = 0.8
    handler = YoloDataHandler(
        input_data_directory=panda_dataset_path,
        output_path=tmp_path,
        instance=instance,
        file_format=".tiff",
        limit=1,
        num_workers=num_workers,
        train_filename="valid_train.csv",
        tile_type=TiffTile,
        output_size=(5, 5),
        classes={label_class.name: [1] for label_class in classes},
    )
    handler.train_val_split(train_ratio=train_size)
    handler.create_dataset(full_res_preprocess)
    train_val_tiles = [7, 0]
    for train_val, tiles_number in zip(["train", "val"], train_val_tiles):
        trainval_dataset_directory = tmp_path / f"{train_val}_images"
        assert (
            len(list(trainval_dataset_directory.glob("images/*.png"))) == tiles_number
        )  # 5x5 tiles, image_size=25x20 => 20 tiles for the only (train) image, only 7 tiles have a valid label
        assert (
            len(list(trainval_dataset_directory.glob("labels/*.txt"))) == tiles_number
        )  # 5x5 tiles, image_size=25x20 => 20 tiles for the only (train) image, only 7 tiles have a valid label
        # check that each image has a corresponding label
        for image_path in list(trainval_dataset_directory.glob("images/*.png")):
            slide_id, _ = image_path.stem.split("_")
            assert slide_id == "0001a"
            labels = (
                (trainval_dataset_directory / "labels" / f"{image_path.stem}.txt")
                .read_text()
                .split("\n")
            )
            assert len(labels) == len(classes)
            for label, label_class in zip(labels, classes):
                class_id, contour_string = label.split(" ", 1)
                assert int(class_id) == label_class.value
                contour = np.array(contour_string.split(" "), dtype=float)
                assert contour.shape[0] % 2 == 0
                assert np.all(contour <= 1)
                assert np.all(contour >= 0)


@pytest.mark.parametrize(
    "instance",
    [
        Instance.detection,
        Instance.segmentation,
    ],
)
@pytest.mark.parametrize("patch_size", [None, 10, 20])
def test_tile_count_changes_with_patch_size(
    patch_size: int | None, instance: Instance, tmp_path: Path
):
    patient_name = "test1"
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "train_images").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "train_label_masks").mkdir(parents=True, exist_ok=True)
    generate_pyramidal_mask(magnification=2, image_number=1, save_path=dataset_dir / "train_images")
    generate_pyramidal_mask(
        magnification=2, image_number="1_mask", save_path=dataset_dir / "train_label_masks"
    )
    # this is the mask array: image_array[40:60, 52:72, :] = 255
    # image size: (128, 256, 3)
    # at full resolution we extract 12*25=300 tiles
    if patch_size is None:
        tile_size = None
    else:
        tile_size = (patch_size, patch_size)
    generated_tiles = list(
        process_full_resolution_slide(
            patient_name,
            data_directory=dataset_dir,
            instance=instance,
            file_format=".tiff",
            output_size=(10, 10),
            tile_type=TiffTile,
            tile_size=tile_size,
        )
    )
    if patch_size == 20:
        expected_tiles_number = 6 * 12
    else:
        expected_tiles_number = 12 * 25
    assert len(generated_tiles) == expected_tiles_number


@pytest.mark.parametrize(
    "instance",
    [
        Instance.detection,
        Instance.segmentation,
    ],
)
@pytest.mark.parametrize("patch_size", [None, 10, 20])
def test_annotation_area_is_preserved_across_patch_sizes(
    patch_size: int | None, instance: Instance, tmp_path: Path
):
    patient_name = "test1"
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "train_images").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "train_label_masks").mkdir(parents=True, exist_ok=True)
    generate_pyramidal_mask(magnification=2, image_number=1, save_path=dataset_dir / "train_images")
    generate_pyramidal_mask(
        magnification=2, image_number="1_mask", save_path=dataset_dir / "train_label_masks"
    )
    # this is the mask array: image_array[40:60, 52:72, :] = 255
    # image size: (128, 256, 3)
    # at full resolution we extract 12*25=300 tiles
    if patch_size is None:
        tile_size = None
    else:
        tile_size = (patch_size, patch_size)
    generated_tiles = list(
        process_full_resolution_slide(
            patient_name,
            data_directory=dataset_dir,
            instance=instance,
            file_format=".tiff",
            output_size=(10, 10),
            tile_type=TiffTile,
            tile_size=tile_size,
        )
    )
    nonempty_segmentations: list[TiffTile] = []
    yolo_labels: list[str] = []
    for generated_tile in generated_tiles:
        generated_tile.read_data(classes={"tissue": [255]})
        if generated_tile.has_segmentations:
            nonempty_segmentations.append(generated_tile)
            yolo_labels.append(YoloDataHandler.generate_label(generated_tile, instance=instance))

    if patch_size == 20:
        assert len(nonempty_segmentations) == 2
    else:
        assert len(nonempty_segmentations) == 6
    expected_total_area = 0
    for t in nonempty_segmentations:
        for segm in t.segmentations:
            expected_total_area += segm.polygon.area
    # the segmentation is 20x20, the expected area is about 400
    if patch_size == 20:
        assert expected_total_area == 99
        if instance == Instance.detection:
            expected_total_area = 100
    else:
        assert expected_total_area == 397
        if instance == Instance.detection:
            expected_total_area = 400

    yolo_area = 0
    for label in yolo_labels:
        _, contour = label.split(" ", 1)
        contour = np.asarray([float(c) for c in contour.split(" ")]).reshape(-1, 2)
        if instance == Instance.detection:
            xc = contour[0, 0]
            yc = contour[0, 1]
            w = contour[1, 0]
            h = contour[1, 1]
            contour = np.asarray(
                [
                    [xc - w / 2, yc - h / 2],
                    [xc + w / 2, yc - h / 2],
                    [xc + w / 2, yc + h / 2],
                    [xc - w / 2, yc + h / 2],
                ]
            )
        poly = shapely.Polygon(contour)
        yolo_area += poly.area * 10 * 10  # output tile size is 10x10
    np.testing.assert_almost_equal(yolo_area, expected_total_area)


@pytest.mark.parametrize(
    "instance",
    [
        Instance.detection,
        Instance.segmentation,
    ],
)
@pytest.mark.parametrize("tile_type", [TiffTile, GeojsonTile])
def test_annotation_is_normalized(instance: Instance, tile_type: Type[Tile]):
    if tile_type == GeojsonTile:
        dataset_dir = Path(__file__).parent / "mrxs"
        patient_name = "CMU-1-Saved-1_16"
        file_format = ".mrxs"
        tile_size = (512, 512)
    elif tile_type == TiffTile:
        dataset_dir = Path(__file__).parent / "panda"
        patient_name = "0001a"
        file_format = ".tiff"
        tile_size = None
    else:
        raise NotImplementedError

    generated_tiles = list(
        process_full_resolution_slide(
            patient_name,
            data_directory=dataset_dir,
            instance=instance,
            file_format=file_format,
            output_size=(9, 9),
            tile_type=tile_type,
            tile_size=tile_size,
        )
    )
    nonempty_segmentations: list[Tile] = []
    yolo_labels: list[str] = []
    for generated_tile in generated_tiles:
        generated_tile.read_data(classes={"tissue": [1]})
        if generated_tile.has_segmentations:
            nonempty_segmentations.append(generated_tile)
            yolo_labels.append(YoloDataHandler.generate_label(generated_tile, instance=instance))
    for label in yolo_labels:
        label_class, label_contour = label.split(" ", 1)
        label_contour = [float(x) for x in label_contour.split(" ")]
        assert int(label_class) == 10
        for coord in label_contour:
            assert coord >= 0
            assert coord <= 1
