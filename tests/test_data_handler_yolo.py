"""Test module for the data_handler used for YOLO models."""

from pathlib import Path

import numpy as np
import pytest

from vetr_ai.data_handler import YoloDataHandler
from vetr_ai.dataset import TiffTile
from vetr_ai.dataset.classes import LabelClasses
from vetr_ai.preprocessing import full_res_preprocess
from vetr_ai.utils import Instance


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
