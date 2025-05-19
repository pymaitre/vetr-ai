from pathlib import Path

import numpy as np
import pytest

from vetr_ai.data_handler.utils import Instance
from vetr_ai.data_handler.yolo_handler import YoloDataHandler
from vetr_ai.dataHandler.panda_datahandler import (
    get_bounding_box_from_contour,
    normalize_label,
    yolo_label,
)


def get_random_contour(num_points: int, min_values: tuple[int, int], max_values: tuple[int, int]):
    np.random.seed(0)
    true_mins = []
    true_maxs = []
    contour = []
    for mi, ma in zip(min_values, max_values):
        points = np.random.rand(num_points)
        points *= ma - mi
        points += mi
        assert np.allclose(points.min(), mi, atol=1)
        assert np.allclose(points.max(), ma, atol=1)
        true_mins.append(points.min())
        true_maxs.append(points.max())
        contour.append(points)
    return np.asarray(contour).T, true_mins, true_maxs


def test_get_bounding_box_from_contour():
    max_vals = (120, 100)
    min_vals = (3, 0)
    points_number = 1000
    contour, true_mins, true_maxs = get_random_contour(points_number, min_vals, max_vals)
    assert contour.shape == (points_number, 2)
    bounding_box = get_bounding_box_from_contour(contour)

    assert bounding_box.shape == (4,)
    assert bounding_box[0] == (true_mins[0] + true_maxs[0]) / 2
    assert bounding_box[1] == (true_mins[1] + true_maxs[1]) / 2
    assert bounding_box[2] == (true_maxs[0] - true_mins[0])
    assert bounding_box[3] == (true_maxs[1] - true_mins[1])


def test_normalize_label():
    max_vals = np.array((120, 100))
    min_vals = np.array((3, 0))
    points_number = 1000
    contour, _, _ = get_random_contour(points_number, min_vals, max_vals)
    label = normalize_label(get_bounding_box_from_contour(contour), max_vals - min_vals)
    assert label.shape == (4,)
    assert label.min() >= 0
    assert label.max() <= 1


@pytest.mark.parametrize("class_label", [0, 1])
def test_yolo_label(class_label):
    max_vals = (120, 100)
    min_vals = (3, 0)
    points_number = 1000
    contour, _, _ = get_random_contour(points_number, min_vals, max_vals)
    label = yolo_label(class_label, get_bounding_box_from_contour(contour))
    assert (
        label
        == f"{class_label} 61.52074076631672 49.94469607299061 116.91372574673645 99.81592339568965"
    )


@pytest.mark.parametrize("train_size", np.linspace(0, 1, 11))
def test_base_handler_split(train_size, tmp_path):
    handler = YoloDataHandler(
        input_data_directory=Path(__file__).parent / "panda",
        output_path=tmp_path,
        instance=Instance.detection,
        train_filename="train.csv",
    )
    dataset_size = len(handler.df)
    handler.train_val_split(train_ratio=train_size)
    assert np.round(train_size * dataset_size) == len(handler.train_df)
