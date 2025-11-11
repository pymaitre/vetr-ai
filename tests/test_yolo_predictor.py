from dataclasses import dataclass, field

import numpy as np
import pytest
from openslide import open_slide

from vetr_ai import get_array_from_slide_region
from vetr_ai.prediction import YoloPredictor, functions

from .utils import TEST_IMAGES_DIR, read_test_slide


@dataclass
class DummyModelResults:
    pred: list = field(default_factory=list)
    masks: list = field(default_factory=list)

    def __getitem__(self, index):
        return self


def dummy_model(*args, **kwargs):
    return DummyModelResults(pred=[[1, 2]], masks=[[1, 2]])


@pytest.mark.xfail()
@pytest.mark.parametrize("image_number", [5])
@pytest.mark.parametrize(
    "sizes",
    [
        {"tile": (64, 32), "expected": (120, 225)},
        {"tile": (256, 256), "expected": (120, 225)},
    ],
)
def test_tile_prediction(image_number, sizes, tmp_path):
    slide = read_test_slide(image_number)
    assert slide.level_dimensions[0] == (120, 225)
    saved_image_path = tmp_path / "image.tiff"
    image_array = get_array_from_slide_region(slide, (0, 0, *slide.level_dimensions[0]))
    tile_size = sizes["tile"]
    tile_stride = tile_size
    expected_size = sizes["expected"]
    yolo_predictor = YoloPredictor(
        model=dummy_model,
        tile_size=tile_size,
        tile_stride=tile_stride,
        image_path=TEST_IMAGES_DIR / f"test{image_number}.tiff",
    )
    yolo_predictor.prediction_generator = functions.color_background
    yolo_predictor.predict(saved_image_path)
    predicted_slide = open_slide(saved_image_path)
    predicted_array = get_array_from_slide_region(
        predicted_slide, (0, 0, *predicted_slide.level_dimensions[0])
    )
    assert predicted_slide.level_dimensions[0] == expected_size
    np.testing.assert_array_equal(
        image_array[: expected_size[1], : expected_size[0], :], predicted_array
    )
