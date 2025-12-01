from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Boxes, Masks

from vetr_ai.prediction import YoloPredictor, functions

from .utils import TEST_IMAGES_DIR, read_test_slide


@dataclass
class DummyModelResults:
    names: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    masks: list = field(default_factory=list)

    def __getitem__(self, index):
        return self


def dummy_model(*args, **kwargs):
    pixels = [
        {
            "class": 0,
            "x": np.array([5, 6]),
            "y": np.array([6, 7]),
        },
        {
            "class": 1,
            "x": np.array([10, 11]),
            "y": np.array([6, 7]),
        },
    ]
    original_shape = (120, 225)
    for p in pixels:
        p["mask"] = np.zeros(original_shape, dtype=float)
        for x in p["x"]:
            for y in p["y"]:
                p["mask"][y, x] = 1
    return DummyModelResults(
        names={0: "tissue", 1: "tumor"},
        boxes=Boxes(
            boxes=torch.from_numpy(
                np.array(
                    [
                        [
                            p["x"].min(),
                            p["y"].min(),
                            p["x"].max() + 1,
                            p["y"].max() + 1,
                            1,
                            p["class"],
                        ]
                        for p in pixels
                    ],
                    dtype=float,
                )
            ),
            orig_shape=original_shape,
        ),
        masks=Masks(
            masks=torch.from_numpy(np.array([p["mask"] for p in pixels], dtype=float)),
            orig_shape=original_shape,
        ),
    )


@pytest.mark.parametrize("image_number", [5])
@pytest.mark.parametrize(
    "tile_size",
    [
        (64, 32),
        (256, 256),
    ],
)
def test_tile_prediction(image_number, tile_size, tmp_path):
    slide = read_test_slide(image_number)
    assert slide.level_dimensions[0] == (120, 225)
    saved_segmentation_path = tmp_path / "segmentation.geojson"
    tile_stride = tile_size
    yolo_predictor = YoloPredictor(
        model=dummy_model,
        tile_size=tile_size,
        tile_stride=tile_stride,
        image_path=TEST_IMAGES_DIR / f"test{image_number}.tiff",
    )
    yolo_predictor.prediction_generator = functions.color_background
    yolo_predictor.predict(saved_segmentation_path)
    gdf = gpd.read_file(saved_segmentation_path)
    classes = [
        "tissue",
        "tumor",
    ]
    for row in gdf.index:
        assert gdf.loc[row, "geometry"].area == 3.5  # 2x2 area with slightly rounded corners
        segments_per_class = (len(gdf) + 1) // len(classes)
        assert gdf.loc[row, "name"] == classes[row // segments_per_class]
