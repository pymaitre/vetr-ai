import os
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pytest
import torch
from PIL import Image
from ultralytics.engine.results import Boxes, Masks

from vetr_ai import get_mask_array_from_slide_region
from vetr_ai.contours import get_multipolygon_from_mask_array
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
    original_shape = args[0].shape[:2]  # (120, 225)
    for p in pixels:
        p["mask"] = np.zeros(original_shape, dtype=float)
        if any([original_shape[0] <= 7, original_shape[1] <= 11]):
            continue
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


def dummy_segmentator(*args, force_resize=False, **kwargs):
    """Simulate YOLO segmentation.

    When setting ``force_resize`` to ``True``, the input image
    is rescaled to max 32 pixels in either width or height
    (the image is not distorted). This simulates the behaviour of
    YOLO, where result.masks have the same shape as the resized image.
    """
    region_array = args[0]
    if force_resize:
        im = Image.fromarray(region_array)
        im.thumbnail(size=(32, 32), resample=Image.Resampling.NEAREST)
        region_array = np.asarray(im, dtype=bool).astype(np.uint8)
    multipoly = get_multipolygon_from_mask_array(region_array[:, :, 0], class_id=255)
    pixels = []
    for poly in multipoly.geoms:
        contour_x, contour_y = poly.exterior.coords.xy
        pixels.append(
            {
                "class": 1,
                "x": np.asarray(contour_x),
                "y": np.asarray(contour_y),
                "mask": region_array[:, :, 0].copy().astype(bool).astype(np.uint8),
            },
        )
    if pixels:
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
                orig_shape=region_array.shape[:-1],
            ),
            masks=Masks(
                masks=torch.from_numpy(np.array([p["mask"] for p in pixels], dtype=float)),
                orig_shape=region_array.shape[:-1],
            ),
        )
    return DummyModelResults(
        names={0: "tissue", 1: "tumor"},
    )


def resized_dummy_segmentator(*args, **kwargs):
    return dummy_segmentator(*args, force_resize=True, **kwargs)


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
        level=0,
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


@pytest.mark.parametrize(
    "level",
    [
        0,
        1,
    ],
)
@pytest.mark.parametrize(
    "image_number",
    [
        6,
        7,
    ],
)
@pytest.mark.parametrize("force_resize", [True, False])
def test_multilevel_prediction(level, image_number, force_resize, tmp_path):
    saved_segmentation_path = tmp_path / "segmentation.geojson"
    slide = read_test_slide(image_number)
    full_slide_array = get_mask_array_from_slide_region(
        slide=slide, region=(0, 0, *slide.level_dimensions[0]), slide_level=0
    )
    original_geometry = get_multipolygon_from_mask_array(full_slide_array, class_id=255)
    expected_polygon = [x for x in original_geometry.geoms][0]
    segmentator_model = resized_dummy_segmentator if force_resize else dummy_segmentator
    yolo_predictor = YoloPredictor(
        model=segmentator_model,
        tile_size=(64, 64),
        tile_stride=(16, 16),
        image_path=TEST_IMAGES_DIR / f"test{image_number}.tiff",
        level=level,
    )
    yolo_predictor.predict(saved_segmentation_path)

    gdf = gpd.read_file(saved_segmentation_path)
    assert len(gdf) == 1
    predicted_polygon = gdf.loc[0, "geometry"]
    predicted_perimeter = np.asarray(predicted_polygon.exterior.coords.xy)
    expected_perimeter = np.asarray(expected_polygon.exterior.coords.xy)
    if force_resize and image_number == 7:  # in this case the segmentation does not fully overlap
        assert np.allclose(predicted_perimeter.min(axis=1), expected_perimeter.min(axis=1), atol=4)
        assert np.allclose(predicted_perimeter.max(axis=1), expected_perimeter.max(axis=1), atol=4)
    else:
        assert np.all(predicted_perimeter.min(axis=1) == expected_perimeter.min(axis=1))
        assert np.all(predicted_perimeter.max(axis=1) == expected_perimeter.max(axis=1))
    small_triangle_area = 0.5 * 0.5 / 2
    true_polygon_area = expected_polygon.area + 4 * small_triangle_area
    if level == 0:
        if force_resize:
            # the resized images is four times smaller and has "rounded" vertices
            assert predicted_polygon.area == expected_polygon.area - 1.5
        else:
            assert predicted_polygon.area == expected_polygon.area
    else:  # contours cannot exactly match
        if image_number == 6:  # magnification_factor == 2
            magnification_factor = 2
        elif image_number == 7:  # magnification_factor == 4
            magnification_factor = 4
        if force_resize:
            if image_number == 7:
                assert np.allclose(
                    predicted_polygon.area,
                    true_polygon_area - 4 * small_triangle_area * magnification_factor**2 * 4,
                    atol=8,
                )
            else:
                assert (
                    predicted_polygon.area
                    == true_polygon_area - 4 * small_triangle_area * magnification_factor**2 * 4
                )
        else:
            assert (
                predicted_polygon.area
                == true_polygon_area - 4 * small_triangle_area * magnification_factor**2
            )


@pytest.mark.parametrize("pyramid_level", [0, 1, None])
def test_yolo_predictor_from_configuration(pyramid_level, tmp_path):
    image_number = 6
    tile_size = 64
    _ = read_test_slide(image_number)
    saved_segmentation_path = tmp_path / "segmentation.geojson"
    model_settings = {
        "model_path": "",
        "tile_size": tile_size,
    }
    if pyramid_level is not None:
        model_settings["level"] = pyramid_level
    configuration = {
        "image_path": TEST_IMAGES_DIR / f"test{image_number}.tiff",
        "model_settings": model_settings,
        "output_file_path": saved_segmentation_path,
    }
    yolo_predictor = YoloPredictor.from_configuration(configuration)
    yolo_predictor.model = dummy_model

    if pyramid_level is None:
        pyramid_level = 0
    assert yolo_predictor.level == pyramid_level
    assert yolo_predictor.tile_size == (tile_size, tile_size)
    assert yolo_predictor.tile_stride == (tile_size, tile_size)


@pytest.mark.parametrize(
    "hf_path",
    ["hf:GabrielePalazzo/yolo11-seg-vetr-ai#yolo11-seg-panda.pt"],
)
def test_huggingfacemodel(hf_path):
    if os.getenv("CI") == "true":
        pytest.skip("Skipping on CI: requires private weights.")
    if not os.getenv("HF_TOKEN"):
        pytest.skip("HF_TOKEN not set.")
    local_path = functions.resolve_model_path(hf_path)
    try:
        from ultralytics import YOLO
    except ImportError:
        pytest.skip("ultralytics not installed.")

    model = YOLO(str(local_path))

    # Basic sanity checks that something real loaded
    assert model is not None
    assert (
        getattr(model, "model", None) is not None
    ), "Ultralytics YOLO wrapper created, but inner model is None."

    # Extra: ensure it has parameters (helps catch 'loaded wrong file' cases)
    n_params = sum(p.numel() for p in model.model.parameters())
    assert n_params > 0, "Model has zero parameters; likely failed to load properly."
