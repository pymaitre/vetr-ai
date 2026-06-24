"""Tests for the evaluator module."""

import inspect
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from shapely.affinity import translate
from shapely.geometry import box, mapping

from vetr_ai.evaluator import Evaluator
from vetr_ai.evaluator.evaluator import Evaluator, load_geojson_geometry

# path_mask = Path("tests/panda/train_label_masks/0001a_mask.tiff")
# path_im = Path("tests/panda/train_images/0001a_mask.tiff")
# path_pred = Path("tests/panda/predictions/0001a_prediction.geojson")
# output_path = "tests/panda/"
# evaluator = Evaluator(path_mask, path_pred)


# def test_iou():
#     iou = evaluator.calculate_IoU()
#     assert iou > 0 and iou < 1


# def test_dice():
#     dice = evaluator.calculate_DICE()
#     assert dice > 0

# """
# TDD tests for two new Evaluator features:
#   1. Label filtering via label_names_gt / label_names_pred (optional, None = union all)
#   2. Offset correction in plot_overlay via openslide.bounds-x/y

# All tests in sections 1-3 FAIL on the current draft because __init__
# hardcodes label_names instead of accepting them as arguments.
# """


def _make_geojson(features: list[dict], path: Path) -> Path:
    fc = {"type": "FeatureCollection", "features": features}
    path.write_text(json.dumps(fc))
    return path


def _feature(geom, name: str) -> dict:
    return {
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": {"name": name},
    }


def _mock_slide(w=10000, h=20000, xoff=500, yoff=300):
    slide = MagicMock()
    slide.dimensions = (w, h)
    props = {}
    if xoff is not None:
        props["openslide.bounds-x"] = str(xoff)
    if yoff is not None:
        props["openslide.bounds-y"] = str(yoff)
    slide.properties = props
    thumb = MagicMock()
    thumb.size = (8000, 16000)
    thumb.convert.return_value = thumb
    slide.get_thumbnail.return_value = thumb
    return slide


def _run_plot_overlay(ev, mock_openslide, mock_geoseries, mock_plt, slide):
    mock_openslide.return_value = slide
    captured_geoms = []

    def capture(geom_list):
        captured_geoms.append(geom_list[0])
        m = MagicMock()
        m.plot = MagicMock()
        return m

    mock_geoseries.side_effect = capture
    mock_plt.subplots.return_value = (MagicMock(), MagicMock())
    ev.plot_overlay(wsi_path="fake.mrxs")
    return captured_geoms


@pytest.fixture
def geojson_multi_label(tmp_path) -> Path:
    """Two non-overlapping boxes: 'tissue' at (0,0,10,10), 'stroma' at (20,20,30,30)."""
    return _make_geojson(
        [
            _feature(box(0, 0, 10, 10), "tissue"),
            _feature(box(20, 20, 30, 30), "stroma"),
        ],
        tmp_path / "multi_label.geojson",
    )


@pytest.fixture
def geojson_single_tissue(tmp_path) -> Path:
    return _make_geojson(
        [_feature(box(0, 0, 10, 10), "tissue")],
        tmp_path / "single_tissue.geojson",
    )


@pytest.fixture
def geojson_translated_tissue(tmp_path) -> Path:
    """Simulates inference output: box(0,0,10,10) shifted by (-500, -300)."""
    shifted = translate(box(0, 0, 10, 10), xoff=-500, yoff=-300)
    return _make_geojson(
        [_feature(shifted, "tissue")],
        tmp_path / "translated_tissue.geojson",
    )


@pytest.fixture(scope="session")
def panda_mask() -> Path:
    return Path(__file__).parent / "panda" / "train_label_masks" / "0001a_mask.tiff"


@pytest.fixture(scope="session")
def panda_pred(panda_mask: Path) -> Path:
    return panda_mask.parents[1] / "predictions" / "0001a_prediction.geojson"


@pytest.fixture(scope="session")
def mrxs_image() -> Path:
    return Path(__file__).parent / "mrxs" / "train_images" / "CMU-1-Saved-1_16.mrxs"


@pytest.fixture(scope="session")
def mrxs_label(mrxs_image: Path) -> Path:
    return mrxs_image.parents[1] / "train_labels" / f"{mrxs_image.stem}.geojson"


@pytest.fixture
def mrxs_pred_with_extra_region(tmp_path, mrxs_label) -> Path:
    """GT geojson with an extra box far outside tissue — forces IoU < 1."""
    extra = _feature(box(500000, 500000, 500100, 500100), "tissue")
    existing = json.loads(mrxs_label.read_text())
    existing["features"].append(extra)
    extra_path = tmp_path / "pred_with_extra.geojson"
    extra_path.write_text(json.dumps(existing))
    return extra_path


@pytest.fixture(params=["mrxs", "panda"])
def evaluator(request, mrxs_label, panda_mask, panda_pred) -> Evaluator:
    if request.param == "mrxs":
        return Evaluator(
            mask_gt=str(mrxs_label),
            mask_pred=str(mrxs_label),
            label_names_gt=["tissue"],
            label_names_pred=["tissue"],
        )
    return Evaluator(
        mask_gt=str(panda_mask),
        mask_pred=str(panda_pred),
        label_names_pred=["benign_tissue"],
    )


@pytest.mark.parametrize(
    "label_names, expected_area",
    [
        (["tissue"], 100.0),
        (["stroma"], 100.0),
        (["tissue", "stroma"], 200.0),
    ],
)
def test_load_geojson_geometry_filters_by_label(geojson_multi_label, label_names, expected_area):
    geom = load_geojson_geometry(geojson_multi_label, label_names=label_names)
    assert geom is not None
    assert geom.area == pytest.approx(expected_area)


@pytest.mark.parametrize("label_names", [["tumor"], []])
def test_load_geojson_geometry_returns_none_when_no_match(geojson_multi_label, label_names):
    assert load_geojson_geometry(geojson_multi_label, label_names=label_names) is None


def test_load_geojson_geometry_unions_all_when_label_names_is_none(geojson_multi_label):
    geom = load_geojson_geometry(geojson_multi_label, label_names=None)
    assert geom is not None
    assert geom.area == pytest.approx(200.0)


def test_load_geojson_geometry_warns_when_label_names_is_none(geojson_multi_label, caplog):
    with caplog.at_level(logging.WARNING, logger="vetr_ai.evaluator"):
        load_geojson_geometry(geojson_multi_label, label_names=None)
    assert any("label_names" in msg.lower() or "filter" in msg.lower() for msg in caplog.messages)


def test_evaluator_label_names_are_optional_in_signature():
    sig = inspect.signature(Evaluator.__init__)
    assert sig.parameters["label_names_gt"].default is None
    assert sig.parameters["label_names_pred"].default is None


def test_evaluator_filters_gt_by_label_names_gt(geojson_multi_label):
    ev = Evaluator(
        mask_gt=str(geojson_multi_label),
        mask_pred=str(geojson_multi_label),
        label_names_gt=["tissue"],
        label_names_pred=["tissue", "stroma"],
    )
    assert ev.poly_gt.area == pytest.approx(100.0)
    assert ev.poly_pred.area == pytest.approx(200.0)


def test_evaluator_filters_pred_by_label_names_pred(geojson_multi_label):
    ev = Evaluator(
        mask_gt=geojson_multi_label,
        mask_pred=geojson_multi_label,
        label_names_gt=["tissue", "stroma"],
        label_names_pred=["stroma"],
    )
    assert ev.poly_pred.area == pytest.approx(100.0)


def test_evaluator_unions_all_when_label_names_is_none(geojson_multi_label):
    ev = Evaluator(
        mask_gt=geojson_multi_label,
        mask_pred=geojson_multi_label,
        label_names_gt=None,
        label_names_pred=None,
    )
    assert ev.poly_gt.area == pytest.approx(200.0)
    assert ev.poly_pred.area == pytest.approx(200.0)


def test_evaluator_warns_when_label_names_gt_is_none_and_gt_is_geojson(
    geojson_single_tissue, caplog
):
    with caplog.at_level(logging.WARNING, logger="vetr_ai.evaluator"):
        Evaluator(
            mask_gt=geojson_single_tissue,
            mask_pred=geojson_single_tissue,
            label_names_gt=None,
            label_names_pred=["tissue"],
        )
    assert any("label_names" in m.lower() or "filter" in m.lower() for m in caplog.messages)


@patch("openslide.OpenSlide")
@patch("geopandas.GeoSeries")
@patch("vetr_ai.evaluator.evaluator.plt")
def test_plot_overlay_translates_pred_centroid_back_when_offset_present(
    mock_plt, mock_geoseries, mock_openslide, geojson_translated_tissue, tmp_path
):
    """
    pred saved with (-500,-300) shift. plot_overlay must apply (+500,+300).
    GT box(0,0,10,10) centroid=(5,5). After correction+scale (down=1.25) → (4,4).
    """
    gt_path = tmp_path / "gt.geojson"
    _make_geojson([_feature(box(0, 0, 10, 10), "tissue")], gt_path)
    ev = Evaluator(
        mask_gt=gt_path,
        mask_pred=geojson_translated_tissue,
        label_names_gt=["tissue"],
        label_names_pred=["tissue"],
    )
    captured = _run_plot_overlay(
        ev, mock_openslide, mock_geoseries, mock_plt, _mock_slide(xoff=500, yoff=300)
    )

    expected_centroid_xy = pytest.approx(4.0, abs=1.0)
    assert captured[1].centroid.x == expected_centroid_xy
    assert captured[1].centroid.y == expected_centroid_xy


@patch("openslide.OpenSlide")
@patch("geopandas.GeoSeries")
@patch("vetr_ai.evaluator.evaluator.plt")
def test_plot_overlay_does_not_translate_when_bounds_properties_absent(
    mock_plt, mock_geoseries, mock_openslide, geojson_single_tissue
):
    ev = Evaluator(
        mask_gt=geojson_single_tissue,
        mask_pred=geojson_single_tissue,
        label_names_gt=["tissue"],
        label_names_pred=["tissue"],
    )
    captured = _run_plot_overlay(
        ev, mock_openslide, mock_geoseries, mock_plt, _mock_slide(xoff=None, yoff=None)
    )

    expected_centroid_xy = pytest.approx(4.0, abs=0.1)
    assert captured[0].centroid.x == expected_centroid_xy
    assert captured[0].centroid.y == expected_centroid_xy


@patch("openslide.OpenSlide")
@patch("geopandas.GeoSeries")
@patch("vetr_ai.evaluator.evaluator.plt")
def test_plot_overlay_applies_offset_to_both_gt_and_pred(
    mock_plt, mock_geoseries, mock_openslide, tmp_path
):
    """Both GT and pred must receive the same offset translation."""
    gt_path = tmp_path / "gt.geojson"
    pred_path = tmp_path / "pred.geojson"
    _make_geojson([_feature(box(0, 0, 10, 10), "tissue")], gt_path)
    _make_geojson([_feature(box(0, 0, 10, 10), "tissue")], pred_path)
    ev = Evaluator(
        mask_gt=gt_path, mask_pred=pred_path, label_names_gt=["tissue"], label_names_pred=["tissue"]
    )
    captured = _run_plot_overlay(
        ev, mock_openslide, mock_geoseries, mock_plt, _mock_slide(xoff=500, yoff=300)
    )

    for geom in captured:
        assert geom.centroid.x == pytest.approx((5 + 500) / 1.25, abs=0.1)
        assert geom.centroid.y == pytest.approx((5 + 300) / 1.25, abs=0.1)


def test_iou_between_zero_and_one(evaluator):
    assert 0.0 < evaluator.calculate_IoU() <= 1.0


def test_dice_between_zero_and_one(evaluator):
    assert 0.0 < evaluator.calculate_DICE() <= 1.0


def test_iou_less_than_one_when_pred_has_extra_region(mrxs_label, mrxs_pred_with_extra_region):
    ev = Evaluator(
        mask_gt=mrxs_label,
        mask_pred=mrxs_pred_with_extra_region,
        label_names_gt=["tissue"],
        label_names_pred=["tissue"],
    )
    assert 0.0 < ev.calculate_IoU() < 1.0


def test_dice_less_than_one_when_pred_has_extra_region(mrxs_label, mrxs_pred_with_extra_region):
    ev = Evaluator(
        mask_gt=mrxs_label,
        mask_pred=mrxs_pred_with_extra_region,
        label_names_gt=["tissue"],
        label_names_pred=["tissue"],
    )
    assert 0.0 < ev.calculate_DICE() < 1.0


def test_plot_overlay_saves_png(tmp_path, mrxs_image, mrxs_label):
    ev = Evaluator(
        mask_gt=mrxs_label,
        mask_pred=mrxs_label,
        label_names_gt=["tissue"],
        label_names_pred=["tissue"],
    )
    ev.plot_overlay(wsi_path=str(mrxs_image), out_path=str(tmp_path))
    out_file = tmp_path / "segmentation_overlay.png"
    assert out_file.exists()
    assert out_file.stat().st_size > 0
