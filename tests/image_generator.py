"""Script for generating images used for testing."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
import tifffile
from PIL import Image

from vetr_ai.contours import Segmentation

SAVE_PATH = Path(__file__).parent / "contours"


def draw_segmentation_around_square(left_x: int, top_y: int, size: int) -> Segmentation:
    """Generate a Segmentation around a square mask."""
    right_x = left_x + size - 1
    bottom_y = top_y + size - 1
    contour = [(x, top_y - 0.5) for x in range(left_x, right_x + 1)]
    contour.extend([(right_x + 0.5, y) for y in range(top_y, bottom_y + 1)])
    contour.extend([(x, bottom_y + 0.5) for x in range(right_x, left_x - 1, -1)])
    contour.extend([(left_x - 0.5, y) for y in range(bottom_y, top_y - 1, -1)])
    return Segmentation.from_array(np.asarray(contour), class_id=0)


def generate_top_left_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, :8, 0] = 1
    Image.fromarray(img).save(SAVE_PATH / "test0.tiff")


def generate_bottom_left_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[-4:, :8, 0] = 1
    Image.fromarray(img).save(SAVE_PATH / "test1.tiff")


def generate_top_right_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, -8:, 0] = 1
    Image.fromarray(img).save(SAVE_PATH / "test2.tiff")


def generate_top_right_central_square_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, -8:, 0] = 1
    img[10:14, 5:9, 0] = 1
    Image.fromarray(img).save(SAVE_PATH / "test3.tiff")


def generate_top_right_central_l_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, -8:, 0] = 1
    img[12:14, 5:9, 0] = 1
    img[8:12, 5:6, 0] = 1
    Image.fromarray(img).save(SAVE_PATH / "test4.tiff")


def to_pyramidal(image_array, file_path):
    input_image_mpp = 0.25
    subsamplings = (1, 2)
    with tifffile.TiffWriter(file_path, bigtiff=True) as outtif:
        options = dict(
            photometric="rgb",
            tile=(32, 32),
            metadata={},
        )

        # Convert mpp to pixels per centimeters
        base_res = int(1 / input_image_mpp * 10_000)

        for i, subsampling in enumerate(subsamplings):

            this_res = base_res / subsampling
            kwargs = {}
            if i == 0:
                kwargs["subifds"] = len(subsamplings) - 1
            else:
                kwargs["subfiletype"] = 1
                pass
            outtif.write(
                image_array[::subsampling, ::subsampling],
                subfiletype=1,
                subifds=None,
                compression=None,
                resolution=(this_res, this_res),
                resolutionunit="CENTIMETER",
                **options,
                dtype=np.uint8,
            )


def generate_test_panda_set():
    panda_dir = Path(__file__).parent / "panda"
    np.random.seed(0)

    # patient 1: good
    patient_id = "0001a"
    img = np.random.randint(0, 256, (20, 25, 3), dtype=np.uint8)
    Image.fromarray(img).save(panda_dir / "train_images" / f"{patient_id}.tiff")
    mask = np.zeros_like(img, dtype=np.uint8)
    large_area = 10
    medium_area = 6
    small_area = 2
    mask[5 : 5 + large_area, 4 : 4 + large_area, 0] = 1
    mask[7 : 7 + medium_area, 5 : 5 + medium_area, 0] = 0
    mask[9 : 9 + small_area, 8 : 8 + small_area, 0] = 1
    mask[2, 3, 0] = 1
    Image.fromarray(mask).save(panda_dir / "train_label_masks" / f"{patient_id}_mask.tiff")
    # geojson contour of the mask
    external_poly = shapely.Polygon(
        draw_segmentation_around_square(4, 5, large_area).array,
        holes=[
            draw_segmentation_around_square(5, 7, medium_area).array,
        ],
    )
    internal_poly = shapely.Polygon(
        draw_segmentation_around_square(8, 9, small_area).array,
    )
    isolated_poly = shapely.Polygon(
        draw_segmentation_around_square(3, 2, 1).array,
    )
    data = {
        "name": ["tissue", "tissue", "tissue"],
        "geometry": [external_poly, internal_poly, isolated_poly],
    }
    gpd.GeoDataFrame(data).to_file(panda_dir / "train_labels" / f"{patient_id}.geojson")

    # patient 2: label_mask has a different shape
    patient_id = "0002b"
    img = np.random.randint(0, 256, (20, 25, 3), dtype=np.uint8)
    Image.fromarray(img).save(panda_dir / "train_images" / f"{patient_id}.tiff")
    mask = np.random.randint(0, 5, (20, 24, 3), dtype=np.uint8)
    mask[:, :, 1:] = 0
    Image.fromarray(mask).save(panda_dir / "train_label_masks" / f"{patient_id}_mask.tiff")

    # patient 3: no label_mask
    patient_id = "0003c"
    img = np.random.randint(0, 256, (20, 25, 3), dtype=np.uint8)
    Image.fromarray(img).save(panda_dir / "train_images" / f"{patient_id}.tiff")

    # patient 5: good, segmentation has a hole
    patient_id = "0005a"
    other_patient_id = "0006a"
    img = np.random.randint(0, 256, (20, 25, 3), dtype=np.uint8)
    Image.fromarray(img).save(panda_dir / "train_images" / f"{patient_id}.tiff")
    to_pyramidal(img, panda_dir / "train_images" / f"{other_patient_id}.tiff")
    mask = np.zeros_like(img, dtype=np.uint8)
    large_area = 10
    medium_area = 6
    small_area = 2
    mask[5 : 5 + large_area, 4 : 4 + large_area, 0] = 1
    mask[7 : 7 + medium_area, 5 : 5 + medium_area, 0] = 0
    mask[9 : 9 + small_area, 8 : 8 + small_area, 0] = 1
    Image.fromarray(mask).save(panda_dir / "train_label_masks" / f"{patient_id}_mask.tiff")
    to_pyramidal(mask, panda_dir / "train_label_masks" / f"{other_patient_id}_mask.tiff")
    # geojson contour of the mask
    external_poly = shapely.Polygon(
        draw_segmentation_around_square(4, 5, large_area).array,
        holes=[
            draw_segmentation_around_square(5, 7, medium_area).array,
        ],
    )
    internal_poly = shapely.Polygon(
        draw_segmentation_around_square(8, 9, small_area).array,
    )
    data = {
        "name": ["tissue", "tissue"],
        "geometry": [external_poly, internal_poly],
    }
    gpd.GeoDataFrame(data).to_file(panda_dir / "train_labels" / f"{patient_id}.geojson")
    gpd.GeoDataFrame(data).to_file(panda_dir / "train_labels" / f"{other_patient_id}.geojson")


def generate_colormap_image_for_prediction():
    image_shape = (225, 120, 3)
    x = np.linspace(0, 255, image_shape[0])
    y = np.linspace(0, 255, image_shape[1])
    img = np.zeros(image_shape, dtype=np.uint8)
    for i in range(image_shape[0]):
        for j in range(image_shape[1]):
            img[i, j, :] = [x[i], y[j], 0]
    file_path = SAVE_PATH / "test5.tiff"
    input_image_mpp = 0.25
    subsamplings = (1,)
    with tifffile.TiffWriter(file_path, bigtiff=True) as outtif:
        options = dict(
            photometric="rgb",
            tile=(32, 32),
            metadata={},
        )

        # Convert mpp to pixels per centimeters
        base_res = int(1 / input_image_mpp * 10_000)

        for i, subsampling in enumerate(subsamplings):

            this_res = base_res / subsampling
            kwargs = {}
            if i == 0:
                kwargs["subifds"] = len(subsamplings) - 1
            else:
                kwargs["subfiletype"] = 1
                pass
            outtif.write(
                img[::subsampling, ::subsampling],
                subfiletype=1,
                subifds=None,
                compression=None,
                resolution=(this_res, this_res),
                resolutionunit="CENTIMETER",
                **options,
                dtype=np.uint8,
            )


def generate_pyramidal_mask(magnification: int, image_number: int, save_path: Path = SAVE_PATH):
    image_array = np.zeros((128, 256, 3), dtype=np.uint8)
    image_array[40:60, 52:72, :] = 255  # create a square mask
    input_image_mpp = 0.25
    subsamplings = (1, magnification)
    file_path = save_path / f"test{image_number}.tiff"
    with tifffile.TiffWriter(file_path, bigtiff=True) as outtif:
        options = dict(
            photometric="rgb",
            tile=(32, 32),
            metadata={},
        )

        # Convert mpp to pixels per centimeters
        base_res = int(1 / input_image_mpp * 10_000)

        for i, subsampling in enumerate(subsamplings):

            this_res = base_res / subsampling
            kwargs = {}
            if i == 0:
                kwargs["subifds"] = len(subsamplings) - 1
            else:
                kwargs["subfiletype"] = 1
                pass
            outtif.write(
                image_array[::subsampling, ::subsampling],
                subfiletype=1,
                subifds=None,
                compression=None,
                resolution=(this_res, this_res),
                resolutionunit="CENTIMETER",
                **options,
                dtype=np.uint8,
            )


def main():
    generate_top_left_mask()
    generate_bottom_left_mask()
    generate_top_right_mask()
    generate_top_right_central_square_mask()
    generate_top_right_central_l_mask()
    generate_test_panda_set()
    generate_colormap_image_for_prediction()
    generate_pyramidal_mask(magnification=2, image_number=6)
    generate_pyramidal_mask(magnification=4, image_number=7)


if __name__ == "__main__":
    main()
