"""Script for generating images used for testing."""

from pathlib import Path

import numpy as np
from PIL import Image

SAVE_PATH = Path(__file__).parent / "contours"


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
    img = np.random.randint(0, 256, (20, 25, 3), dtype=np.uint8)
    Image.fromarray(img).save(panda_dir / "train_images" / f"{patient_id}.tiff")
    mask = np.zeros_like(img, dtype=np.uint8)
    large_area = 10
    medium_area = 6
    small_area = 2
    mask[5 : 5 + large_area, 4 : 4 + large_area, 0] = 1
    mask[7 : 7 + medium_area, 5 : 5 + medium_area, 0] = 0
    mask[9 : 9 + small_area, 8 : 8 + small_area, 0] = 1
    Image.fromarray(mask).save(panda_dir / "train_label_masks" / f"{patient_id}_mask.tiff")


def generate_colormap_image_for_prediction():
    image_shape = (225, 120, 3)
    x = np.linspace(0, 255, image_shape[0])
    y = np.linspace(0, 255, image_shape[1])
    img = np.zeros(image_shape, dtype=np.uint8)
    for i in range(image_shape[0]):
        for j in range(image_shape[1]):
            img[i, j, :] = [x[i], y[j], 0]
    Image.fromarray(img).save(SAVE_PATH / "test5.tiff")


def main():
    generate_top_left_mask()
    generate_bottom_left_mask()
    generate_top_right_mask()
    generate_top_right_central_square_mask()
    generate_top_right_central_l_mask()
    generate_test_panda_set()
    generate_colormap_image_for_prediction()


if __name__ == "__main__":
    main()
