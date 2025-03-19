"""Script for generating images used for testing."""

from pathlib import Path

import numpy as np
from PIL import Image

SAVE_PATH = Path(__file__).parent / "contours"


def generate_top_left_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, :8, 0] = 1
    Image.fromarray(img, mode="RGB").save(SAVE_PATH / "test0.tiff")


def generate_bottom_left_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[-4:, :8, 0] = 1
    Image.fromarray(img, mode="RGB").save(SAVE_PATH / "test1.tiff")


def generate_top_right_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, -8:, 0] = 1
    Image.fromarray(img, mode="RGB").save(SAVE_PATH / "test2.tiff")


def generate_top_right_central_square_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, -8:, 0] = 1
    img[10:14, 5:9, 0] = 1
    Image.fromarray(img, mode="RGB").save(SAVE_PATH / "test3.tiff")


def generate_top_right_central_l_mask():
    image_shape = (40, 20, 3)
    img = np.zeros(image_shape, dtype=np.uint8)
    img[:4, -8:, 0] = 1
    img[12:14, 5:9, 0] = 1
    img[8:12, 5:6, 0] = 1
    Image.fromarray(img, mode="RGB").save(SAVE_PATH / "test4.tiff")


def generate_colormap_image_for_prediction():
    image_shape = (225, 120, 3)
    x = np.linspace(0, 255, image_shape[0])
    y = np.linspace(0, 255, image_shape[1])
    img = np.zeros(image_shape, dtype=np.uint8)
    for i in range(image_shape[0]):
        for j in range(image_shape[1]):
            img[i, j, :] = [x[i], y[j], 0]
    Image.fromarray(img, mode="RGB").save(SAVE_PATH / "test5.tiff")


def main():
    generate_top_left_mask()
    generate_bottom_left_mask()
    generate_top_right_mask()
    generate_top_right_central_square_mask()
    generate_top_right_central_l_mask()
    generate_colormap_image_for_prediction()


if __name__ == "__main__":
    main()
