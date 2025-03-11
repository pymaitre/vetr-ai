"""Utility functions for test modules."""

from pathlib import Path

from openslide import open_slide, OpenSlide

TEST_IMAGES_DIR = Path(__file__).parent / "contours"


def read_test_slide(image_number: int) -> OpenSlide:
    return open_slide(TEST_IMAGES_DIR / f"test{image_number}.tiff")
