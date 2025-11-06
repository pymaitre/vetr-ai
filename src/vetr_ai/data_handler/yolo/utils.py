"""Utility functions specific for Yolo datasets."""

import numpy as np

from vetr_ai.contours import Segmentation


def yolo_label(class_label: int, label: np.ndarray) -> str:
    """
    Label for Yolo in segmentation tasks.

    Label structure: ``<class_identifier> <x_0> <y_0> <x_1> <y_1> ...``,
    where ``x_i`` and ``y_i`` represent the perimeter of the contour.
    """
    coords = " ".join([str(x) for x in label])
    return f"{class_label} {coords}"


def normalize_label(label: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """
    Rescale label coordinates dividing them by the image size.

    Yolo requires labels to be in the range [0, 1].
    """
    return (label.reshape((-1, 2)) / image_size).ravel()


def get_bounding_box_from_contour(contour: np.ndarray) -> np.ndarray:
    """
    Compute the bounding box coordinates for the contour.

    Returned values are not normalized.

    Args:
        contour (np.ndarray): Array with (x,y) coordinates of vertices,
            of shape (num_points, 2).
    Returns:
        np.ndarray:  Array of shape (4,) containing:
            - x centre of the bb
            - y centre of the bb
            - width
            - height
    """
    min_coord = contour.min(axis=0)
    max_coord = contour.max(axis=0)
    centre = (max_coord + min_coord) / 2
    size = max_coord - min_coord
    return np.concatenate((centre, size))


def flatten_contour(contour: np.ndarray) -> np.ndarray:
    """Flatten contour perimeter for saving it in txt format."""
    return contour.ravel()


def translate_segmentation(segmentation: Segmentation) -> Segmentation:
    """
    YOLO label coordinates require to start for the top-left of the pixel.

    For example: the segmentation of the top left pixel is between
    (-0.5, -0.5) and (0.5, 0.5). YOLO requires it to be between
    (0, 0) and (1, 1).

    Args:
        segmentation (Segmentation): Segmentation to be converted.

    Returns:
        Segmentation: Regmentation shifted by 0.5 to the bottom-right.
    """
    return segmentation.translate(0.5, 0.5)
