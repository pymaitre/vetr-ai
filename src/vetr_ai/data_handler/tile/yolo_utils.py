import numpy as np


def yolo_label(class_label: int, label: np.ndarray) -> str:
    coords = " ".join([str(x) for x in label])
    return f"{class_label} {coords}"


def normalize_label(label: np.ndarray, image_size: tuple[int, int]):
    return (label.reshape((-1, 2)) / image_size).ravel()


def get_bounding_box_from_contour(contour: np.ndarray) -> np.ndarray:
    """Compute the bounding box coordinates for the contour.

    Returned values are not normalized.

    :param contour: Array with (x,y) coordinates of vertices,
        of shape (num_points, 2).
    :type contour: np.ndarray
    :return: Array of shape (4,) containing:
        - x centre of the bb
        - y centre of the bb
        - width
        - height
    :rtype: np.ndarray
    """
    min_coord = contour.min(axis=0)
    max_coord = contour.max(axis=0)
    centre = (max_coord + min_coord) / 2
    size = max_coord - min_coord
    return np.concatenate((centre, size))


def flatten_contour(contour: np.ndarray) -> np.ndarray:
    return contour.ravel()
