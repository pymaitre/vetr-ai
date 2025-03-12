"""Functions used during dataset preprocessing."""

import numpy as np


def pad(image: np.ndarray, fill_value: int) -> np.ndarray:
    """
    Pad the image/label with white/empty pixels to make it square.

    The array is expanded along the shortest axis.
    Images are three dimensional and are filled with white pixels.
    Labels are two dimensional and are filled with zero pixels.
    :param image: Image to be padded, with two possible shapes:
        - (height, width, color_channels)
        - (height, width)
    :type image: np.ndarray
    :param fill_value: Fill value for the padding.
    :type fill_value: int
    :returns: Padded array, with two possible shapes (with height==width):
        - (height, width, color_channels)
        - (height, width)
    :rtype: np.ndarray
    """
    shortest_dim = min(image.shape[:2])
    longest_dim = max(image.shape[:2])
    pad_size = longest_dim - shortest_dim
    npad = [(0, 0)] * image.ndim
    npad[np.argmin(image.shape[:2])] = (0, pad_size)
    return np.pad(image, pad_width=npad, mode="constant", constant_values=fill_value)
