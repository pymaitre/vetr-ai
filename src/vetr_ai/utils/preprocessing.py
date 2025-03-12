"""Functions used during dataset preprocessing."""

import numpy as np


def pad(image: np.ndarray, fill_value: int) -> np.ndarray:
    """
    Pad the label with white pixels to make it square, return the padded image as np.ndarray.

    :param image: path to clean the tree
    :type image: np.ndarray
    :param fill_value: path to clean the tree
    :type fill_value: int
    """
    shortest_dim = min(image.shape[-2:])
    longest_dim = max(image.shape[-2:])
    pad_size = longest_dim - shortest_dim
    npad = [(0, 0)] * image.ndim
    npad[-2 + np.argmin(image.shape[-2:])] = (0, pad_size)
    return np.pad(image, pad_width=npad, mode="constant", constant_values=fill_value)
