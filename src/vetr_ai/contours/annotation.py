"""
Abstraction for annotation objects.

They can be used either for segmentation (`Segmentation`) or detection (`BoundingBox`).
"""

import numpy as np
import shapely


class Segmentation:
    """
    2D segmentation contour.

    Useful when plotting contours on top of masks.
    The coordinate system of `Segmentation` is centered around the pixel,
    e.g.: the contour of the top-left pixel (0, 0) of a mask would
    go from -0.5 to 0.5.
    """

    def __init__(self, polygon: shapely.Polygon):
        self.polygon: shapely.Polygon = polygon
        """Two-dimensional contour polygon."""

    @staticmethod
    def _check_array_shape(array: np.ndarray):
        """Check if the shape of the contour array is valid."""
        if array.ndim != 2:
            raise ValueError(
                "Only two-dimensional arrays of shape (num_vertices, 2) are supported."
            )
        if array.shape[1] != 2:
            raise ValueError("Only arrays of shape (num_vertices, 2) are supported.")

    @classmethod
    def from_array(cls, array: np.ndarray):
        """
        Generate segmentation from a `np.array`.

        Args:
            array (np.ndarray): Contour array of shape (num_vertices, 2).
                Each vertex coordinate is in the form (x, y).
        """
        cls._check_array_shape(array)
        return cls(shapely.Polygon(array))

    @property
    def array(self) -> np.ndarray:
        """
        Contour array of shape (num_vertices, 2).

        Each vertex coordinate is in the form (x, y).
        """
        return np.asarray(self.polygon.exterior.xy).T
