"""
Abstraction for annotation objects.

They can be used either for segmentation (`Segmentation`) or detection (`BoundingBox`).
"""

from __future__ import annotations

import copy

import numpy as np
import shapely
from shapely.affinity import translate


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

        The resulting polygon can be automatically re-oriented in
        counter-clockwise orientation.

        Args:
            array (np.ndarray): Contour array of shape (num_vertices, 2).
                Each vertex coordinate is in the form (x, y).
        """
        cls._check_array_shape(array)
        return cls(shapely.orient_polygons(shapely.Polygon(array)))

    @property
    def array(self) -> np.ndarray:
        """
        Contour array of shape (num_vertices, 2).

        Each vertex coordinate is in the form (x, y).
        Polygon holes are concatenated to the exterior perimeter (clockwise).
        """
        return np.concatenate(
            [
                np.asarray(self.polygon.exterior.xy).T,
                *[np.asarray(hole.coords) for hole in self.polygon.interiors],
            ],
        )

    def concatenate(self, segmentation: Segmentation) -> Segmentation:
        """
        Concatenate two segmentations.

        Args:
            segmentation (Segmentation): Other valid segmentation to be
                added to the current one.

        Returns:
            Segmentation: Single polygon consisting of the second polygon
            connected to the first one with two segments connecting
            the first points of each polygon.
        """
        if self.is_empty:
            return segmentation.copy()
        if segmentation.is_empty:
            return self.copy()
        self_order = -1 if self.within(segmentation) else 1
        segmentation_order = -1 if segmentation.within(self) else 1
        other_polygon_coordinates = np.concatenate(
            (segmentation.array[::segmentation_order], [self.array[0]]), axis=0
        )
        concatenated_coordinates = np.concatenate(
            (self.array[::self_order], other_polygon_coordinates), axis=0
        )
        return Segmentation.from_array(concatenated_coordinates)

    def translate(self, xoff: float = 0.0, yoff: float = 0.0) -> Segmentation:
        """
        Translate the segmentation.

        Args:
            xoff (float): Translation offset along the x axis.
            yoff (float): Translation offset along the y axis.

        Returns:
            Segmentation: Translated segmentation.
        """
        return Segmentation(translate(self.polygon, xoff=xoff, yoff=yoff))

    def within(self, other: Segmentation) -> bool:
        """
        Return `True` if the segmentation is fully within the other.

        Args:
            other (Segmentation): Segmentation used as comparison.

        Returns:
            bool: Return True if the segmentation is completely inside the other.

            A is within B if no points of A lie in the exterior of B and
            at least one point of the interior of A lies in the interior of B.
        """
        return self.polygon.within(other=other.polygon)

    @property
    def is_empty(self) -> bool:
        """
        `True` if the polygon is empty, otherwise `False`.

        For more information refer to the documentation of
        `shapely.Polygon.is_empty`.
        """
        return self.polygon.is_empty

    def copy(self) -> Segmentation:
        """Return a (shallow) copy of the object."""
        return copy.copy(self)
