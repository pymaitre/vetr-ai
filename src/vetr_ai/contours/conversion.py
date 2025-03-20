"""Contour conversion from large masks."""

from typing import Optional, Union

import numpy as np
from openslide import OpenSlide
import skimage.measure
from shapely.ops import unary_union
import shapely

from vetr_ai.utils import get_mask_array_from_slide_region


def get_contours_from_mask(mask: np.ndarray) -> list[np.ndarray]:
    """
    Obtain a list of closed contours inside the mask array.

    The mask is padded with zeros for one pixel in each direction
    to close contours at the boundaries.
    :param mask: Mask array from which to find contours, of shape
        (image_height, image_width).
    :type mask: np.ndarray
    :return: List of closed contours. Each contour is a numpy array
        of vertices of shape (num_vertices, 2). Each vertex coordinate
        is in the form (x, y).
    :rtype: list[np.ndarray]
    """
    mask_padding_size = (1, 1)
    polygons = tuple(
        np.flip(np.concatenate((poly, [poly[0]])), axis=1) - mask_padding_size
        for poly in skimage.measure.find_contours(np.pad(mask, mask_padding_size))
    )
    polygons = [np.concatenate((poly, [polygons[0][0]]), axis=0) for poly in polygons]
    if polygons:
        polygons = [np.concatenate(polygons, axis=0)]
    return polygons


def get_polygons_from_contours(
    contours: list[np.ndarray],
) -> list[Union[shapely.Polygon, shapely.MultiPolygon]]:
    contour_polygons = []
    for c in contours:
        poly = shapely.Polygon(c)
        if poly.is_valid:
            contour_polygons.append(poly)
            continue
        contour_polygons.extend(
            [
                x
                for x in shapely.make_valid(poly).geoms
                if isinstance(x, (shapely.Polygon, shapely.MultiPolygon))
            ]
        )
    return contour_polygons


def get_multipolygon_from_contours(contours: list[np.ndarray]) -> shapely.MultiPolygon:
    contour_polygons = get_polygons_from_contours(contours)
    contour_union = unary_union(contour_polygons)
    if isinstance(contour_union, shapely.Polygon):
        contour_union = shapely.MultiPolygon([contour_union])
    return contour_union


def get_multipolygon_from_mask_slide(
    slide: OpenSlide,
    tile_size: int = 512,
    threshold: int = 1,
    origin: tuple[int, int] = (0, 0),
    size: Optional[tuple[int, int]] = None,
) -> shapely.MultiPolygon:
    """Generate contours from an Openslide slide."""
    contours = []
    if size is None:
        image_size = slide.level_dimensions[0]
    else:
        image_size = [(origin[0] + size[0]), (origin[1] + size[1])]

    for i in range(origin[0], image_size[0], tile_size):
        for j in range(origin[1], image_size[1], tile_size):
            extra_left = 0 if i == origin[0] else 1
            extra_up = 0 if j == origin[1] else 1
            tile_origin = (i - extra_left, j - extra_up)
            tile_mask = get_mask_array_from_slide_region(
                slide, (*tile_origin, tile_size + 1, tile_size + 1)
            )
            tile_mask = (tile_mask >= threshold).astype(np.uint8)
            polygons = get_contours_from_mask(tile_mask)
            contours.extend([p + tile_origin - origin for p in polygons])
    return get_multipolygon_from_contours(contours)


def get_multipolygon_from_mask_array(
    mask: np.ndarray,
    tile_size: int = 512,
    threshold: int = 1,
    origin: tuple[int, int] = (0, 0),
    size: Optional[tuple[int, int]] = None,
) -> shapely.MultiPolygon:
    """Generate contours from a numpy array."""
    contours = []
    if size is None:
        image_size = mask.shape[::-1]
    else:
        image_size = [(origin[0] + size[0]), (origin[1] + size[1])]

    mask = (mask >= threshold).astype(np.uint8)

    for i in range(origin[0], image_size[0], tile_size):
        for j in range(origin[1], image_size[1], tile_size):
            extra_left = 0 if i == origin[0] else 1
            extra_up = 0 if j == origin[1] else 1
            tile_origin = (i - extra_left, j - extra_up)
            tile_mask = mask[
                tile_origin[1] : tile_origin[1] + tile_size + 1,
                tile_origin[0] : tile_origin[0] + tile_size + 1,
            ]
            polygons = get_contours_from_mask(tile_mask)
            contours.extend([p + tile_origin - origin for p in polygons])
    return get_multipolygon_from_contours(contours)


def get_external_contours_from_multipolygon(multipolygon: shapely.MultiPolygon) -> list[np.ndarray]:
    """
    Generate a list of contours for external perimeters of the multipolygon.

    :param multipolygon:
    :type multipolygon: shapely.MultiPolygon
    :return: List of contour arrays (one for each polygon). Each array has a shape (number_of_points, 2),
        containing xy tuples for each point.
    :rtype: list[np.ndarray]
    """
    external_contours = []
    for perimeter in [poly.exterior.coords.xy for poly in multipolygon.geoms]:
        external_contours.append(np.asarray(perimeter).T)
    return external_contours


def get_hole_contours_from_multipolygon(multipolygon: shapely.MultiPolygon) -> list[np.ndarray]:
    """
    Generate a list of contours for hole perimeters of the multipolygon.

    :param multipolygon:
    :type multipolygon: shapely.MultiPolygon
    :return: List of contour arrays (one for each polygon). Each array has a shape (number_of_points, 2),
        containing xy tuples for each point.
    :rtype: list[np.ndarray]
    """
    hole_contours = []
    for poly in multipolygon.geoms:
        for perimeter in [hole.coords.xy for hole in poly.interiors]:
            hole_contours.append(np.asarray(perimeter).T)
    return hole_contours


def get_contours_from_multipolygon(multipolygon: shapely.MultiPolygon) -> list[np.ndarray]:
    """
    Generate a list of contours for external perimeters and holes of the multipolygon.

    :param multipolygon:
    :type multipolygon: shapely.MultiPolygon
    :return: List of contour arrays (one for each polygon). Each array has a shape (number_of_points, 2),
        containing xy tuples for each point.
    :rtype: list[np.ndarray]
    """
    return get_external_contours_from_multipolygon(
        multipolygon
    ) + get_hole_contours_from_multipolygon(multipolygon)
