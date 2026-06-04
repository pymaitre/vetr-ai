"""Contour conversion from large masks."""

from typing import Optional, Union

import geopandas
import numpy as np
import shapely
import skimage.measure
from openslide import OpenSlide
from shapely.ops import unary_union

from vetr_ai.contours import Segmentation
from vetr_ai.utils import get_mask_array_from_slide_region


# TODO: rewrite methods for multipolygon in a more atomical way: decompose the operations on a single polygon then call it iteratevely for each polygon
def get_connected_segmentation_from_mask(
    mask: np.ndarray, class_id: int, area_threshold: float = 0
) -> Segmentation:
    """
    Obtain a connected segmentation contour inside the mask array.

    The mask is padded with zeros for one pixel in each direction
    to close contours at the boundaries.

    Args:
        mask (np.ndarray): Mask array from which to find contours, of shape
            (image_height, image_width).
        area_threshold (float): Skip segmentations with area smaller than
            the threshold (number of pixels). Defaults to ``0``: keep all segmentations.
            Area values are computed by ``shapely``.

    Returns:
        Segmentation: Single segmentation connecting all closed contours.
    """
    segmentations = get_segmentations_from_mask(mask, class_id=class_id)
    concatenated_segmentation = Segmentation(shapely.Polygon(), class_id=class_id)
    for seg in segmentations:
        if seg.polygon.area >= area_threshold:
            concatenated_segmentation = concatenated_segmentation.concatenate(seg)
    return concatenated_segmentation


def get_segmentations_from_mask(
    mask: np.ndarray, class_id: int, top_left_padding: int = 1, bottom_right_padding: int = 1
) -> list[Segmentation]:
    """
    Obtain a list of `Segmentation` objects inside the mask array.

    The mask is padded with zeros for one pixel in each direction
    to close contours at the boundaries.

    Args:
        mask (np.ndarray): Mask array from which to find contours, of shape
            (image_height, image_width).
        top_left_padding (int): Number of pixel added as padding
            on the top and left of the mask to close segmentations
            on the edges. A value of at least 1 should be used.
        bottom_right_padding (int): Number of pixel added as padding
            on the bottom and right of the mask to close segmentations
            on the edges. A value of at least 1 should be used.

    Returns:
        list[Segmentation]: List of segmentation contours.
    """
    return [
        Segmentation.from_array(np.flip(poly, axis=1) - top_left_padding, class_id=class_id)
        for poly in skimage.measure.find_contours(
            np.pad(mask, (top_left_padding, bottom_right_padding))
        )
    ]


def get_polygons_from_contours(
    contours: list[np.ndarray],
) -> list[Union[shapely.Polygon, shapely.MultiPolygon]]:
    """
    Generate a list of polygons from contour perimeters.

    Args:
        contours (list[np.ndarray]): list of numpy arrays representing
            each contour perimeter. Each contour is a numpy array of vertices of shape
            (num_vertices, 2). Each vertex coordinate is in the form (x, y).

    Returns:
        list[shapely.Polygon|shapely.MultiPolygon]: List of polygons generated from the contour.
    """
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
    """
    Generate a ``shapely.MultiPolygon`` for a contour.

    Args:
        contours (list[np.ndarray]): list of numpy arrays representing
            each contour perimeter. Each contour is a numpy array of vertices of shape
            (num_vertices, 2). Each vertex coordinate is in the form (x, y).

    Returns:
        shapely.MultiPolygon: Multipolygon representing the provided contour.
    """
    contour_polygons = get_polygons_from_contours(contours)
    contour_union = unary_union(contour_polygons)
    if isinstance(contour_union, shapely.Polygon):
        contour_union = shapely.MultiPolygon([contour_union])
    return contour_union


def get_multipolygon_from_mask_slide(
    slide: OpenSlide,
    class_id: int,
    tile_size: int = 512,
    threshold: int = 1,
    origin: tuple[int, int] = (0, 0),
    size: Optional[tuple[int, int]] = None,
) -> shapely.MultiPolygon:
    """
    Generate contours from an Openslide slide.

    Args:
        slide (OpenSlide): Slide representing the segmentation mask.
        tile_size (int): Size of the sliding tile.
        threshold (int): Threshold value when selecting the contour.
            As an example, if 0 segments the background, 1 segments tissue,
            2 segments tumor, 3 segments high-grade, then ``threshold``
            should be set to 2 to include both tumor and high-grade tumor.
        origin (tuple[int, int]): Origin of the region selected (x,y).
        size (tuple[int, int]): Size of the region selected (width,height).

    Returns:
        shapely.MultiPolygon: Multipolygon representing all segmented contours in the tile.
    """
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
            tile_offset = np.array(tile_origin) - np.array(origin)
            tile_segmentation = get_connected_segmentation_from_mask(
                tile_mask, class_id=class_id
            ).translate(*tile_offset)
            contours.append(tile_segmentation.array)
    return get_multipolygon_from_contours(contours)


def get_multipolygon_from_mask_array(
    mask: np.ndarray,
    class_id: int,
    tile_size: int = 512,
    threshold: int = 1,
    origin: tuple[int, int] = (0, 0),
    size: Optional[tuple[int, int]] = None,
) -> shapely.MultiPolygon:
    """
    Generate contours from a numpy array mask.

    Contours are generating moving a sliding tile across the
    selected image region.

    Args:
        mask (np.ndarray): Array mask.
            It can be a multiclass mask with different
            integer values for each class.
        tile_size (int): Size of the sliding tile.
        threshold (int): Threshold value when selecting the contour.
            As an example, if 0 segments the background, 1 segments tissue,
            2 segments tumor, 3 segments high-grade, then ``threshold``
            should be set to 2 to include both tumor and high-grade tumor.
        origin (tuple[int, int]): Origin of the region selected (x,y).
        size (tuple[int, int]): Size of the region selected (width,height).

    Returns:
        shapely.MultiPolygon: Multipolygon representing all segmented contours in the tile.
    """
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
            tile_offset = np.array(tile_origin) - np.array(origin)
            tile_segmentation = get_connected_segmentation_from_mask(
                tile_mask, class_id=0
            ).translate(*tile_offset)
            contours.append(tile_segmentation.array)
    return get_multipolygon_from_contours(contours)


def get_external_contours_from_multipolygon(multipolygon: shapely.MultiPolygon) -> list[np.ndarray]:
    """
    Generate a list of contours for external perimeters of the multipolygon.

    Args:
        multipolygon (shapely.MultiPolygon):

    Returns:
        list[np.ndarray]: List of contour arrays (one for each polygon).
        Each array has a shape (number_of_points, 2),
        containing xy tuples for each point.
    """
    external_contours = []
    for perimeter in [
        poly.exterior.coords.xy for poly in multipolygon.geoms if poly.geom_type == "Polygon"
    ]:
        external_contours.append(np.asarray(perimeter).T)
    return external_contours


def get_hole_contours_from_multipolygon(multipolygon: shapely.MultiPolygon) -> list[np.ndarray]:
    """
    Generate a list of contours for hole perimeters of the multipolygon.

    Args:
        multipolygon (shapely.MultiPolygon):

    Returns:
        list[np.ndarray]: List of contour arrays (one for each polygon).
        Each array has a shape (number_of_points, 2),
        containing xy tuples for each point.
    """
    hole_contours = []
    for poly in multipolygon.geoms:
        if poly.geom_type == "Polygon":
            for perimeter in [hole.coords.xy for hole in poly.interiors]:
                hole_contours.append(np.asarray(perimeter).T)
    return hole_contours


def get_contours_from_multipolygon(multipolygon: shapely.MultiPolygon) -> list[np.ndarray]:
    """
    Generate a list of contours for external perimeters and holes of the multipolygon.

    Args:
        multipolygon (shapely.MultiPolygon):

    Returns:
        list[np.ndarray]: List of contour arrays (one for each polygon).
        Each array has a shape (number_of_points, 2),
        containing xy tuples for each point.
    """
    return get_external_contours_from_multipolygon(
        multipolygon
    ) + get_hole_contours_from_multipolygon(multipolygon)


def get_contours_from_json(path: str) -> list[np.ndarray]:
    df = geopandas.read_file(path)
    contours = []

    for geometry in df["geometry"]:
        if geometry.geom_type == "Polygon":
            pass
        elif geometry.geom_type == "MultiPolygon":
            contours.append(get_contours_from_multipolygon(geometry))
        else:
            raise ValueError("Invalid geometry type into the geojson")
    return contours


def get_contours_from_df(df: geopandas.GeoDataFrame) -> list[np.ndarray]:
    contours = []
    for geometry in df:
        if geometry.geom_type == "Polygon":
            pass
        elif geometry.geom_type == "MultiPolygon":
            contours.append(get_contours_from_multipolygon(geometry))
        else:
            raise ValueError("Invalid geometry type into the geojson")
    return contours
