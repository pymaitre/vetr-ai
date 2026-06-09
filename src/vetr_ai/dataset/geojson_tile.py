"""Dataset tiles for the datasets with labels saved as .geojson files."""

import logging
from pathlib import Path
from typing import Any, Union

import geopandas as gpd
import numpy as np
import shapely
from openslide import OpenSlide, OpenSlideError
from shapely.affinity import translate

from vetr_ai import get_array_from_slide_region
from vetr_ai.contours import Segmentation
from vetr_ai.utils import Instance

from .base_tile import Region, Tile
from .classes import LabelClasses

logger = logging.getLogger(__name__)


def _segmentation_outside_bounds(segmentation_bounds, bounds):
    """Each bound is in the form ``(minx, miny, maxx, maxy)``."""
    left_outside = segmentation_bounds[0] > bounds[2]
    if left_outside:
        return True
    right_outside = segmentation_bounds[2] < bounds[0]
    if right_outside:
        return True
    top_outside = segmentation_bounds[1] > bounds[3]
    if top_outside:
        return True
    bottom_outside = segmentation_bounds[3] < bounds[1]
    if bottom_outside:
        return True
    return False


class GeojsonTile(Tile):
    """WSI tile for datasets with geojson annotations."""

    def __init__(
        self,
        name: str,
        file_format: str,
        tile_number: Union[int, str],
        base_dir: Path,
        instance: Instance,
        region: Region,
        *,
        image_size: tuple[int, int] | None = None,
        image_slide: OpenSlide | None = None,
        annotations_df: gpd.GeoDataFrame | None = None,
        **kwargs,
    ):
        """Create the tile.

        :param image_size: Override the size of the image.
            It should only be used when dealing with very large slides,
            since calling ``open_slide`` for empty regions is very slow
            and useless (the tile would be dropped anyway).
            For other cases, leave it to ``None`` and let ``openslide``
            compute the correct image size.
        :type image_size: tuple[int, int] | None
        :param image_slide: Override the image slide.
            It significantly reduces I/O overhead.
        :type image_slide: OpenSlide | None
        """
        super().__init__(
            name=name,
            file_format=file_format,
            tile_number=tile_number,
            base_dir=base_dir,
            instance=instance,
            region=region,
            image_size=image_size,
            image_slide=image_slide,
            **kwargs,
        )
        self._annotations_df = annotations_df

    @property
    def annotations_df(self) -> gpd.GeoDataFrame:
        """GeoDataFrame representing segmentations stored in the .geojson file."""
        if self._annotations_df is None:
            self._annotations_df = gpd.read_file(
                self.base_dir / "train_labels" / f"{self.name}.geojson"
            )
            slide_properties = self.image_slide.properties
            if (
                "openslide.bounds-x" in slide_properties
                and "openslide.bounds-y" in slide_properties
            ):
                x_offset = int(slide_properties["openslide.bounds-x"])
                y_offset = int(slide_properties["openslide.bounds-y"])
                self._annotations_df["geometry"] = self._annotations_df.geometry.translate(
                    xoff=x_offset, yoff=y_offset
                )
            self._annotations_df[["minx", "miny", "maxx", "maxy"]] = (
                self._annotations_df.geometry.bounds
            )
        return self._annotations_df

    def read_data(self, classes: dict[str, Any] | None = None):
        if classes is None:
            classes = {key.name: [key.name] for key in LabelClasses if key.value < 100}
            logger.info("No classes specified. Default to all defined classes.")
        trainable_classes = [c.name for c in LabelClasses if c.value < 100]
        for class_label in classes:
            if class_label not in trainable_classes:
                raise ValueError(
                    f"The provided class label ({class_label}) is currently unsupported."
                )
        df = self.annotations_df
        region_minx, region_miny = self.region.origin
        region_maxx, region_maxy = tuple(
            o + s for o, s in zip(self.region.origin, self.region.size)
        )
        region_boundary = translate(
            shapely.Polygon(
                [
                    (region_minx, region_miny),
                    (region_maxx, region_miny),
                    (region_maxx, region_maxy),
                    (region_minx, region_maxy),
                ]
            ),
            xoff=-0.5,
            yoff=-0.5,
        )
        region_bounds = region_boundary.bounds
        name_idx = {name: i for i, name in enumerate(list(df), start=1)}
        for row in df.itertuples():
            labeled_contour = row[name_idx["geometry"]]
            if _segmentation_outside_bounds(
                segmentation_bounds=row[name_idx["minx"] : name_idx["maxy"] + 1],
                bounds=region_bounds,
            ):
                continue
            cont = shapely.intersection(
                labeled_contour,
                region_boundary,
            )
            if shapely.is_empty(cont):
                continue
            class_name = row[name_idx["name"]]
            class_label = getattr(LabelClasses, class_name).value
            polygons: list[shapely.Polygon] = []
            if isinstance(cont, shapely.GeometryCollection):
                cont = shapely.MultiPolygon(
                    [shapely.Polygon(x) for x in cont.geoms if isinstance(x, shapely.Polygon)]
                )
            if isinstance(cont, shapely.MultiPolygon):
                for poly in cont.geoms:
                    if isinstance(poly, shapely.Polygon):
                        polygons.append(poly)
            elif isinstance(cont, shapely.Polygon):
                polygons.append(cont)

            for pol in polygons:
                contour_offset = -np.array(self.region.origin)
                rescale_factor = np.array(self.region.out_size) / np.array(self.region.size)
                segmentation = (
                    Segmentation(pol, class_id=class_label)
                    .translate(*contour_offset)
                    .scale(*rescale_factor, origin=(-0.5, -0.5))
                )
                if segmentation.is_empty:
                    continue
                if class_name in classes:
                    self._segmentations.append(segmentation)
        if self.has_segmentations:
            try:
                self._image_array = get_array_from_slide_region(
                    self.image_slide,
                    (*self.region.origin, *self.region.size),
                    out_size=self.region.out_size,
                )
            except (OpenSlideError, OSError) as err:
                logger.warning(
                    "Could not open image array due to the following exception: "
                    f"{err}. This tile will be skipped. Tile information: "
                    f"slide name: {self._image_path.stem}, "
                    f"region coordinates: {self.region}"
                )
                self._segmentations = []
