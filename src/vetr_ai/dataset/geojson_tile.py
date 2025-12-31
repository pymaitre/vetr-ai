"""Dataset tiles for the datasets with labels saved as .geojson files."""

from pathlib import Path
from typing import Union

import geopandas as gpd
import numpy as np
import shapely
from PIL import Image

from vetr_ai import get_array_from_slide_region
from vetr_ai.contours import Segmentation
from vetr_ai.data_handler.utils import Instance
from vetr_ai.dataset import Region, Tile

from .classes import LabelClasses


class GeojsonTile(Tile):
    """WSI tile for datasets with geojson annotations."""

    def __init__(
        self,
        name: str,
        tile_number: Union[int, str],
        base_dir: Path,
        instance: Instance,
        region: Region,
        image_size: tuple[int, int] | None = None,
        annotations_df: gpd.GeoDataFrame | None = None,
        **kwargs,
    ):
        """Create the tile.

        :param image_size: Override the size of the image.
            It should only be used when dealing with very large slides,
            since claaing ``open_slide`` for empty regions is very slow
            and useless (the tile would be dropped anyway).
            For other cases, leave it to ``None`` and let ``openslide``
            compute the correct image size.
        :type image_size: tuple[int, int] | None
        """
        super().__init__(
            name=name,
            tile_number=tile_number,
            base_dir=base_dir,
            instance=instance,
            region=region,
            image_size=image_size,
            **kwargs,
        )
        self._annotations_df = annotations_df

    @property
    def image(self) -> Image.Image:
        """Obtain ``PIL.image`` from the image array."""
        return Image.fromarray(self._image_array)

    @property
    def annotations_df(self) -> gpd.GeoDataFrame:
        """GeoDataFrame representing segmentations stored in the .geojson file."""
        if self._annotations_df is None:
            self._annotations_df = gpd.read_file(
                self.base_dir / "train_labels" / f"{self.name}.geojson"
            )
        return self._annotations_df

    def read_data(self):
        df = self.annotations_df
        region_boundary = shapely.Polygon(
            [
                (self.region.origin[0] - 0.5, self.region.origin[1] - 0.5),
                (
                    self.region.origin[0] + self.region.size[0] - 0.5,
                    self.region.origin[1] - 0.5,
                ),
                (
                    self.region.origin[0] + self.region.size[0] - 0.5,
                    self.region.origin[1] + self.region.size[1] - 0.5,
                ),
                (
                    self.region.origin[0] - 0.5,
                    self.region.origin[1] + self.region.size[1] - 0.5,
                ),
            ]
        )
        name_idx = {name: i for i, name in enumerate(list(df), start=1)}
        for row in df.itertuples():
            labeled_contour = row[name_idx["geometry"]]
            class_label = getattr(LabelClasses, row[name_idx["name"]]).value
            cont = shapely.intersection(
                labeled_contour,
                region_boundary,
            )
            if shapely.is_empty(cont):
                continue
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
                segmentation = Segmentation(pol, class_id=class_label).translate(*contour_offset)
                if segmentation.is_empty:
                    continue
                self._segmentations.append(segmentation)
        if self.has_segmentations:
            self._image_array = get_array_from_slide_region(
                self.image_slide,
                (*self.region.origin, *self.region.size),
                out_size=self.region.out_size,
            )
