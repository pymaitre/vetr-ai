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
        file_format: str,
        tile_number: Union[int, str],
        base_dir: Path,
        instance: Instance,
        region: Region,
    ):
        super().__init__(
            name=name,
            file_format=file_format,
            tile_number=tile_number,
            base_dir=base_dir,
            instance=instance,
            region=region,
        )

    @property
    def image(self) -> Image.Image:
        """Obtain ``PIL.image`` from the image array."""
        return Image.fromarray(self._image_array)

    def read_data(self):
        df = gpd.read_file(self.base_dir / "train_labels" / f"{self.name}.geojson")
        for _, row in df.iterrows():
            labeled_contour = row["geometry"]
            class_label = getattr(LabelClasses, row["name"]).value
            cont = shapely.intersection(
                labeled_contour,
                shapely.Polygon(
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
                ),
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
                self._image_slide,
                (*self.region.origin, *self.region.size),
                out_size=self.region.out_size,
            )
