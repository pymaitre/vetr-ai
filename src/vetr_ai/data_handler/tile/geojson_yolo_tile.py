"""Dataset tiles for the datasets with labels saved as .geojson files."""

from pathlib import Path
from typing import Callable, Union

import geopandas as gpd
import numpy as np
import shapely
from PIL import Image

from vetr_ai import get_array_from_slide_region
from vetr_ai.contours import Segmentation
from vetr_ai.data_handler.tile import Region, Tile
from vetr_ai.data_handler.utils import Instance

from .classes import LabelClasses
from .yolo_utils import (
    flatten_contour,
    get_bounding_box_from_contour,
    normalize_label,
    yolo_label,
)


class GeojsonYoloTile(Tile):
    """WSI tile for datasets with geojson annotations."""

    def __init__(
        self,
        name: str,
        tile_number: Union[int, str],
        base_dir: Path,
        instance: Instance,
        region: Region,
    ):
        super().__init__(
            name=name, tile_number=tile_number, base_dir=base_dir, instance=instance, region=region
        )
        self._segmentations: list[Segmentation] = []

    @property
    def label_generator(self) -> Callable[[np.ndarray], np.ndarray]:
        """Return function for generating labels for the corresponding task."""
        generators = {
            Instance.detection: get_bounding_box_from_contour,
            Instance.segmentation: flatten_contour,
        }
        return generators[self.instance]

    @property
    def image(self) -> Image.Image:
        """Obtain ``PIL.image`` from the image array."""
        return Image.fromarray(self._image_array)

    @property
    def label(self):
        return "\n".join(self._labels)

    @property
    def _has_label(self):
        return self.label != ""

    @property
    def segmentations(self) -> list[Segmentation]:
        """Segmentation of objects in the tile."""
        return self._segmentations

    def read_data(self):
        size = self.region.size
        if size is None:
            size = np.array(self.image_size) - self.region.origin

        df = gpd.read_file(self.base_dir / "train_labels" / f"{self.name}.geojson")
        for _, row in df.iterrows():
            labeled_contour = row["geometry"]
            class_label = getattr(LabelClasses, row["name"]).value
            cont = shapely.intersection(
                labeled_contour,
                shapely.Polygon(
                    [
                        (self.region.origin[0] - 0.5, self.region.origin[1] - 0.5),
                        (self.region.origin[0] + size[0] - 0.5, self.region.origin[1] - 0.5),
                        (
                            self.region.origin[0] + size[0] - 0.5,
                            self.region.origin[1] + size[1] - 0.5,
                        ),
                        (self.region.origin[0] - 0.5, self.region.origin[1] + size[1] - 0.5),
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
                    polygons.append(poly)
            elif isinstance(cont, shapely.LineString):
                pass
            else:
                polygons.append(cont)

            for pol in polygons:
                contour_offset = -np.array(self.region.origin) + (0.5, 0.5)
                contour = Segmentation(pol).translate(*contour_offset).array
                if len(contour) == 0:
                    continue
                generated_contour = self.label_generator(contour)
                self._labels.append(
                    yolo_label(class_label, normalize_label(generated_contour, size))
                )
                self._segmentations.append(Segmentation.from_array(contour).translate(-0.5, -0.5))
        if self._has_label:
            self._image_array = get_array_from_slide_region(
                self._image_slide, (*self.region.origin, *size), out_size=self.region.out_size
            )

    def save(self, path: Path):
        if not self._has_label:
            return
        self.image.save(path / "images" / f"{self.name}_{self.tile_number}.png")
        (path / "labels" / f"{self.name}_{self.tile_number}.txt").write_text(self.label)
