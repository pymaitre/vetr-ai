"""
Generate TIFF predictions using YOLOv5.

https://github.com/ultralytics/yolov5
"""

import itertools
import warnings
from enum import Enum
from pathlib import Path
from typing import Any, Generator, Union
from huggingface_hub import hf_hub_download
import geopandas as gpd
import numpy as np
import shapely
from openslide import OpenSlide, open_slide
from shapely.affinity import scale, translate
from tqdm import tqdm
from ultralytics import YOLO

from vetr_ai.contours import get_multipolygon_from_mask_array
from vetr_ai.utils import get_array_from_slide_region


class Axis(Enum):
    """Axis of the tile.

    Axes in tile sizes are reversed. This enum is just a
    convenient abstraction to keep track of which axis is
    used.
    """

    x = 0
    """x axis."""
    y = 1
    """y axis."""


class YoloPredictor:
    def __init__(
        self,
        model,
        tile_size: tuple[int, int],
        tile_stride: tuple[int, int],
        image_path: Path,
        level: int,
    ):
        self.level: int = level
        """Resolution level. The highest resolution is at level 0.

        The number of levels may vary.
        """
        self.model = model
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.image_path = image_path

    @property
    def image_path(self) -> Path:
        return self._image_path

    @image_path.setter
    def image_path(self, value: Path):
        self._image_path = value
        self._slide = open_slide(value)
        self._downsample = None
        self.tile_coordinates = self.generate_tile_coordinates()
        self.output_image_size = tuple(
            np.asarray(self.tile_coordinates[-1]).reshape((2, 2)).sum(axis=0)
        )
    
    @property
    def slide(self) -> OpenSlide:
        """Slide that will be predicted."""
        return self._slide

    @property
    def image_size(self) -> tuple[int, int]:
        """Size of the image (width, height) at the highest resolution level."""
        return self.slide.level_dimensions[0]

    @property
    def downsample(self) -> int:
        """Downsample factor of a given level.

        Commonly, it is equal to `level * magnification_factor`.
        If the property hasn't been set yet, cache it for future use.
        """
        if self._downsample is None:
            self._downsample = int(
                float(self.slide.properties[f"openslide.level[{self.level}].downsample"])
            )
        return self._downsample

    @staticmethod
    def generate_tile_tuple(tile_tuple: Union[int, tuple[int, int]]) -> tuple[int, int]:
        """
        Generate a tuple of integers with the correct dimension for the image.

        Raise an ValueError otherwise.
        """
        if isinstance(tile_tuple, int):
            tile_tuple = (tile_tuple, tile_tuple)
        if (
            not isinstance(tile_tuple, (tuple))
            or len(tile_tuple) != 2
            or all(isinstance(val, int) for val in tile_tuple)
        ):
            raise ValueError("tile_tuple must be either an int or a tuple[int, int].")
        return tile_tuple

    def resolve_model_path(model_path: str | Path) -> Path:
        model_path = str(model_path)
        if model_path.startswith("hf:"):
            spec = model_path[3:]
            repo_and_rev, filename = spec.split("#", 1)
            if "@" in repo_and_rev:
                repo_id, revision = repo_and_rev.split("@", 1)
            else:
                repo_id, revision = repo_and_rev, None
            return Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    revision=revision,
                )
            )
        return Path(model_path)
    
    def _iterate_tile(self, axis: Axis) -> Generator[tuple[int, int], None, None]:
        """Iterate over a given axis to generate all tiles.

        The last tile might be smaller than `self.tile_size`.
        The step is equal to `self.tile_stride`.

        Args:
            axis (Axis): axis over which to iterate.
                The x axis corresponds to the fisrt (0)
                element of `tile_size` and `tile_stride`.
                The y axis corresponds to the second (1)
                element of `tile_size` and `tile_stride`.

        """
        starting_point = 0
        while (
            starting_point + self.tile_size[axis.value] * self.downsample
            <= self.image_size[axis.value]
        ):
            yield (starting_point, self.tile_size[axis.value])
            starting_point += self.tile_stride[axis.value] * self.downsample
        if starting_point < self.image_size[axis.value]:
            remaining_tile_size = (self.image_size[axis.value] - starting_point) // self.downsample
            yield (starting_point, remaining_tile_size)

    def generate_tile_coordinates(self) -> list[tuple[int, int, int, int]]:
        """Generate tile coordinates for the slide.

        Generated tiles are in the format
        `(left_x, top_y, width, height)`.
        `left_x` and `top_y` are the distance of the top-left
        corner of the tile from the top-left of the slide in terms
        of pixels at the highest resolution level.
        `width` and `height` are the height and width of the tile at the
        given resolution level.
        """
        coords = []
        for x, y in itertools.product(
            self._iterate_tile(axis=Axis.x), self._iterate_tile(axis=Axis.y)
        ):
            coords.append((x[0], y[0], x[1], y[1]))
        return coords

    @classmethod
    def from_configuration(cls, conf: dict[str, Any]):
        tile_size = YoloPredictor.generate_tile_tuple(conf["model_settings"]["tile_size"])
        tile_stride = conf["model_settings"].get("tile_stride", None)
        if tile_stride is None:
            tile_stride = tile_size
        tile_stride = YoloPredictor.generate_tile_tuple(tile_stride)
        model_path = YoloPredictor.resolve_model_path(conf["model_settings"]["model_path"])
        return cls(
            model=YOLO(model_path),
            tile_size=tile_size,
            tile_stride=tile_stride,
            image_path=Path(conf["image_path"]),
            level=conf["level"],
        )

    def predict(self, destination_path: Path):
        """Generate prediction and save it to a geojson file."""
        rows = {
            "geometry": [],
            "name": [],
        }
        for coord in tqdm(self.tile_coordinates, initial=1):
            tile = get_array_from_slide_region(
                slide=self.slide, region=coord, slide_level=self.level
            )
            with warnings.catch_warnings():
                warnings.simplefilter(action="ignore", category=FutureWarning)
                result = self.model(tile)[0]
            if not result.masks:
                continue
            for box, mask in zip(result.boxes, result.masks):
                xy_contour = get_multipolygon_from_mask_array(
                    mask.data.cpu().numpy()[0], class_id=1
                )
                for p in xy_contour.geoms:
                    poly = translate(
                        scale(p, xfact=self.downsample, yfact=self.downsample, origin=(-0.5, -0.5)),
                        xoff=coord[0],
                        yoff=coord[1],
                    )
                    rows["geometry"].append(poly)
                    class_name = result.names[box.cls.item()]
                    rows["name"].append(class_name)
        df = gpd.GeoDataFrame(rows)
        result = []
        for n in df["name"].unique():
            polygon_union = shapely.unary_union(
                [shapely.make_valid(x) for x in df.loc[df["name"] == n, "geometry"]]
            )
            if isinstance(polygon_union, shapely.Polygon):
                result.append(
                    {
                        "name": n,
                        "geometry": polygon_union,
                    }
                )
            else:
                for poly in polygon_union.geoms:
                    if isinstance(poly, shapely.Polygon):
                        result.append(
                            {
                                "name": n,
                                "geometry": poly,
                            }
                        )
        df = gpd.GeoDataFrame(result)

        if destination_path.suffix == "":
            destination_path = destination_path / f"{self.image_path.stem}.geojson"
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        with open(destination_path.parent / f"{destination_path.stem}.geojson", "w") as f:
            f.write(df.to_json(na="drop"))
