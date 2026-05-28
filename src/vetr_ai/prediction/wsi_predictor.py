"""Generate predictions on WSIs using different models."""

import itertools
from enum import Enum
from pathlib import Path
from typing import Any, Generator, Union

import geopandas as gpd
import numpy as np
import shapely
from openslide import OpenSlide, open_slide
from shapely.affinity import scale, translate
from tqdm import tqdm
from ultralytics.engine.results import Results

from vetr_ai.contours import get_segmentations_from_mask
from vetr_ai.utils import get_array_from_slide_region

from .models import BasePredictor, YOLOPredictor

__all__ = ["WsiPredictor"]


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


class WsiPredictor:
    def __init__(
        self,
        model: BasePredictor,
        tile_size: tuple[int, int],
        tile_stride: tuple[int, int],
        level: int,
    ):
        self.level: int = level
        """Resolution level. The highest resolution is at level 0.

        The number of levels may vary.
        """
        self.model = model
        self.tile_size = tile_size
        self.tile_stride = tile_stride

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
            or not all(isinstance(val, int) for val in tile_tuple)
        ):
            raise ValueError("tile_tuple must be either an int or a tuple[int, int].")
        return tile_tuple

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
        tile_size = WsiPredictor.generate_tile_tuple(conf["model_settings"]["tile_size"])
        tile_stride = conf["model_settings"].get("tile_stride", None)
        if tile_stride is None:
            tile_stride = tile_size
        tile_stride = WsiPredictor.generate_tile_tuple(tile_stride)
        return cls(
            model=YOLOPredictor(conf["model_settings"]["model_path"]),
            tile_size=tile_size,
            tile_stride=tile_stride,
            level=conf["model_settings"].get("level", 0),
        )

    def _infer_tile(self, tile: np.ndarray, **kwargs) -> Results:
        """Run inference on a given tile.

        Args:
            tile (np.ndarray): array containing tile pixels of shape (height, width, color_channels).

        Returns:
            Results: Result of the inference, containing predicted classes and bounding boxes.
                In addition top them segmentation masks are returned, depending on the model.
                For more information, refer to
                the documentation: https://docs.ultralytics.com/reference/engine/results/.
        """
        return self.model(tile, **kwargs)

    @staticmethod
    def _parse_input_prompt(prompt) -> list[shapely.Polygon]:
        prompt = np.asarray(prompt)
        if prompt.shape == (4,):
            prompt = np.expand_dims(prompt, axis=0)
        prompt_polygons = []
        for p in prompt:
            left_x, top_y, right_x, bottom_y = p
            prompt_polygons.append(
                shapely.Polygon(
                    [
                        (left_x, top_y),
                        (left_x, bottom_y),
                        (right_x, bottom_y),
                        (right_x, top_y),
                    ],
                )
            )
        return prompt_polygons

    def _generate_region_polygon(self, region: tuple[int, int, int, int]):
        left_x, top_y, width, height = region
        width *= self.downsample
        height *= self.downsample
        return shapely.Polygon(
            [
                (left_x, top_y),
                (left_x, top_y + height),
                (left_x + width, top_y + height),
                (left_x + width, top_y),
            ],
        )

    def predict(self, image_path: str | Path, **kwargs):
        """Generate prediction and save it to a geojson file."""
        self.image_path = image_path
        rows = {
            "geometry": [],
            "name": [],
        }
        if "prompt" in kwargs:
            input_polygons = self._parse_input_prompt(kwargs["prompt"])
        for coord in tqdm(self.tile_coordinates, initial=1):
            if "prompt" in kwargs:
                results = []
                tile = get_array_from_slide_region(
                    slide=self.slide, region=coord, slide_level=self.level
                )
                region_polygon = self._generate_region_polygon(coord)
                for prompt in input_polygons:
                    # crop prompt around the region
                    prompt_instersection: shapely.Polygon = shapely.intersection(
                        prompt, region_polygon
                    )
                    if prompt_instersection.is_empty:
                        continue
                    perimeter = np.asarray(prompt_instersection.exterior.xy)
                    x, y = perimeter.min(axis=1)
                    # w, h = perimeter.max(axis=1) - perimeter.min(axis=1)
                    # rescaled_prompt = np.asarray([x - coord[0], y - coord[1], w, h])
                    w, h = perimeter.max(axis=1)
                    rescaled_prompt = (
                        np.asarray([x - coord[0], y - coord[1], w - coord[0], h - coord[1]])
                        // self.downsample
                    )
                    # print(rescaled_prompt)
                    result = self._infer_tile(tile, prompt=rescaled_prompt)
                    results.append(result)
            else:
                tile = get_array_from_slide_region(
                    slide=self.slide, region=coord, slide_level=self.level
                )
                results = [self._infer_tile(tile, **kwargs)]
            for result in results:
                if not result.masks:
                    continue
                for box, mask in zip(result.boxes, result.masks):
                    # mask is a torch tensor of shape (1, rescaled_height, rescaled_width)
                    # Rescale factor between the selected tile and the input size of the model (height, width).
                    yolo_rescale_factor = tuple(
                        x / y for x, y in zip(tile.shape[:2], tuple(mask.shape[1:]))
                    )
                    for contour in get_segmentations_from_mask(
                        mask.data.cpu().numpy()[0], class_id=1
                    ):
                        poly = translate(
                            scale(
                                contour.polygon,
                                xfact=self.downsample * yolo_rescale_factor[1],
                                yfact=self.downsample * yolo_rescale_factor[0],
                                origin=(-0.5, -0.5),
                            ),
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
        if len(result) == 0:
            return gpd.GeoDataFrame(result, columns=["name", "geometry"])
        df = gpd.GeoDataFrame(result)
        return df
        # if destination_path.suffix == "":
        #     destination_path = destination_path / f"{self.image_path.stem}.geojson"
        # destination_path.parent.mkdir(parents=True, exist_ok=True)
        # with open(destination_path.parent / f"{destination_path.stem}.geojson", "w") as f:
        #     f.write(df.to_json(na="drop"))
