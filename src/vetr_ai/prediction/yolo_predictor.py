"""
Generate TIFF predictions using YOLOv5.

https://github.com/ultralytics/yolov5
"""

from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
from openslide import open_slide
import tifffile
from ultralytics import YOLO


class YoloPredictor:
    def __init__(
        self, model, tile_size: tuple[int, int], tile_stride: tuple[int, int], image_path: Path
    ):
        self.model = model
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.image_path = image_path
        self.prediction_generator: Optional[Callable] = None

    @property
    def image_path(self) -> Path:
        return self._image_path

    @image_path.setter
    def image_path(self, value: Path):
        self._image_path = value
        image = open_slide(value)
        self.image_size = image.level_dimensions[0]
        self.tile_coordinates = self.generate_tile_coordinates()
        self.output_image_size = tuple(
            np.asarray(self.tile_coordinates[-1]).reshape((2, 2)).sum(axis=0)
        )

    @staticmethod
    def generate_tile_tuple(tile_tuple: Union[int, tuple[int, int]]) -> tuple[int, int]:
        """
        Generate a tuple of integers with the correct dimension for the image.

        Raise an AssertionError otherwise.
        """
        if isinstance(tile_tuple, int):
            tile_tuple = (tile_tuple, tile_tuple)
        assert isinstance(tile_tuple, (tuple)) is True
        assert len(tile_tuple) == 2
        assert all(isinstance(val, int) for val in tile_tuple)
        return tile_tuple

    def generate_tile_coordinates(self):
        coords = []
        x_point = 0
        while x_point + self.tile_size[1] <= self.image_size[1]:
            y_point = 0
            while y_point + self.tile_size[0] <= self.image_size[0]:
                coords.append((y_point, x_point, *self.tile_size))
                y_point += self.tile_stride[0]
            if y_point != self.image_size[0]:
                coords.append((y_point, x_point, self.image_size[0] - y_point, self.tile_size[1]))
            x_point += self.tile_stride[1]
        if x_point != self.image_size[1]:
            y_point = 0
            while y_point + self.tile_size[0] <= self.image_size[0]:
                coords.append((y_point, x_point, self.tile_size[0], self.image_size[1] - x_point))
                y_point += self.tile_stride[0]
            if y_point != self.image_size[0]:
                coords.append(
                    (y_point, x_point, self.image_size[0] - y_point, self.image_size[1] - x_point)
                )
        return coords

    @classmethod
    def from_configuration(cls, conf: dict[str, Any]):
        tile_size = YoloPredictor.generate_tile_tuple(conf["model_settings"]["tile_size"])
        tile_stride = conf["model_settings"].get("tile_stride", None)
        if tile_stride is None:
            tile_stride = tile_size
        tile_stride = YoloPredictor.generate_tile_tuple(tile_stride)
        return cls(
            model=YOLO(Path(conf["model_settings"]["model_path"])),
            tile_size=tile_size,
            tile_stride=tile_stride,
            image_path=Path(conf["image_path"]),
        )

    def predict(self, destination_path: Path):
        """Generate prediction and save it to a TIFF file."""
        slide = open_slide(self.image_path)
        tiff_settings = {}
        resolution_unit = slide.properties.get("tiff.ResolutionUnit", None)
        x_res = slide.properties.get("tiff.XResolution", None)
        y_res = slide.properties.get("tiff.YResolution", None)
        if resolution_unit:
            tiff_settings["resolutionunit"] = resolution_unit.upper()
        if x_res and y_res:
            tiff_settings["resolution"] = [float(x_res), float(y_res)]
        tifffile.imwrite(
            destination_path,
            self.prediction_generator(self.model, slide, self.tile_coordinates),
            dtype=np.uint8,
            shape=(self.output_image_size[1], self.output_image_size[0], 3),
            tile=self.tile_size[::-1],
            bigtiff=True,
            compression="LZW",
            photometric="RGB",
            metadata=None,
            **tiff_settings,
        )
