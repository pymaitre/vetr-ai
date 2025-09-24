"""Class for writing pyramidal TIFF files from a regular TIFF."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import itertools

import numpy as np
from openslide import open_slide, OpenSlide
from tqdm import tqdm
import tifffile

from vetr_ai import get_array_from_slide_region


@dataclass
class PyramidalTiffWriter:
    magnification: int
    """Magnification factor between pyramidal levels."""
    levels: int
    """Number of pyramidal levels."""
    base_resolution: list[float] = field(default_factory=lambda: [1] * 2)
    """(x,y) resolution of the lowest level."""
    image_size: Optional[tuple[int, int, int]] = None
    """Size of the image (height, width, channels)."""
    stride: list[int] = field(default_factory=lambda: [8192] * 2)
    """
    Size of the sliding window used to process very large files.
    
    The value should be as large as possible in order to speed-up the process,
    however the region needs to fit into memory.
    """
    resolutionunit: str = "CENTIMETER"
    """Unit for pixel resolution."""

    def pyramidal_generator(self, slide: OpenSlide, magnification_level: int):
        """
        Sliding window generator for different pyramidal levels.

        The order over which the iteration happens is important and should
        not be changed.
        """
        stride_positions = list(
            itertools.product(
                range(0, self.image_size[0], self.stride[0]),
                range(0, self.image_size[1], self.stride[1]),
            )
        )
        for x_point, y_point in tqdm(stride_positions, initial=1):
            tile_stride = list(self.stride)
            if x_point + tile_stride[0] > self.image_size[0]:
                tile_stride[0] = self.image_size[0] - x_point
            if y_point + tile_stride[1] > self.image_size[1]:
                tile_stride[1] = self.image_size[1] - y_point
            region = (y_point, x_point, *tile_stride[::-1])
            region_array = get_array_from_slide_region(slide=slide, region=region).astype(np.uint8)
            if magnification_level > 0:
                region_array = region_array[
                    :: self.magnification**magnification_level,
                    :: self.magnification**magnification_level,
                ]
            yield region_array

    def get_metadata_from_slide(self, slide: OpenSlide):
        resolution_unit = slide.properties.get("tiff.ResolutionUnit", None)
        if resolution_unit:
            self.resolutionunit = resolution_unit.upper()
        x_res = slide.properties.get("tiff.XResolution", None)
        y_res = slide.properties.get("tiff.YResolution", None)
        if x_res and y_res:
            self.base_resolution = [float(x_res), float(y_res)]

    def write(self, input_path: Path, output_path: Path):
        slide = open_slide(input_path)
        self.get_metadata_from_slide(slide)
        self.image_size = (
            *slide.level_dimensions[0][::-1],
            3,
        )
        with tifffile.TiffWriter(output_path, bigtiff=True, ome=False) as tif:
            for level in range(self.levels):
                tif.write(
                    self.pyramidal_generator(slide, level),
                    compression="jpeg",
                    photometric="RGB",
                    dtype=np.uint8,
                    subfiletype=1,
                    metadata=None,
                    **self.tiff_writer_level_settings(level),
                )

    def level_resolution(self, level: int) -> tuple[float, float]:
        return tuple(x / self.magnification**level for x in self.base_resolution)

    def level_image_shape(self, level: int) -> tuple[int, int, int]:
        return (
            *tuple(x // self.magnification**level for x in self.image_size[:2]),
            self.image_size[2],
        )

    def level_stride(self, level: int) -> tuple[int, int]:
        return tuple(int(x) // self.magnification**level for x in self.stride)

    def tiff_writer_level_settings(self, level: int) -> dict[str, Any]:
        return {
            "shape": self.level_image_shape(level),
            "tile": self.level_stride(level),
            "resolution": self.level_resolution(level),
            "resolutionunit": self.resolutionunit,
        }
