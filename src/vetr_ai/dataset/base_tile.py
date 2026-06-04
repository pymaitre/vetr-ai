"""Abstract class for dataset tiles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
from openslide import OpenSlide, open_slide

from vetr_ai.contours import Segmentation
from vetr_ai.utils import Instance


@dataclass
class Region:
    """Abstraction of a subregion of a WSI."""

    out_size: Optional[tuple[int, int]] = None
    """Output size of the region (width x height)."""
    origin: tuple[int, int] = (0, 0)
    """
    Origin of the region starting from top-left of the WSI.

    Pixels are measured on the level 0 of the WSI.
    """
    size: Optional[tuple[int, int]] = None
    """Size of the region (width x height)."""


class Tile(ABC):
    """
    Generic WSI tile for different types of datasets.

    Implementations must provide a way to read and write data.
    """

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
        self.name: str = name
        """
        Tile name used when saving the tile.

        Usually it corresponds to the identifier of the case/slide.
        """
        self.file_format: str = file_format
        """File format of the image slide."""
        self.tile_number: str = str(tile_number)
        """Tile identifier. Useful when saving multiple tiles from the same slide."""
        self.base_dir: Path = base_dir
        """Dataset directory containing all slides."""
        self._image_path: Path = self.base_dir / "train_images" / f"{self.name}{self.file_format}"
        """Path of the WSI slide.

        Needed to re-read the slide when loading pickle objects.
        """
        self._image_slide: OpenSlide | None = image_slide
        """WSI slide to be opened."""
        self._labels: list[str] = []
        """List of labels of the tile."""
        self.instance: Instance = instance
        """
        Type of model used, e.g. segmentation.

        Used when saving image and label to comply with required dataset structures."""
        self.region: Region = region
        """Region of the WSI to be considered."""
        if image_size is None:
            image_size = self.image_size
        if self.region.size is None:
            self.region.size = tuple(x - y for x, y in zip(image_size, self.region.origin))
        if self.region.out_size is None:
            self.region.out_size = self.region.size

        self._segmentations: list[Segmentation] = []
        """Segmentations of objects in the tile."""

    @abstractmethod
    def read_data(self, *args, **kwargs):
        """Read image and label."""

    @property
    def annotations_df(self) -> None:
        """Only used by .geojson formats."""
        return None

    @property
    def image_slide(self) -> OpenSlide:
        """WSI slide of the biopsy."""
        if self._image_slide is None:
            self._image_slide = open_slide(self._image_path)
        return self._image_slide

    @property
    def mask_slide(self) -> None:
        """Only used by .tiff formats."""
        return None

    @property
    def image_size(self) -> tuple[int, int]:
        """Size of the WSI (width x height)."""
        return self.image_slide.level_dimensions[0]

    @property
    def image(self) -> np.ndarray:
        """Obtain an image abstraction from the image array."""
        return self._image_array

    @property
    def segmentations(self) -> list[Segmentation]:
        """Segmentations of objects in the tile."""
        return self._segmentations

    @property
    def has_segmentations(self) -> bool:
        """Return `True` if the tile contains at least one segmentation."""
        return len(self.segmentations) > 0

    def __getstate__(self) -> dict:
        """Drop openslide objects before dumping to pickle."""
        state = self.__dict__.copy()
        state["_image_slide"] = None
        return state

    def __setstate__(self, state):
        """Read OpenSlide objects after loading from pickle."""
        self.__dict__.update(state)
