"""Abstract class for dataset tiles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from openslide import OpenSlide, open_slide
from PIL import Image

from vetr_ai.contours import Segmentation
from vetr_ai.data_handler.utils import Instance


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
    ):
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
        self._image_slide: OpenSlide = open_slide(
            self.base_dir / "train_images" / f"{self.name}{self.file_format}"
        )
        """Open WSI slide."""
        self._labels: list[str] = []
        """List of labels of the tile."""
        self.instance: Instance = instance
        """
        Type of model used, e.g. segmentation.

        Used when saving image and label to comply with required dataset structures."""
        self.region: Region = region
        """Region of the WSI to be considered."""
        if self.region.size is None:
            self.region.size = tuple(x - y for x, y in zip(self.image_size, self.region.origin))

        self._segmentations: list[Segmentation] = []
        """Segmentations of objects in the tile."""

    @abstractmethod
    def read_data(self):
        """Read image and label."""

    @property
    def image_size(self) -> tuple[int, int]:
        """Size of the WSI (width x height)."""
        return self._image_slide.level_dimensions[0]

    @property
    @abstractmethod
    def image(self) -> Image.Image:
        """Obtain ``PIL.image`` from the image array."""

    @property
    def segmentations(self) -> list[Segmentation]:
        """Segmentations of objects in the tile."""
        return self._segmentations

    @property
    def has_segmentations(self) -> bool:
        """Return `True` if the tile contains at least one segmentation."""
        return len(self.segmentations) > 0
