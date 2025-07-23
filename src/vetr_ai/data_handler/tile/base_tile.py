"""Abstract class for dataset tiles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from openslide import open_slide

from vetr_ai.data_handler.utils import Instance


@dataclass
class Region:
    out_size: Optional[tuple[int, int]] = None
    origin: tuple[int, int] = (0, 0)
    size: Optional[tuple[int, int]] = None


class Tile(ABC):
    def __init__(
        self,
        patient_name: str,
        tile_number: Union[int, str],
        base_dir: Path,
        instance: Instance,
        region: Region,
    ):
        self.name = patient_name
        self.tile_number = str(tile_number)
        self.base_dir = base_dir
        self._image_slide = open_slide(self.base_dir / "train_images" / f"{self.name}.tiff")
        self._labels = []
        self.instance = instance
        self.region = region

    @abstractmethod
    def read_data(self):
        pass

    @property
    def image_size(self):
        return self._image_slide.level_dimensions[0]

    @property
    def label(self):
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path):
        pass
