"""
Dataset tiles for the PANDA dataset.

Each image (saved as a single .tiff file) has a corresponding
label in RGB .tiff format, where the label is annotated on the
red channel.
"""

from pathlib import Path
from typing import Callable, Union

import numpy as np
from openslide import OpenSlide, open_slide
from PIL import Image

from vetr_ai import get_array_from_slide_region, get_mask_array_from_slide_region
from vetr_ai.contours import Segmentation, get_connected_segmentation_from_mask
from vetr_ai.data_handler.tile import Region, Tile
from vetr_ai.data_handler.utils import Instance

from .yolo_utils import (
    flatten_contour,
    get_bounding_box_from_contour,
    normalize_label,
    yolo_label,
)


class PandaYoloTile(Tile):
    """WSI tile for the PANDA dataset."""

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
        self._mask_slide: OpenSlide = open_slide(
            self.base_dir / "train_label_masks" / f"{self.name}_mask.tiff"
        )
        """Slide corresponding to the label mask."""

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
    def label(self) -> str:
        """Tile label."""
        return "\n".join(self._labels)

    @property
    def _has_label(self):
        return self.label != ""

    @property
    def segmentation(self) -> Segmentation:
        """Segmentation of objects in the tile."""
        return self._segmentation

    @property
    def segmentations(self) -> list[Segmentation]:
        """Segmentation of objects in the tile."""
        return [self._segmentation]

    def read_data(self):
        threshold = 1
        class_label = 0
        size = self.region.size
        if size is None:
            size = np.array(self.image_size) - self.region.origin
        self._image_array = get_array_from_slide_region(
            self._image_slide, (*self.region.origin, *size), out_size=self.region.out_size
        )
        mask_array = get_mask_array_from_slide_region(
            self._mask_slide, (*self.region.origin, *size), out_size=self.region.out_size
        )
        thresholded_mask = (mask_array >= threshold).astype(np.uint8)
        self._segmentation = get_connected_segmentation_from_mask(thresholded_mask)
        mask_contours = [self._segmentation.translate(0.5, 0.5).array]
        if self.segmentation.polygon.is_empty:
            return
        for contour in mask_contours:
            generated_contour = self.label_generator(contour)
            self._labels.append(yolo_label(class_label, normalize_label(generated_contour, size)))

    def save(self, path: Path):
        if not self._has_label:
            return
        self.image.save(path / "images" / f"{self.name}_{self.tile_number}.png")
        (path / "labels" / f"{self.name}_{self.tile_number}.txt").write_text(self.label)
