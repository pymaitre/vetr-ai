"""
Each image (saved as a single .tiff file) has a corresponding
label in RGB .tiff format, where the label is annotated on the
red channel (an example of this format is the PANDA dataset).
"""

import logging
from pathlib import Path
from typing import Any, Union

import numpy as np
from openslide import OpenSlide, OpenSlideError, open_slide

from vetr_ai import get_array_from_slide_region, get_mask_array_from_slide_region
from vetr_ai.contours import get_connected_segmentation_from_mask
from vetr_ai.utils import Instance

from .base_tile import Region, Tile
from .classes import LabelClasses

logger = logging.getLogger(__name__)


class TiffTile(Tile):
    """WSI tile for the PANDA dataset, where segmentations are saved as tiff masks."""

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
        mask_slide: OpenSlide | None = None,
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
        :param mask_slide: Override the mask slide.
            It significantly reduces I/O overhead.
        :type mask_slide: OpenSlide | None
        """
        super().__init__(
            name=name,
            file_format=file_format,
            tile_number=tile_number,
            base_dir=base_dir,
            instance=instance,
            region=region,
            image_size=image_size,
            image_slide=image_slide,
            **kwargs,
        )
        self._mask_path: Path = self.base_dir / "train_label_masks" / f"{self.name}_mask.tiff"
        self._mask_slide: OpenSlide | None = mask_slide
        """Slide corresponding to the label mask."""

    @property
    def mask_slide(self) -> OpenSlide:
        """Slide corresponding to the label mask."""
        if self._mask_slide is None:
            self._mask_slide = open_slide(self._mask_path)
        return self._mask_slide

    def read_data(self, classes: dict[str, Any] | None = None):
        if classes is None:
            raise ValueError("Label classes must be specified for Tiff tiles.")
        mask_array = get_mask_array_from_slide_region(
            self.mask_slide,
            (*self.region.origin, *self.region.size),
            out_size=self.region.out_size,
        )
        # trainable_values = [c.value for c in LabelClasses if c.value < 100]
        trainable_classes = [c.name for c in LabelClasses if c.value < 100]

        # for class_label in trainable_values:
        for class_label, class_values in classes.items():
            # Provisory rule-based masks (tissue vs tumour binary classification)
            # if class_label == LabelClasses.benign_tissue.value:
            #     class_mask = ((mask_array > 0) & (mask_array <= 2)).astype(np.uint8)
            # elif class_label == LabelClasses.cancerous_tissue.value:
            #     class_mask = (mask_array > 2).astype(np.uint8)
            # else:
            #     continue
            if class_label not in trainable_classes:
                raise ValueError(
                    f"The provided class label ({class_label}) is currently unsupported."
                )
            class_mask = np.isin(mask_array, class_values).astype(np.uint8)
            if not class_mask.any():
                continue
            connected_segmentation = get_connected_segmentation_from_mask(
                class_mask, class_id=class_label
            )
            if not connected_segmentation.is_empty:
                self.segmentations.append(connected_segmentation)

        if self.has_segmentations:
            try:
                self._image_array = get_array_from_slide_region(
                    self.image_slide,
                    (*self.region.origin, *self.region.size),
                    out_size=self.region.out_size,
                )
            except OpenSlideError as err:
                logger.warning(
                    "Could not open image array due to the following exception: "
                    f"{err}. This tile will be skipped. Tile information: "
                    f"slide name: {self._image_path.stem}, "
                    f"region coordinates: {self.region}"
                )
                self._segmentations = []

    def __getstate__(self):
        """Drop openslide objects before dumping to pickle."""
        state = super().__getstate__()
        state["_mask_slide"] = None
        return state

    def __setstate__(self, state):
        """Read OpenSlide objects after loading from pickle."""
        super().__setstate__(state=state)
