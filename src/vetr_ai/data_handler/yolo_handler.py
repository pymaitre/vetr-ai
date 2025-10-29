"""Class for data handling with Yolo models."""

from pathlib import Path
from typing import Callable, Generator, Type

import pandas as pd

from vetr_ai.data_handler import BaseDataHandler, Instance
from vetr_ai.data_handler.tile import Tile


def _create_cache_directory(output_path: Path, dir_name: str, preview: bool = False) -> Path:
    """Create dataset directories for Yolo."""
    cache_image_dir = output_path / dir_name
    cache_image_dir.mkdir(exist_ok=True, parents=True)
    (cache_image_dir / "images").mkdir(exist_ok=True)
    (cache_image_dir / "labels").mkdir(exist_ok=True)
    if preview:
        (cache_image_dir / "bboxes").mkdir(exist_ok=True)
        (cache_image_dir / "seg").mkdir(exist_ok=True)
    return cache_image_dir


class YoloDataHandler(BaseDataHandler):
    """Handler to export data from different datasets to YOLO training format."""

    def create_dataset(
        self,
        preprocessor: Callable[
            [pd.DataFrame, Path, Instance, tuple[int, int], Type[Tile]], Generator[Tile, None, None]
        ],
    ):
        """
        Process images and labels and generate a valid train/validation dataset.

        Tiles ad annotations are organized in the following sctructure

        .. code-block::

            output_path/
                train_images/
                    images/
                        <slideid>_<tileid>.png
                    labels/
                        <slideid>_<tileid>.txt
                val_images/
                    images/
                        <slideid>_<tileid>.png
                    labels/
                        <slideid>_<tileid>.txt

        """
        train_dir = _create_cache_directory(self.output_path, "train_images")
        val_dir = _create_cache_directory(self.output_path, "val_images")
        train_tiles = preprocessor(
            self.train_df,
            self.input_data_directory,
            self.instance,
            self.output_size,
            self.tile_type,
        )
        for pat in train_tiles:
            pat.read_data()
            pat.save(train_dir)
        val_tiles = preprocessor(
            self.val_df, self.input_data_directory, self.instance, self.output_size, self.tile_type
        )
        for pat in val_tiles:
            pat.read_data()
            pat.save(val_dir)
