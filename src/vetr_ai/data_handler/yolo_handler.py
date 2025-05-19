"""Base class for data handling."""

from pathlib import Path
from typing import Callable, Generator

import pandas as pd

from .base_handler import BaseDataHandler
from .tile.base_tile import Tile
from .utils import Instance


def _create_cache_directory(output_path: Path, dir_name: str, preview: bool = False):
    cache_image_dir = output_path / dir_name
    cache_image_dir.mkdir(exist_ok=True, parents=True)
    (cache_image_dir / "images").mkdir(exist_ok=True)
    (cache_image_dir / "labels").mkdir(exist_ok=True)
    if preview:
        (cache_image_dir / "bboxes").mkdir(exist_ok=True)
        (cache_image_dir / "seg").mkdir(exist_ok=True)
    return cache_image_dir


class YoloDataHandler(BaseDataHandler):
    def create_dataset(
        self, preprocessor: Callable[[pd.DataFrame, Path, Instance], Generator[Tile, None, None]]
    ):
        train_dir = _create_cache_directory(self.output_path, "train_images")
        val_dir = _create_cache_directory(self.output_path, "val_images")
        train_tiles = preprocessor(self.train_df, self.input_data_directory, self.instance)
        for pat in train_tiles:
            pat.read_data()
            pat.save(train_dir)
        val_tiles = preprocessor(self.val_df, self.input_data_directory, self.instance)
        for pat in val_tiles:
            pat.read_data()
            pat.save(val_dir)
