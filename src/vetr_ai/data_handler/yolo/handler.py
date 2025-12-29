"""Class for data handling with Yolo models."""

from functools import partial
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Callable, Generator, Type

import pandas as pd

from vetr_ai.data_handler import BaseDataHandler, Instance
from vetr_ai.dataset import Tile

from .utils import (
    get_bounding_box_from_contour,
    normalize_label,
    translate_segmentation,
    yolo_label,
)


def _read_and_save_tile(patient_tile: Tile, data_handler: BaseDataHandler, output_directory: Path):
    """Read tile data and save them to the dataset directory."""
    patient_tile.read_data()
    data_handler.save_tile(patient_tile, output_directory)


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

        Tiles ad annotations are organized in the following structure:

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
        train_dir = self._create_directory(self.output_path, "train_images")
        val_dir = self._create_directory(self.output_path, "val_images")
        train_tiles = preprocessor(
            self.train_df,
            self.input_data_directory,
            self.instance,
            self.output_size,
            self.tile_type,
        )
        if self.num_workers == 1:
            for pat in train_tiles:
                _read_and_save_tile(patient_tile=pat, data_handler=self, output_directory=train_dir)
        else:
            with ThreadPool(self.num_workers) as thread_pool:
                for _ in thread_pool.imap_unordered(
                    partial(
                        _read_and_save_tile,
                        data_handler=self,
                        output_directory=train_dir,
                    ),
                    train_tiles,
                ):
                    pass
        val_tiles = preprocessor(
            self.val_df, self.input_data_directory, self.instance, self.output_size, self.tile_type
        )
        if self.num_workers == 1:
            for pat in val_tiles:
                _read_and_save_tile(patient_tile=pat, data_handler=self, output_directory=val_dir)
        else:
            with ThreadPool(self.num_workers) as thread_pool:
                for _ in thread_pool.imap_unordered(
                    partial(
                        _read_and_save_tile,
                        data_handler=self,
                        output_directory=val_dir,
                    ),
                    val_tiles,
                ):
                    pass

    @staticmethod
    def _create_directory(output_path: Path, dir_name: str, preview: bool = False) -> Path:
        """Create dataset directories for YOLO."""
        cache_image_dir = output_path / dir_name
        cache_image_dir.mkdir(exist_ok=True, parents=True)
        (cache_image_dir / "images").mkdir(exist_ok=True)
        (cache_image_dir / "labels").mkdir(exist_ok=True)
        if preview:
            (cache_image_dir / "bboxes").mkdir(exist_ok=True)
            (cache_image_dir / "seg").mkdir(exist_ok=True)
        return cache_image_dir

    @staticmethod
    def generate_label(tile: Tile, instance: Instance) -> str:
        """
        Generate a valid label for YOLO training.

        For more information about the
        label format, please refer to the documentation:

        - detection: https://docs.ultralytics.com/datasets/detect/
        - segmentation: https://docs.ultralytics.com/datasets/segment/

        Args:
            tile (Tile): Tile to be saved.

        Returns:
            str: labels for YOLO.
        """
        segmentation_labels = [translate_segmentation(seg) for seg in tile.segmentations]
        if instance == Instance.segmentation:
            labels = [
                yolo_label(0, normalize_label(seg.array.ravel(), tile.region.size))
                for seg in segmentation_labels
            ]
        elif instance == Instance.detection:
            labels = [
                yolo_label(
                    0, normalize_label(get_bounding_box_from_contour(seg.array), tile.region.size)
                )
                for seg in segmentation_labels
            ]
        return "\n".join(labels)

    def save_tile(self, tile: Tile, dataset_directory: Path):
        """
        Save tile to file for YOLO training.

        For more information about the dataset structure and
        label format, please refer to the documentation:

        - detection: https://docs.ultralytics.com/datasets/detect/
        - segmentation: https://docs.ultralytics.com/datasets/segment/

        Args:
            tile (Tile): Tile to be saved.
            dataset_directory (Path): Dataset directory.
        """
        if not tile.has_segmentations:
            return
        tile.image.save(dataset_directory / "images" / f"{tile.name}_{tile.tile_number}.png")
        (dataset_directory / "labels" / f"{tile.name}_{tile.tile_number}.txt").write_text(
            self.generate_label(tile, self.instance)
        )
