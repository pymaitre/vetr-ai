"""Class for data handling with Yolo models."""

from functools import partial
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Callable, Generator, Type

import cv2
import pandas as pd

from vetr_ai.data_handler import BaseDataHandler
from vetr_ai.dataset import Tile
from vetr_ai.preprocessing import PreprocessingParameters
from vetr_ai.utils import Instance

from .utils import (
    get_bounding_box_from_contour,
    normalize_label,
    translate_segmentation,
    yolo_label,
)


def _read_and_save_tile(patient_tile: Tile, data_handler: BaseDataHandler, output_directory: Path):
    """Read tile data and save them to the dataset directory."""
    patient_tile.read_data(classes=data_handler.classes)
    data_handler.save_tile(patient_tile, output_directory)


class YoloDataHandler(BaseDataHandler):
    """Handler to export data from different datasets to YOLO training format."""

    def _create_dataset_subset(
        self,
        preprocessor: Callable[
            [pd.DataFrame, Path, Instance, tuple[int, int], Type[Tile]], Generator[Tile, None, None]
        ],
        subset_df: pd.DataFrame,
        subset_name: str,
    ):
        """Process images and labels for each subset (train/validation)."""
        subset_dir = self._create_directory(self.output_path, f"{subset_name}_images")
        subset_tiles = preprocessor(
            PreprocessingParameters(
                dataset=subset_df,
                data_directory=self.input_data_directory,
                instance=self.instance,
                file_format=self.file_format,
                output_size=self.output_size,
                tile_type=self.tile_type,
            )
        )
        if self.num_workers == 1:
            for pat in subset_tiles:
                _read_and_save_tile(
                    patient_tile=pat, data_handler=self, output_directory=subset_dir
                )
        else:
            with Pool(self.num_workers) as thread_pool:
                for _ in thread_pool.imap_unordered(
                    partial(
                        _read_and_save_tile,
                        data_handler=self,
                        output_directory=subset_dir,
                    ),
                    subset_tiles,
                ):
                    pass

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
        self._create_dataset_subset(
            preprocessor=preprocessor, subset_df=self.train_df, subset_name="train"
        )
        self._create_dataset_subset(
            preprocessor=preprocessor, subset_df=self.val_df, subset_name="val"
        )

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
                yolo_label(seg.class_id, normalize_label(seg.array.ravel(), tile.region.size))
                for seg in segmentation_labels
            ]
        elif instance == Instance.detection:
            labels = [
                yolo_label(
                    seg.class_id,
                    normalize_label(get_bounding_box_from_contour(seg.array), tile.region.size),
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
        cv2.imwrite(
            dataset_directory / "images" / f"{tile.name}_{tile.tile_number}.png",
            cv2.cvtColor(tile.image, cv2.COLOR_RGB2BGR),
        )
        (dataset_directory / "labels" / f"{tile.name}_{tile.tile_number}.txt").write_text(
            self.generate_label(tile, self.instance)
        )
