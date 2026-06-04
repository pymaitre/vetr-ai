"""Base class for the data handler."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Type

import numpy as np
import pandas as pd

from vetr_ai.dataset.base_tile import Tile
from vetr_ai.utils import Instance


class BaseDataHandler(ABC):
    """Handler to export data from different datasets to YOLO training format."""

    def __init__(
        self,
        input_data_directory: Path,
        output_path: Path,
        instance: Instance,
        file_format: str = ".tiff",
        limit: int = 8000,
        num_workers: int = 1,
        train_filename: str = "valid_train.csv",
        output_size: tuple[int, int] = (1280, 1280),
        tile_type: Type[Tile] = Tile,
        classes: dict[str, Any] | None = None,
    ):
        self.input_data_directory: Path = input_data_directory
        """Path to the training folder of the Dataset."""
        self.output_path: Path = output_path
        """Path to output folder which will be used as input for model training."""
        self.num_workers: int = num_workers
        """Number of threads used during processing.

        If set to ``1``, the datahandler runs in single-threaded mode.
        """
        self.df: pd.DataFrame = pd.read_csv(
            self.input_data_directory / train_filename, index_col=0
        ).iloc[:limit]
        """Dataset containing slides to be processed (users can set an upper limit)."""
        self.instance: Instance = instance
        "Model instance (detection/segmentation)."
        self.file_format: str = file_format
        """Format of image files.

        Openslide-compatible formats (e.g.: ".tiff", ".svs") are supported.
        """
        self.output_size: tuple[int, int] = output_size
        """Size of the output tiles (width, height)."""
        self.tile_type: Type[Tile] = tile_type
        """
        Type of tile used when generating the dataset.

        Depending on the dataset structure, different tile types can
        be chosen, e.g. when using geojson labels ``GeojsonTile``
        should be used.
        """
        self.classes: dict[str, Any] | None = classes
        """When specified, convert only specified classes.

        Tile without any of these classes are discarded.
        Each class must specified in the form
        ``class_name: class_values``, where ``class_name``
        is a string representing the class' name that must match one
        of the names defined in ``dataset/classes.py``.
        ``class_values`` is a list of class values: e.g., for Tiff-based
        labels where pixels containing tissue have value 1, 2 or 3,
        ``class_values = [1, 2, 3]``.
        """

    def train_val_split(self, train_ratio: float = 0.8) -> None:
        """
        Split the dataset into train and validation populations.

        Args:
            train_ratio (float): Ratio of slides to be used for the
                training dataset.
        """
        self.train_size: int = int(np.round(len(self.df) * train_ratio))
        """Number of slides in the train dataset."""

    @property
    def train_df(self) -> pd.DataFrame:
        """Train dataset."""
        return self.df.iloc[: self.train_size]

    @property
    def val_df(self) -> pd.DataFrame:
        "Validation dataset."
        return self.df.iloc[self.train_size :]

    @abstractmethod
    def create_dataset(self):
        """Process images and labels and generate a valid train/validation dataset."""
        pass
