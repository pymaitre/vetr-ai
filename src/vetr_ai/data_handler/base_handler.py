"""Base class for the data handler."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import Instance


class BaseDataHandler(ABC):
    def __init__(
        self,
        input_data_directory: Path,
        output_path: Path,
        instance: Instance,
        limit: int = 8000,
        num_workers: int = 1,
        train_filename: str = "valid_train.csv",
    ):
        """
        Handler to export data from PANDA dataset to YOLO training format

        :param input_data_directory: path to the training folder to the Dataset.
        :type input_path: pathlib.Path
        :param output_path: path to output folder which will be used as input for the model.
        :type output_path: pathlib.Path
        :param instance: Model instance (detection/segmentation).
        :type instance: Instance
        :param limit: number of patients considered for the creation of the dataset.
        :type limit: int
        :param num_workers: number of threads used during processing.
        :type num_workers: int
        :param train_filename: Name of the csv file containing valid images and labels.
        :type train_filename: str
        """
        self.input_data_directory = input_data_directory
        self.output_path = output_path
        self.num_workers = num_workers
        self.df = pd.read_csv(self.input_data_directory / train_filename, index_col=0).iloc[:limit]
        self.instance = instance

    def train_val_split(self, train_ratio: float = 0.8) -> None:
        self.train_size = int(np.round(len(self.df) * train_ratio))

    @property
    def train_df(self):
        return self.df.iloc[: self.train_size]

    @property
    def val_df(self):
        return self.df.iloc[self.train_size :]

    @abstractmethod
    def create_dataset(self):
        pass
