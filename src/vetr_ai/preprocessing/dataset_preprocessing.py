"""Preprocessing done at the dataset level."""

import logging
from pathlib import Path
from typing import Any, Callable, Generator, Type

import pandas as pd
from tqdm import tqdm

from vetr_ai.data_handler import Instance
from vetr_ai.dataset import Tile

from .slide_preprocessing import (
    process_full_resolution_slide,
    process_one_tile_slide,
)

logger = logging.getLogger(__name__)

dataset_processing_signature = Callable[
    [pd.DataFrame, Path, Instance, tuple[int, int], Type[Tile]], Generator[Tile, None, None]
]


def full_res_preprocess(
    dataset: pd.DataFrame,
    data_directory: Path,
    instance: Instance,
    output_size: tuple[int, int] = (1280, 1280),
    tile_type: Type[Tile] = Tile,
) -> Generator[Tile, Any, None]:
    """
    Preprocess images at the highest possible resolution.

    Args:
        dataset (pd.DataFrame): Dataset to be preprocessed.
        data_directory (Path): Dataset directory, containing
            images and labels.
        instance (Instance): Either detection or segmentation.
        output_size (tuple[int, int]): Size of the generated
            tiles (width, height).
        tile_type (Type[Tile]): Type of tile to use (depending)
            on the dataset structure.

    Returns:
        Generator[Tile]: Iterator containing all tiles.
    """
    for patient_name in tqdm(dataset.index):
        logger.debug(f"patient_name: {patient_name}")
        yield from process_full_resolution_slide(
            patient_name,
            data_directory=data_directory,
            instance=instance,
            output_size=output_size,
            tile_type=tile_type,
        )


def low_res_preprocess(
    dataset: pd.DataFrame,
    data_directory: Path,
    instance: Instance,
    output_size: tuple[int, int] = (1280, 1280),
    tile_type: Type[Tile] = Tile,
) -> Generator[Tile, Any, None]:
    """
    Preprocess images at low resolution.

    One tile per slide is generated.

    Args:
        dataset (pd.DataFrame): Dataset to be preprocessed.
        data_directory (Path): Dataset directory, containing
            images and labels.
        instance (Instance): Either detection or segmentation.
        output_size (tuple[int, int]): Size of the generated
            tiles (width, height).
        tile_type (Type[Tile]): Type of tile to use (depending)
            on the dataset structure.

    Returns:
        Generator[Tile]: Iterator containing all tiles.
    """
    for patient_name in tqdm(dataset.index):
        logger.debug(f"patient_name: {patient_name}")
        yield from process_one_tile_slide(
            patient_name,
            data_directory=data_directory,
            instance=instance,
            output_size=output_size,
            tile_type=tile_type,
        )
