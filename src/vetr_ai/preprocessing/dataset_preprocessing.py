"""Preprocessing done at the dataset level."""

import logging
from typing import Any, Callable, Generator

from tqdm import tqdm

from vetr_ai.dataset import Tile
from vetr_ai.utils import Instance

from .parameters import PreprocessingParameters
from .slide_preprocessing import (
    process_full_resolution_slide,
    process_one_tile_slide,
)

logger = logging.getLogger(__name__)

dataset_processing_signature = Callable[[PreprocessingParameters], Generator[Tile, None, None]]


def full_res_preprocess(
    params: PreprocessingParameters,
) -> Generator[Tile, Any, None]:
    """
    Preprocess images at the highest possible resolution.

    Args:
        params (PreprocessingParameters): Input arguments for dataset preprocessing functions.

    Returns:
        Generator[Tile]: Iterator containing all tiles.
    """
    for patient_name in tqdm(params.dataset.index):
        logger.debug(f"patient_name: {patient_name}")
        yield from process_full_resolution_slide(
            patient_name,
            data_directory=params.data_directory,
            instance=params.instance,
            file_format=params.file_format,
            output_size=params.output_size,
            tile_type=params.tile_type,
        )


def low_res_preprocess(
    params: PreprocessingParameters,
) -> Generator[Tile, Any, None]:
    """
    Preprocess images at low resolution.

    One tile per slide is generated.

    Args:
        params (PreprocessingParameters): Input arguments for dataset preprocessing functions.

    Returns:
        Generator[Tile]: Iterator containing all tiles.
    """
    for patient_name in tqdm(params.dataset.index):
        logger.debug(f"patient_name: {patient_name}")
        yield from process_one_tile_slide(
            patient_name,
            data_directory=params.data_directory,
            instance=params.instance,
            file_format=params.file_format,
            output_size=params.output_size,
            tile_type=params.tile_type,
        )
