from pathlib import Path
from typing import Any, Callable, Generator, Type

import pandas as pd

from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.preprocessing import (
    process_full_resolution_patient,
    process_one_tile_patient,
)
from vetr_ai.data_handler.tile import Tile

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
    for patient_name in dataset.index:
        yield from process_full_resolution_patient(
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
    for patient_name in dataset.index:
        yield from process_one_tile_patient(
            patient_name,
            data_directory=data_directory,
            instance=instance,
            output_size=output_size,
            tile_type=tile_type,
        )
