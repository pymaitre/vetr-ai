from pathlib import Path
from typing import Type

import pandas as pd

from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.preprocessing import (
    process_full_resolution_patient,
    process_one_tile_patient,
)
from vetr_ai.data_handler.tile import Tile


def full_res_preprocess(
    dataset: pd.DataFrame,
    data_directory: Path,
    instance: Instance,
    output_size: tuple[int, int] = (1280, 1280),
    tile_type: Type[Tile] = Tile,
):
    for patient_name in dataset.index:
        patient_tiles = process_full_resolution_patient(
            patient_name,
            data_directory=data_directory,
            instance=instance,
            output_size=output_size,
            tile_type=tile_type,
        )
        for tile in patient_tiles:
            yield tile


def low_res_preprocess(
    dataset: pd.DataFrame,
    data_directory: Path,
    instance: Instance,
    output_size: tuple[int, int] = (1280, 1280),
    tile_type: Type[Tile] = Tile,
):
    for patient_name in dataset.index:
        patient_tiles = process_one_tile_patient(
            patient_name,
            data_directory=data_directory,
            instance=instance,
            output_size=output_size,
            tile_type=tile_type,
        )
        for tile in patient_tiles:
            yield tile
