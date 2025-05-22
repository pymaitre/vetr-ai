from pathlib import Path
from typing import Callable, Type

import numpy as np

from vetr_ai import get_mask_array_from_slide_region
from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.tile import Region, Tile

patient_processing_signature = Callable[[str, Path, Instance, tuple[int, int]], list[Tile]]


def process_one_tile_patient(
    patient_name: str,
    data_directory: Path,
    instance: Instance,
    output_size: tuple[int, int],
    tile_type: Type[Tile],
):
    region = Region(out_size=output_size)
    return [
        tile_type(
            patient_name=patient_name,
            tile_number=0,
            base_dir=data_directory,
            instance=instance,
            region=region,
        )
    ]


def process_full_resolution_patient(
    patient_name: str,
    data_directory: Path,
    instance: Instance,
    output_size: tuple[int, int],
    tile_type: Type[Tile],
) -> list[Tile]:
    full_tile = Tile(
        patient_name=patient_name,
        tile_number=0,
        base_dir=data_directory,
        instance=instance,
        region=Region(),
    )

    tiles = []
    tile_number = 0
    for x in range(0, full_tile.image_size[0] - output_size[0], output_size[0]):
        for y in range(0, full_tile.image_size[1] - output_size[1], output_size[1]):
            region = Region(out_size=output_size, origin=(np.asarray((x, y))), size=output_size)
            tiles.append(
                tile_type(
                    patient_name=patient_name,
                    tile_number=tile_number,
                    base_dir=data_directory,
                    instance=instance,
                    region=region,
                )
            )
            tile_number += 1
    return tiles


def process_quarter_patient(
    patient_name: str,
    data_directory: Path,
    instance: Instance,
    output_size: tuple[int, int],
    tile_type: Type[Tile],
) -> list[Tile]:
    full_tile = Tile(
        patient_name=patient_name,
        tile_number=0,
        base_dir=data_directory,
        instance=instance,
        region=Region(),
    )

    quarter_size = (np.array(full_tile.image_size) / 2).astype(int)
    quarters = [
        (0, 0, *quarter_size),
        (quarter_size[0], 0, *quarter_size),
        (0, quarter_size[1], *quarter_size),
        (*quarter_size[::-1], *quarter_size),
    ]
    counts = []
    for quarter in quarters:
        mask_array = get_mask_array_from_slide_region(full_tile._mask_slide, quarter)
        counts.append(mask_array.sum())
    best_quarter = np.argmax(counts)

    tiles = []
    tile_number = 0
    for x in range(0, quarter_size[0] - output_size[0], output_size[0]):
        for y in range(0, quarter_size[1] - output_size[1], output_size[1]):
            region = Region(
                out_size=output_size,
                origin=(np.asarray((x, y)) + quarters[best_quarter][:2]),
                size=output_size,
            )
            tiles.append(
                tile_type(
                    patient_name=patient_name,
                    tile_number=tile_number,
                    base_dir=data_directory,
                    instance=instance,
                    region=region,
                )
            )
            tile_number += 1
    return tiles
