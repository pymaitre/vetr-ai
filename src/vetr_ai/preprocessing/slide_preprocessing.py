"""Preprocess images at slide level."""

import itertools
from pathlib import Path
from typing import Any, Callable, Generator, Type

import numpy as np

from vetr_ai import get_mask_array_from_slide_region
from vetr_ai.dataset import Region, Tile
from vetr_ai.utils import Instance

patient_processing_signature = Callable[[str, Path, Instance, tuple[int, int]], list[Tile]]


def process_one_tile_slide(
    patient_name: str,
    data_directory: Path,
    instance: Instance,
    file_format: str,
    output_size: tuple[int, int],
    tile_type: Type[Tile],
) -> Generator[Tile, Any, None]:
    """
    Preprocess images at low resolution.

    One tile per slide is generated.

    Args:
        patient_name (str): Identifier of the slide.
        data_directory (Path): Dataset directory, containing
            images and labels.
        instance (Instance): Either detection or segmentation.
        output_size (tuple[int, int]): Size of the generated
            tiles (width, height).
        tile_type (Type[Tile]): Type of tile to use (depending)
            on the dataset structure.

    Returns:
        Generator[Tile]: Iterator containing the tile.
    """
    region = Region(out_size=output_size)
    yield tile_type(
        name=patient_name,
        file_format=file_format,
        tile_number=0,
        base_dir=data_directory,
        instance=instance,
        region=region,
    )


def process_full_resolution_slide(
    patient_name: str,
    data_directory: Path,
    instance: Instance,
    file_format: str,
    output_size: tuple[int, int],
    tile_type: Type[Tile],
    tile_size: tuple[int, int] | None = None,
) -> Generator[Tile, Any, None]:
    """
    Preprocess images at the highest possible resolution.

    Args:
        patient_name (str): Identifier of the slide.
        data_directory (Path): Dataset directory, containing
            images and labels.
        instance (Instance): Either detection or segmentation.
        output_size (tuple[int, int]): Size of the generated
            tiles (width, height).
        tile_type (Type[Tile]): Type of tile to use (depending)
            on the dataset structure.
        tile_size (tuple[int, int] | None): Size of the tile
            at the highest resolution level. When set to ``None``,
            the size of the tile is assumed to be equal to the
            output size.

    Returns:
        Generator[Tile]: Iterator containing all non-empty tiles.
    """
    full_tile = tile_type(
        name=patient_name,
        file_format=file_format,
        tile_number=0,
        base_dir=data_directory,
        instance=instance,
        region=Region(),
    )
    image_size = full_tile.image_size
    image_slide = full_tile.image_slide
    mask_slide = full_tile.mask_slide
    annotations_df = full_tile.annotations_df
    if tile_size is None:
        tile_size = output_size
    for tile_number, (x, y) in enumerate(
        itertools.product(
            range(0, full_tile.image_size[0] - tile_size[0] + 1, tile_size[0]),
            range(0, full_tile.image_size[1] - tile_size[1] + 1, tile_size[1]),
        ),
    ):
        region = Region(out_size=output_size, origin=(x, y), size=tile_size)
        yield tile_type(
            name=patient_name,
            file_format=file_format,
            tile_number=tile_number,
            base_dir=data_directory,
            instance=instance,
            region=region,
            image_size=image_size,
            image_slide=image_slide,
            mask_slide=mask_slide,
            annotations_df=annotations_df,
        )


def process_quarter_slide(
    patient_name: str,
    data_directory: Path,
    instance: Instance,
    file_format: str,
    output_size: tuple[int, int],
    tile_type: Type[Tile],
) -> Generator[Tile, Any, None]:
    full_tile = Tile(
        name=patient_name,
        file_format=file_format,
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

    for tile_number, (x, y) in enumerate(
        itertools.product(
            range(0, quarter_size[0] - output_size[0], output_size[0]),
            range(0, quarter_size[1] - output_size[1], output_size[1]),
        ),
    ):
        region = Region(
            out_size=output_size,
            origin=(np.asarray((x, y)) + quarters[best_quarter][:2]),
            size=output_size,
        )
        yield tile_type(
            name=patient_name,
            file_format=file_format,
            tile_number=tile_number,
            base_dir=data_directory,
            instance=instance,
            region=region,
        )
