"""Input arguments for dataset preprocessing functions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Type

import pandas as pd

from vetr_ai.dataset import Tile
from vetr_ai.utils import Instance


@dataclass
class PreprocessingParameters:
    """Input arguments for dataset preprocessing functions."""

    dataset: pd.DataFrame
    """Dataset to be preprocessed."""
    data_directory: Path
    """Dataset directory, containing images and labels."""
    instance: Instance
    """Either detection or segmentation."""
    file_format: str
    """Format of image files.

    Openslide-compatible formats (e.g.: ".tiff", ".svs") are supported.
    """
    output_size: tuple[int, int] = (1280, 1280)
    """Size of the generated tiles (width, height)."""
    tile_type: Type[Tile] = Tile
    """Type of tile to use (depending) on the dataset structure."""
