"""tiling_python."""

import importlib.metadata as im

from .contours import (
    get_multipolygon_from_mask_slide,
    get_contours_from_multipolygon,
    get_external_contours_from_multipolygon,
)
from .utils import get_array_from_slide_region, get_mask_array_from_slide_region

__version__ = im.version(__package__)
