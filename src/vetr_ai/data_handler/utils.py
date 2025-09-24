"""Utility functions and classes used by the datahandler."""

from enum import Enum, auto


class Instance(Enum):
    detection = auto()
    segmentation = auto()
