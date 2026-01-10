"""Utility functions and classes used by the datahandler."""

from enum import Enum, auto

__all__ = ["Instance"]


class Instance(Enum):
    """Supported model output types."""

    detection = auto()
    """Generate bounding boxes for detected objects."""
    segmentation = auto()
    """Segment detected objects."""
