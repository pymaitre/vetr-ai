"""Enumeration of possible label class types."""

from enum import Enum


class LabelClasses(Enum):
    """
    Map of all possible annotated classes.

    Values above 100 are not given to Yolo during training,
    and are just used for generating a diversified dataset.
    """

    benign_tissue = 0
    cancerous_tissue = 1
    tissue = 10
    clean_background = 101
    stained_background = 102
    pen_mark = 103
    blurred_tissue = 104
