"""Validate panda dataset."""

import argparse
from pathlib import Path

from vetr_ai.dataset import validate_dataset
from vetr_ai.utils import parse_args

def main():
    """
    Validate dataset, separating valid patients from invalid ones.

    The dataset has the following folder structure:
        - dataset_path/
            - train.csv
            - train_images/
            - train_label_masks/
    Invalid patients might be missing labels.
    """
    arguments = parse_args("-p", "--dataset-path", "Path containing the panda dataset")
    dataset_path = arguments.dataset_path
    validate_dataset(dataset_path)


if __name__ == "__main__":
    main()
