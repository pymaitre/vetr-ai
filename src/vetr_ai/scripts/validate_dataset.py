"""Validate panda dataset."""

import argparse
from pathlib import Path

from vetr_ai.dataset import validate_dataset


def parse_args(args=None):
    """
    Parse command line arguments.

    :param args: arguments
    :return: None
    """
    arg_parser = argparse.ArgumentParser(__doc__)
    arg_parser.add_argument(
        "-p",
        "--dataset-path",
        help="Path containing the panda dataset",
        type=Path,
    )
    return arg_parser.parse_args(args)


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
    arguments = parse_args()
    dataset_path = arguments.dataset_path
    validate_dataset(dataset_path)


if __name__ == "__main__":
    main()
