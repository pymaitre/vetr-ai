"""Reference script for generating predicted TIFF files using YOLO."""

import logging
from pathlib import Path
from typing import Callable, Optional
import argparse
import tempfile

import yaml

from tiling_python.prediction import YoloPredictor, functions
from tiling_python.tiff_writer import PyramidalTiffWriter

logger = logging.getLogger(__name__)


def parse_args(args=None):
    """
    Parse command line arguments.

    :param args: arguments
    :return: None
    """
    arg_parser = argparse.ArgumentParser(__doc__)
    arg_parser.add_argument(
        "-y",
        "--yaml",
        help="File containing parameters used by the script",
        type=Path,
    )

    return arg_parser.parse_args(args)


def predict(conf: Optional[dict] = None, prediction_function: Optional[Callable] = None):
    """Generate predicted image from a given configuration."""
    if conf is None:
        arguments = parse_args()
        yaml_path = arguments.yaml
        conf = yaml.safe_load(yaml_path.read_text())
    yolo_predictor = YoloPredictor.from_configuration(conf)
    if prediction_function is None:
        yolo_predictor.prediction_generator = functions.color_background
    else:
        yolo_predictor.prediction_generator = prediction_function

    tiff_writer = PyramidalTiffWriter(**conf["output_settings"])
    tiff_writer.image_size = (
        yolo_predictor.output_image_size[1],
        yolo_predictor.output_image_size[0],
        3,
    )
    with tempfile.TemporaryDirectory() as tmpdirname:
        temp_file_path = Path(tmpdirname) / "prediction.tiff"
        logger.debug(f"Saving prediction to {temp_file_path}")
        yolo_predictor.predict(temp_file_path)
        tiff_writer.write(temp_file_path, Path(conf["output_file_path"]))


if __name__ == "__main__":
    predict()
