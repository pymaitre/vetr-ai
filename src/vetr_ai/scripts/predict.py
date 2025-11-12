"""Reference script for generating predicted TIFF files using YOLO."""

import logging
from pathlib import Path
from typing import Optional

import yaml

from vetr_ai.prediction.segmentation_predictor import YoloSegmPredictor
from vetr_ai.utils import parse_args

logger = logging.getLogger(__name__)


def predict(conf: Optional[dict] = None):
    """Generate predicted segmentation/bounding box for a given configuration."""
    if conf is None:
        arguments = parse_args("-y", "--yaml", "File containing parameters used by the script")
        yaml_path = arguments.yaml
        conf = yaml.safe_load(yaml_path.read_text())

    yolo_predictor = YoloSegmPredictor.from_configuration(conf)
    yolo_predictor.predict(Path(conf["output_file_path"]))


if __name__ == "__main__":
    predict()
