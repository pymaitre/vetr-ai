"""Reference script for generating predicted TIFF files using YOLO."""

import logging
from pathlib import Path
from typing import Optional

import yaml
from openslide import open_slide

from vetr_ai.prediction import WsiPredictor
from vetr_ai.utils import parse_args

logger = logging.getLogger(__name__)


def predict(conf: Optional[dict] = None):
    """Generate predicted segmentation/bounding box for a given configuration."""
    if conf is None:
        arguments = parse_args("-y", "--yaml", "File containing parameters used by the script")
        yaml_path = arguments.yaml
        conf = yaml.safe_load(yaml_path.read_text())

    yolo_predictor = WsiPredictor.from_configuration(conf)
    image_path = Path(conf["image_path"])
    prediction = yolo_predictor.predict(image_path)

    output_path = Path(conf["output_file_path"])
    if output_path.suffix == "":
        output_path = output_path / f"{image_path.stem}.geojson"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_slide = open_slide(image_path)
    slide_properties = image_slide.properties
    if "openslide.bounds-x" in slide_properties and "openslide.bounds-y" in slide_properties:
        x_offset = int(slide_properties["openslide.bounds-x"])
        y_offset = int(slide_properties["openslide.bounds-y"])
        prediction["geometry"] = prediction.geometry.translate(xoff=-x_offset, yoff=-y_offset)
    with open(output_path.parent / f"{output_path.stem}.geojson", "w") as f:
        f.write(prediction.to_json(na="drop"))


if __name__ == "__main__":
    predict()
