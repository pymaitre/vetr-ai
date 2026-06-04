from pathlib import Path
from typing import Optional, Type

import yaml

from vetr_ai.data_handler.yolo.handler import BaseDataHandler, YoloDataHandler
from vetr_ai.dataset import GeojsonTile, TiffTile, Tile
from vetr_ai.preprocessing import (
    dataset_processing_signature,
    full_res_preprocess,
    low_res_preprocess,
)
from vetr_ai.utils import Instance, parse_args


def instance_from_str(instance_name: str) -> Instance:
    instance_map = {
        "detection": Instance.detection,
        "segmentation": Instance.segmentation,
    }
    return instance_map[instance_name]


def tile_type_from_str(tile_type_name: str) -> Type[Tile]:
    tile_type_map = {
        "TiffTile": TiffTile,
        "GeojsonTile": GeojsonTile,
    }
    return tile_type_map[tile_type_name]


def model_from_str(model_name: str) -> Type[BaseDataHandler]:
    model_map = {
        "Yolo": YoloDataHandler,
    }
    return model_map[model_name]


def preprocessor_from_str(preprocessor_name: str) -> dataset_processing_signature:
    preprocessor_map = {
        "low_res": low_res_preprocess,
        "full_res": full_res_preprocess,
    }
    return preprocessor_map[preprocessor_name]


def preprocess(conf: Optional[dict] = None):
    """
    This function prepares a dataset formatted in either the **Geojson** or **PANDA** style
    to be used for model training (e.g., YOLO-based segmentation or detection models).
    It handles dataset splitting, tiling, and preprocessing according to the configuration
    defined in a YAML file (to be modified at /source/conf_dataHandler.yml).
    """
    if conf is None:
        arguments = parse_args("-y", "--yaml", "File containing parameters used by the script")
        yaml_file_path = arguments.yaml
        conf = yaml.safe_load(yaml_file_path.read_text())
    dataset_path = Path(conf["datasetPath"])
    instance = instance_from_str(conf.get("instance", "segmentation"))
    tile_type = tile_type_from_str(conf.get("tile_type", "TiffTile"))
    model = model_from_str(conf.get("model", "Yolo"))
    preprocessing = preprocessor_from_str(conf.get("preprocessing", "low_res"))
    file_format = conf.get("file_format", ".tiff")

    handler = model(
        dataset_path,
        Path(conf["outDir"]),
        instance=instance,
        file_format=file_format,
        limit=conf.get("limit", 8000),
        num_workers=conf.get("num_workers", 1),
        train_filename=conf.get("train_filename", "valid_train.csv"),
        tile_type=tile_type,
        classes=conf.get("classes", None),
    )
    handler.train_val_split()
    handler.create_dataset(preprocessing)


if __name__ == "__main__":
    preprocess()
