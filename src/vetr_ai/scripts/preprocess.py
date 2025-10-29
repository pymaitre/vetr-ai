import argparse
from pathlib import Path
from typing import Optional, Type

import yaml

from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.preprocessing import (
    dataset_processing_signature,
    full_res_preprocess,
    low_res_preprocess,
)
from vetr_ai.data_handler.tile import GeojsonYoloTile, PandaYoloTile, Tile
from vetr_ai.data_handler.yolo_handler import BaseDataHandler, YoloDataHandler
from vetr_ai.utils import argparse


def instance_from_str(instance_name: str) -> Instance:
    instance_map = {
        "detection": Instance.detection,
        "segmentation": Instance.segmentation,
    }
    return instance_map[instance_name]


def tile_type_from_str(tile_type_name: str) -> Type[Tile]:
    tile_type_map = {
        "PandaYoloTile": PandaYoloTile,
        "GeojsonYoloTile": GeojsonYoloTile,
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
        args = argparse("-y", "--yaml", "File containing constant parameters used by the script")
        yaml_file_path = args.yaml
        conf = yaml.safe_load(yaml_file_path.read_text())
    dataset_path = Path(conf["datasetPath"])
    instance = instance_from_str(conf.get("instance", "segmentation"))
    tile_type = tile_type_from_str(conf.get("tile_type", "PandaYoloTile"))
    model = model_from_str(conf.get("model", "Yolo"))
    preprocessing = preprocessor_from_str(conf.get("preprocessing", "low_res"))

    handler = model(dataset_path, Path(conf["outDir"]), instance=instance, tile_type=tile_type)
    handler.train_val_split()
    handler.create_dataset(preprocessing)


if __name__ == "__main__":
    preprocess()
