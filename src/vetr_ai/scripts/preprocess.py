import argparse
import time
from pathlib import Path
from typing import Optional, Type

import yaml

from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.preprocessing import (
    dataset_processing_signature,
    full_res_preprocess,
    low_res_preprocess,
)
from vetr_ai.data_handler.tile import HsrYoloTile, PandaYoloTile, Tile
from vetr_ai.data_handler.yolo_handler import BaseDataHandler, YoloDataHandler


def instance_from_str(instance_name: str) -> Instance:
    instance_map = {
        "detection": Instance.detection,
        "segmentation": Instance.segmentation,
    }
    return instance_map[instance_name]


def tile_type_from_str(tile_type_name: str) -> Type[Tile]:
    tile_type_map = {
        "PandaYoloTile": PandaYoloTile,
        "HsrYoloTile": HsrYoloTile,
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
    if conf is None:
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "-y",
            "--yaml",
            help="File containing constant parameters used by the script",
            type=Path,
        )
        args = parser.parse_args()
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
    start = time.time()
    preprocess()
    print(f"> {time.time() - start:.2f}s")
