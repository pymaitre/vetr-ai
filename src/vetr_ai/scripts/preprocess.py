import argparse
from pathlib import Path
from typing import Optional

import yaml

from vetr_ai.data_handler import Instance
from vetr_ai.data_handler.preprocessing.dataset_preprocessing import (
    process_one_tile_patient,
)
from vetr_ai.data_handler.tile import PandaYoloTile
from vetr_ai.data_handler.yolo_handler import YoloDataHandler
from vetr_ai.utils import argparse

def preprocess(conf: Optional[dict] = None):
    if conf is None:
        args = argparse("-y","--yaml","File containing constant parameters used by the script")
        yaml_file_path = args.yaml
        conf = yaml.safe_load(yaml_file_path.read_text())
    dataset_path = Path(conf["datasetPath"])

    handler = YoloDataHandler(
        dataset_path, Path(conf["outDir"]), instance=Instance.segmentation, tile_type=PandaYoloTile
    )
    handler.train_val_split()
    handler.create_dataset(process_one_tile_patient)


if __name__ == "__main__":
    #import time

    #start = time.time()
    preprocess()
    #print(f"> {time.time() - start:.2f}s")
