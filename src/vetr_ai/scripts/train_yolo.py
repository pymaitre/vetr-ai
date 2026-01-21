import yaml
from ultralytics import YOLO

from vetr_ai.prediction.functions import resolve_model_path
from vetr_ai.utils import parse_args


def main(conf):
    """
    Launch training for YOLO.
    A conf loaded from a yaml is required, the structure is defined in conf/conf_trainYOLO.yml
    """
    model_path = resolve_model_path(conf["path_weights"])
    model = YOLO(model_path)
    results = model.train(
        data=conf["path_conf_dataset"], epochs=conf["epochs"], imgsz=conf["img_size"]
    )
    return results


if __name__ == "__main__":
    arguments = parse_args("-y", "--yaml", "Path to YOLO training config")
    conf = yaml.safe_load(arguments.yaml.read_text())
    results = main(conf)
