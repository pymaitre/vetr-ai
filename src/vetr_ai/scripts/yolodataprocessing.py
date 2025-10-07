from pathlib import Path

import yaml

from vetr_ai.dataHandler import YoloDataHandler
from vetr_ai.utils import parse_args


def main(conf):
    """
    Launch the processing routine to create the dataset to train a YOLO model.
    The required .yml config is defined in conf/conf_dataHandler
    """
    dataset_path = Path(conf["datasetPath"])
    out_dir = Path(conf["outDir"])
    preview = conf["preview"]
    limit = conf["limit"]
    num_workers = conf["num_workers"]
    report_path = Path(conf["csv_report_path"])
    report = Path(report_path / "patient_errors.csv")

    datahandler = YoloDataHandler(
        input_path=dataset_path, output_path=out_dir, limit=limit, num_workers=num_workers
    )
    datahandler.create_yolo_dataset(preview=preview)


if __name__ == "__main__":
    args = parse_args("-y", "--yaml", "File containing constant parameters used by the script")
    yaml_file_path = args.yaml
    conf = yaml.safe_load(yaml_file_path.read_text())
    main(conf)
    print("Done!")
