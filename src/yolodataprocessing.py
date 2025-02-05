from yoloDataHandler import YoloDataHandler
from pathlib import Path
import yaml
import argparse
# Main function
def main(conf):
    dataset_path = Path(conf["datasetPath"])
    out_dir = Path(conf["outDir"])
    preview = conf["preview"]
    limit = conf["limit"]
    change_ratio = conf["change_ratio"]
    num_workers = conf["num_workers"]
    datahandler = YoloDataHandler(input_path=dataset_path, output_path= out_dir, limit= limit, num_workers = num_workers, change_ratio=change_ratio)
    datahandler.create_yoloDataset(preview=preview) 

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-y",
        "--yaml",
        help="File containing constant parameters used by the script",
        type=Path,
    )
    args = parser.parse_args()
    yaml_file_path = args.yaml
    # Reading the yaml file, returning a dictionary
    with open(yaml_file_path, "r") as file:
        conf = yaml.safe_load(file)
    main(conf)
    print('Done!')