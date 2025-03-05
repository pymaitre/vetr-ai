from tiling_python.dataHandler import YoloDataHandler
from pathlib import Path
from tiling_python.utils import check_patients
import yaml
import argparse
def main(conf):
    dataset_path = Path(conf["datasetPath"])
    out_dir = Path(conf["outDir"])
    preview = conf["preview"]
    limit = conf["limit"]
    num_workers = conf["num_workers"]
    report_path = Path(conf["csv_report_path"])
    report = Path(report_path / "patient_errors.csv")
    if not(report.is_file()): 
        patients_ok, others = check_patients(dataset_path)
        print("Patients ok: ", len(patients_ok))
        print("Patients with errors: ", len(others))
        
    datahandler = YoloDataHandler(input_path=dataset_path, output_path= out_dir, limit= limit, num_workers = num_workers)
    datahandler.create_yolo_dataset(preview=preview) 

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
    conf = yaml.safe_load(yaml_file_path.read_text())
    main(conf)
    print('Done!')