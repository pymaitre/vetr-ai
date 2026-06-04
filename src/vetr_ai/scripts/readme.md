# Scripts
This folder contains the main scripts to run the complete **Vetr-AI** pipeline for training and evaluating a **YOLO11** model for tissue segmentation on Whole Slide Images (WSI).

Each script corresponds to a specific stage in the workflow: from dataset validation and preprocessing to training, inference, and evaluation.

## `validate_dataset.py`
Validates your dataset listing and folder structure (supports **GeojsonDataset** with `.geojson` labels and **PandaDataset** with `.tiff` masks). It checks that each case listed in the CSV exists and is readable, separating valid from invalid samples.

To run it:
```bash
#Remember to activate the venv before
python src/vetr_ai/scripts/validate_dataset.py --dataset-path "path/to/dataset.csv"
```

## `preprocess.py`
Prepares slides for training by performing tiling, optional rescaling/normalization, and train/val split according to a YAML config. Produces tile datasets and metadata in the specified output directory.

To run it:
```bash
python src/vetr_ai/scripts/preprocess.py --yaml "conf/conf_dataHandler.yml"
```

The config yaml file structure is located in `conf/conf_dataHandler.yml`, you need to set the following parameters:

| Parameter              | Description | Values |
| :---------------- | :------ | ----: |
| datasetPath       |   Path to the dataset directory (Geojson or Panda format)   | string |
| outDir            |   Path where the preprocessed dataset should be saved   | String |
| limit             |  limit of patients to process   | >0 |
| preview           |  If true, save an overlay of the gt mask on the original image   | True/False |
| num_workers       |  Dataloader/tiling workers (`1` = no multiprocessing).         | >=1 |
| csv_report_path   |  Path where to save a csv with general info on the dataset   | string |
| instance          |  Which YOLO model should be used   | "segmentation" / "detection" |
| file_format       |  File format of images. Openslide-compatible formats (e.g.: ".tiff", ".svs") are supported. | string |
| tile_type         |  Which dataset type you're using   | "TiffTile" / "GeojsonTile" |
| model             |  which model the dataset should preprocess   | currently only "Yolo" |
| preprocessing     |  Quality of preprocessing   | "low_res" / "full_res" |
| classes     |  Classes (labels and values) to train models   | {"label1": [val1, val2], "label2": [val3]} |

## `train_yolo.py`
Trains a **YOLO11** model for tissue segmentation using the preprocessed tiles. Reads model, data, and hyperparameters from the YAML config and saves checkpoints and logs.

To run it:
```bash
python src/vetr_ai/scripts/train_yolo.py --yaml "conf/conf_trainYOLO.yml"
```

The config yaml file is located in `conf/conf_trainYOLO.yml`, you need to set the following parameters:

| Parameter              | Description | Values |
| :----------------      | :------                                    | ----: |
| path_conf_dataset      |   Path to the dataset conf file            | string |
| path_weights           |   Path where the weights of YOLO are saved | string |
| epochs                 |  Number of epochs for training             | >0 |
| img_size               |  Input image size                          | >0 |

The yaml configuration file of the dataset is defined by Ultralytics YOLO, you can find an example in `conf/conf_datasetYOLO.yml`:

| Parameter              | Description | Values |
| :----------------      | :------                                    | ----: |
| path      |   Path to the dataset root directory           | string |
| train           |   Path where the train images are located| string |
| val                 |  Path of validation images are located            | string |
| names               |  You should define the class names following a dictionary structure (ex. 0: "tissue", 1:"tumour" etc.)                          | List |

## `predict.py`
Runs inference on WSIs using a trained YOLO11/SAM/SAM2 model. Generates tissue segmentation outputs (e.g., GeoJSON masks compatible with QuPath) and optional visualization artifacts as configured.

To run it:
```bash
python src/vetr_ai/scripts/predict.py --yaml "conf/inference.yml"
```

The config yaml file is located in `conf/conf_inference.yml`, you need to set the following parameters:

| Parameter                        | Description                                | Values |
| :----------------                | :------                                    | ----: |
| image_path                       |   Path to the dataset conf file            | string |
| model_settings.model_path        |   Path where the weights of the model are saved | string |
| model_settings.tile_size         |  Size of tile to run segmentation          | >0     |
| model_settings.tile_stride       |  Number of byte to skip during reading (useful for merging phase of all the tiles, check [here](https://medium.com/@oleg.shipitko/what-does-stride-mean-in-image-processing-bba158a72bcd))| >0 (optional)|
| model_settings.level       |  Resolution level used for inference. The highest resolution level is level 0. | >=0 |
| output_file_path               |  Where to save .geojson segmentation mask                          | string |

Models can also be downloaded from Hugging Face by passing a huggingface_hub reference using the format:
` "hf:<username>/<repo_name>#<path/to/model.pt>" `

Currently supported models are YOLO, SAM, SAM2.

## `evaluate_model.py`
Evaluates segmentation performance against ground truth (currently `.tiff` and `.geojson` masks supported), computing metrics such as **IoU** and **Dice** and summarizing results.
To run it:
```bash
python src/vetr_ai/scripts/evaluate_model.py --yaml "conf/conf_evaluator.yml"
```

The config yaml file is located in `conf/conf_evaluator.yml`, you need to set the following parameters:

| Parameter              | Description                                             | Values |
| :----------------      | :------                                                 | ----:  |
| path_gt                |  Path to the ground truth mask .tiff                    | string |
| path_predicted         |  Path to the predicted mask .geojson                    | string |
| path_original          |  Path to the original image .tiff                       | string |
| path_output            |  Path where to save the overlay result                  | string |
