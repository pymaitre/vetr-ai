from pathlib import Path

import numpy as np
from openslide import open_slide
import pandas as pd
from PIL import Image
import PIL
from tqdm import tqdm


def read_train_csv(dataset_path: Path) -> pd.DataFrame:
    return pd.read_csv(dataset_path / "train.csv")


def check_slide(slide_path: Path):
    is_valid = True
    exists = True
    size = np.nan
    try:
        image_slide = open_slide(slide_path)
        size = image_slide.level_dimensions[0]
    except FileNotFoundError:
        is_valid = False
        exists = False
    except PIL.UnidentifiedImageError:
        is_valid = False
    except ValueError:
        is_valid = False
    return is_valid, exists, size


def split_patients(original_dataset: pd.DataFrame, dataset_path: Path):
    Image.MAX_IMAGE_PIXELS = None
    valid_patients = []
    invalid_patients = []
    for row in tqdm(original_dataset.index):
        patient_id = original_dataset.loc[row, "image_id"]
        valid_image, has_image, image_size = check_slide(
            dataset_path / "train_images" / f"{patient_id}.tiff"
        )
        valid_label, has_label, label_size = check_slide(
            dataset_path / "train_label_masks" / f"{patient_id}_mask.tiff"
        )
        valid_size = image_size == label_size
        is_valid = valid_size & valid_image & valid_label
        if is_valid:
            valid_patients.append(row)
            continue
        invalid_patients.append(
            {
                "image_id": patient_id,
                "has_image": has_image,
                "has_label": has_label,
                "image_size": image_size,
                "label_size": label_size,
            }
        )
    valid_dataset = original_dataset.loc[valid_patients]
    invalid_dataset = pd.merge(original_dataset, pd.DataFrame(invalid_patients), on="image_id")
    return valid_dataset, invalid_dataset


def validate_dataset(dataset_path: Path):
    """
    Validate dataset, separating valid patients from invalid ones.

    The dataset has the following folder structure:
        - dataset_path/
            - train.csv
            - train_images/
            - train_label_masks/
    Invalid patients might be missing labels.
    """
    csv_dataset = read_train_csv(dataset_path)
    valid_dataset, invalid_dataset = split_patients(csv_dataset, dataset_path)
    valid_dataset.to_csv(dataset_path / "valid_train.csv", index=False)
    invalid_dataset.to_csv(dataset_path / "error_train.csv", index=False)
