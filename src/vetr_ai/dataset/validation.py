"""Validate datsets, excluding slides with corrupt/missing files."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
from openslide import open_slide
from PIL import Image
from tqdm import tqdm


def read_train_csv(dataset_path: Path) -> pd.DataFrame:
    """
    Read the original dataset csv.

    Args:
        dataset_path (Path): Path of the folder containing the dataset.
    Returns:
        pd.DataFrame: Original dataframe containing all patients.
    """
    return pd.read_csv(dataset_path / "train.csv")


def check_slide(slide_path: Path) -> tuple[bool, bool, tuple[int, int]]:
    """
    Check whether the slide is valid or not.

    Invalid slides have missing image/label or generate
    exceptions when trying to open them with ``openslide``.
    Args:
        slide_path (Path): Path of the WSI.
    Returns:
        tuple[bool, bool, tuple[int, int]]: A tuple showing:
            - if the slide is valid.
            - if the file exists.
            - the slide size.
    """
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
    except Image.DecompressionBombError:
        is_valid = False
    return is_valid, exists, size


def split_patients(
    original_dataset: pd.DataFrame, dataset_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split patient slides between valid and invalid.

    Args:
        original_dataset (pd.DataFrame): Original dataframe
            containing all patients.
        dataset_path (Path): Path of the folder containing the dataset.
    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: A tuple with:
            - dataframe containing valid patients with the same structure of the original dataframe.
            - dataframe containing invalid patients with patient id and information about image/label (if they are present and their size).
    """
    Image.MAX_IMAGE_PIXELS = None
    valid_patients = []
    invalid_patients = []
    counter = 0
    for row in tqdm(original_dataset.index):
        counter += 1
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

    .. code-block::

        dataset_path/
            train.csv
            train_images/
            train_label_masks/

    Invalid patients might be missing labels.

    Args:
        dataset_path (Path): Path of the folder containing the dataset.
    """
    csv_dataset = read_train_csv(dataset_path)
    valid_dataset, invalid_dataset = split_patients(csv_dataset, dataset_path)
    valid_dataset.to_csv(dataset_path / "valid_train.csv", index=False)
    invalid_dataset.to_csv(dataset_path / "error_train.csv", index=False)


def check_number_tissues(labels_path: Path):
    """
    Take as input the label folder path,
    generate a CSV file with number of tissues for each patient by checking number of lines in each .txt file.
    """
    output_data = []

    for patient_file in tqdm(labels_path.iterdir()):
        if patient_file.is_file() and patient_file.suffix == ".txt":
            patient_id = patient_file.stem
            with patient_file.open("r") as f:
                num_tissues = sum(1 for _ in f)
            output_data.append((patient_id, num_tissues))

    output_csv_path = labels_path / "number_of_tissues.csv"
    with output_csv_path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["patient_id", "number_of_tissues"])
        writer.writerows(output_data)

    print(f"CSV saved to: {output_csv_path}")


# Example usage
file_path = Path("/media/data_disk/tiling_mrxs/train_images/labels/-_17-8-2023_09-17-47_48016.txt")


def polygon_area(coords):
    x, y = zip(*coords)
    return 0.5 * abs(sum(x[i] * y[i + 1] - x[i + 1] * y[i] for i in range(-1, len(coords) - 1)))


def parse_line_area(line):
    try:
        values = list(map(float, line.strip().split()))
    except ValueError:
        return 0.0

    if values[0] != 0 or len(values) < 7:
        return 0.0

    coords = values[1:]
    if len(coords) % 2 != 0:
        return 0.0

    points = list(zip(coords[::2], coords[1::2]))
    return polygon_area(points)


def analyze_tissues_in_folder(folder_path, output_csv="./tissue_stats.csv"):
    folder = Path(folder_path)
    results = []
    counter = 0
    for txt_file in folder.glob("*.txt"):
        counter += 1
        with open(txt_file, "r") as f:
            lines = [line for line in f if line.strip().startswith("0")]
            areas = [parse_line_area(line) for line in lines]

        if not areas:
            continue  # Skip files with no valid data

        patient_id = txt_file.stem
        result = {
            "patient_id": patient_id,
            "n_tissues": len(areas),
            "mean_area": sum(areas) / len(areas),
            "min_area": min(areas),
            "max_area": max(areas),
        }
        print(counter)
        results.append(result)

    # Write results to CSV
    with open(output_csv, "w", newline="") as csvfile:
        fieldnames = ["patient_id", "n_tissues", "mean_area", "min_area", "max_area"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Results written to {output_csv}")


import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def check_label(dataset_path: str, patient_id: str):
    """
    Plot the segmentation mask of a patient using matplotlib.
    """
    image_path = f"{dataset_path}/images/{patient_id}.png"
    label_path = f"{dataset_path}/labels/{patient_id}.txt"

    img = Image.open(image_path)
    img_width, img_height = img.size
    img_np = np.array(img)

    fig, ax = plt.subplots()
    ax.imshow(img_np)

    with open(label_path) as f:
        for line in f:
            parts = list(map(float, line.strip().split()))
            class_id = int(parts[0])
            coords = parts[1:]  # normalized coordinates

            # Convert to absolute pixel coordinates
            x_coords = [coords[i] * img_width for i in range(0, len(coords), 2)]
            y_coords = [coords[i] * img_height for i in range(1, len(coords), 2)]

            # Draw the polygon
            polygon = patches.Polygon(
                xy=list(zip(x_coords, y_coords)),
                closed=True,
                fill=False,
                edgecolor="red",
                linewidth=2,
                label=f"Class {class_id}",
            )
            ax.add_patch(polygon)
    save_path = "./test.png"
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    print(f"Saved to {save_path}")
    ax.axis("off")
    plt.show()


# analyze_tissues_in_folder("/media/data_disk/tiling_mrxs/train_images/labels")
