from pathlib import Path
import time
import numpy as np
import pandas as pd
import shutil
from openslide import open_slide
from PIL import Image
import yaml
import argparse
import os
import cv2
from multiprocessing.pool import ThreadPool

## UTILITY FUNCTIONS

# Function to clean the cache -> shutil.rmtree removes the directory and all its contents (files and subdirectories) recursively 
def clean_cache(out_dir):
    shutil.rmtree(out_dir, ignore_errors=True)

# Function used to pad the label with white pixels to make it square
def pad(image: np.ndarray, fill_value: int):
    shortest_dim = min(image.shape[-2:])
    longest_dim = max(image.shape[-2:])
    pad_size = longest_dim - shortest_dim
    npad = [(0, 0)] * image.ndim
    npad[-2 + np.argmin(image.shape[-2:])] = (0, pad_size)
    return np.pad(image, pad_width=npad, mode='constant', constant_values=fill_value)

# Helper function to process each slide
def process_slide(args):
    patient_name, dataset_path, cache_image_dir, errors_id, limit, preview = args
    print(f"Processing patient {patient_name}")
    try:
        # Opening files
        slide_train = open_slide(dataset_path / "train_images" / f"{patient_name}.tiff")
        slide_mask = open_slide(dataset_path / "train_label_masks" / f"{patient_name}_mask.tiff")
    except Exception as e:
        if isinstance(e, FileNotFoundError):
            print(f"Label not found for patient {patient_name}")
        else:
            print(f"Error on reading slides for patient {patient_name}")
        return errors_id

    # Train images processing
    image_size = slide_train.level_dimensions[0]
    try:
        wsi = slide_train.read_region((0, 0), 0, image_size)
    except:
        print(f"Error on reading region of image for patient {patient_name}")
        errors_id.append(patient_name)
        return errors_id
    wsi = wsi.convert("RGB")
    new_w, new_h = 1280, 1280
    rescale_img = wsi.resize((new_w, new_h), Image.Resampling.BILINEAR)
    image_array = np.array(rescale_img)
    image = pad(image_array.T, 0xFF).T
    im = Image.fromarray(image, mode="RGB")
    (cache_image_dir / "images").mkdir(exist_ok=True)
    im.save(cache_image_dir / "images" / f"{patient_name}.png")

    # Train label processing
    try:
        wsi = slide_mask.read_region((0, 0), 0, image_size)
    except:
        print(f"Error on reading region of mask for patient {patient_name}")
        errors_id.append(patient_name)
        return errors_id
    wsi = wsi.convert("RGB")
    rescale_img = wsi.resize((new_w, new_h), Image.Resampling.NEAREST)
    image_array = np.array(rescale_img)[:, :, 0]  # Only use the first channel
    label = pad(image_array, 0)
    (cache_image_dir / "labels").mkdir(exist_ok=True)
    contours = cv2.findContours(label.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    classes = []
    yolo_label = []
    im = np.array(im)
    for bbox in contours:
        x_min, y_min = bbox[:, 0, :].min(axis=0)
        x_max, y_max = bbox[:, 0, :].max(axis=0)
        if (x_max - x_min < 2) or (y_max - y_min < 2):
            continue
        class_label = 0
        xc = (x_max + x_min) / 2 / new_w
        yc = (y_max + y_min) / 2 / new_h
        wi = (x_max - x_min) / new_w
        he = (y_max - y_min) / new_h
        if (wi * he <= 0.001):
            print(f"Bounding box too small for patient {patient_name}, skipping it!")
            continue
        classes.append(class_label)
        yolo_label.append(f"{class_label} {xc} {yc} {wi} {he}")
        if preview:
            cv2.rectangle(im, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
    
    yolo_label = "\n".join(yolo_label)
    (cache_image_dir / "labels" / f"{patient_name}.txt").write_text(yolo_label)
    if preview:
        (cache_image_dir / "bboxes").mkdir(exist_ok=True)
        im = Image.fromarray(im, mode="RGB")
        im.save(cache_image_dir / "bboxes" / f"{patient_name}.jpeg")
    return errors_id

# Preprocess the slides
def preprocess_slides(
    df: pd.DataFrame,
    cache_image_dir: Path,
    dataset_path: Path,
    limit=1000,
    preview=True
):
    errors_id = []
    cache_image_dir.mkdir(exist_ok=True, parents=True)

    # Limit the number of rows to process
    patients = df.head(limit).index.tolist()

    # Create a ThreadPool for parallel processing
    pool = ThreadPool(processes= 5)

    # Prepare arguments for all patients
    tasks = [(patient_name, dataset_path, cache_image_dir, errors_id, limit, preview) for patient_name in patients]

    # Apply the function across all tasks asynchronously using map
    results = pool.map(process_slide, tasks)

    # After processing, merge the error lists
    for result in results:
        errors_id.extend(result)

    # Close the pool and wait for the threads to finish
    pool.close()
    pool.join()

    # After all tasks are done, print the errors
    print("Done processing all patients.")
    print("Errors with the following patients:")
    print(errors_id)

# Main function
def main(conf):
    dataset_path = Path(conf["datasetPath"])
    out_dir = Path(conf["outDir"])
    preview = conf["preview"]
    limit = conf["limit"]
    # Getting the training and validation dataframes
    df = pd.read_csv(dataset_path / "train.csv", index_col=0)
    df = df.iloc[:limit]
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:]
    # Cleaning the cache
    clean_cache(out_dir)
    # Preprocessing the slides
    train_cache_image_dir = out_dir / "train_images"
    val_cache_image_dir = out_dir / "val_images"
    start = time.time()
    preprocess_slides(train_df, train_cache_image_dir, dataset_path, limit, preview)
    preprocess_slides(val_df, val_cache_image_dir, dataset_path, limit, preview)
    print(f"{time.time() - start:.4f}s")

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
