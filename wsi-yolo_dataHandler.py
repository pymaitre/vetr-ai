from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import shutil
import math
from openslide import open_slide
from PIL import Image
import yaml
import argparse
import os
from pathlib import Path
import cv2

## UTILITY FUNCTIONS

#Function to clean the cache -> shutil.rmtree removes the directory and all its contents (files and subdirectories) recursively 
def clean_cache(out_dir):
    shutil.rmtree(out_dir, ignore_errors=True)

#Function used to pad the label with white pixels to make it square
def pad(image: np.ndarray, fill_value: int):
    shortest_dim = min(image.shape[-2:])
    longest_dim = max(image.shape[-2:])
    pad_size = longest_dim - shortest_dim
    npad = [(0, 0)] * image.ndim
    npad[-2 + np.argmin(image.shape[-2:])] = (0, pad_size)
    return np.pad(image, pad_width=npad, mode='constant', constant_values=fill_value)

#Preprocess the slides
def preprocess_slides(
    df: pd.DataFrame,
    cache_image_dir: Path,
    dataset_path: Path,
    limit = 1000,
    preview = True
):
    cache_image_dir.mkdir(exist_ok = True, parents = True)
    counter = 0
    for patient_name, _ in df.iterrows():
        counter += 1
        if counter > limit:
            break
        #Opening files
        try:
            slide_train = open_slide(
                dataset_path / "train_images" / f"{patient_name}.tiff")
            slide_mask = open_slide(
                dataset_path / "train_label_masks" / f"{patient_name}_mask.tiff"
            )
        except FileNotFoundError:
            print("Label not found")
            counter -= 1
            continue
        #Train images processing
        image_size = slide_train.level_dimensions[0]
        wsi = slide_train.read_region((0,0), 0, image_size)
        wsi = wsi.convert("RGB")
        new_w, new_h = 1280, 1280
        rescale_img = wsi.resize((new_w, new_h), Image.Resampling.BILINEAR)
        image_array = np.array(rescale_img)
        image = pad(image_array.T, 0xFF).T
        im = Image.fromarray(image, mode="RGB")
        (cache_image_dir / "images").mkdir(exist_ok = True)
        im.save(cache_image_dir / "images" / f"{patient_name}.png")

        #Train label processing
        wsi = slide_mask.read_region((0,0), 0, image_size)
        wsi = wsi.convert("RGB")
        # rescale_img = wsi.resize((new_w, new_h), Image.Resampling.BILINEAR)
        rescale_img = wsi.resize((new_w, new_h), Image.Resampling.NEAREST)
        image_array = np.array(rescale_img)[:, :, 0]#.T
        # image_array = np.array(wsi).T
        label = pad(image_array, 0)
        (cache_image_dir / "labels").mkdir(exist_ok = True)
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
            classes.append(class_label)
            yolo_label.append(f"{class_label} {xc} {yc} {wi} {he}")
            if(preview):
                cv2.rectangle(im, (x_min, y_min), (x_max, y_max), (0,255,0), 3)
        yolo_label = "\n".join(yolo_label)
        (cache_image_dir / "labels" / f"{patient_name}.txt").write_text(yolo_label)
        if preview:
            (cache_image_dir / "bboxes").mkdir(exist_ok = True)
            im = Image.fromarray(im, mode="RGB")
            im.save(cache_image_dir / "bboxes" / f"{patient_name}.jpeg")
        print("Done for patient ", patient_name)

#Main function
def main(conf):
    dataset_path = Path(conf["datasetPath"])
    out_dir = Path(conf["outDir"])
    preview = conf["preview"]
    limit = conf["limit"]
    #Getting the training and validation dataframes
    df = pd.read_csv(dataset_path / "train.csv", index_col=0)
    df = df.iloc[:limit]
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:]
    #Cleaning the cache
    #clean_cache(out_dir)
    #Preprocessing the slides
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
    #Reading the yaml file, returning a dictionary
    with open(yaml_file_path, "r") as file:
        conf = yaml.safe_load(file)
    main(conf)
    print('Done!')