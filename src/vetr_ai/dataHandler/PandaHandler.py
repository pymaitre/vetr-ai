# Use functools.partial to bind output_path and preview to __process_slide
from functools import partial
from multiprocessing import Value
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skimage as ski
from openslide import open_slide
from PIL import Image

from vetr_ai import get_array_from_slide_region, get_mask_array_from_slide_region
from vetr_ai.contours import (
    get_external_contours_from_multipolygon,
    get_multipolygon_from_mask_array,
)
from vetr_ai.utils import create_cache_directory, find_quarter, pad


class YoloDataHandler:
    def __init__(
        self, input_path: Path, output_path: Path, limit: int = 8000, num_workers: int = 1
    ):
        """
        Handler to export data from PANDA dataset to YOLO training format

        :param input_path: path to the training folder to the PANDA Dataset
        :type input_path: pathlib.Path
        :param output_path: path to output folder which will be used as input for YOLO
        :type output_path: pathlib.Path
        :param limit: number of patients considered for the creation of the dataset
        :type limit: int
        :param num_workers: number of threads used during processing
        :type num_workers: int

        """
        self.input_path = input_path
        self.output_path = output_path
        self.limit = limit
        self.processed_patients = Value("i", 1)
        self.num_workers = num_workers
        self.df = pd.read_csv(self.input_path / "train.csv", index_col=0)
        self.df = self.df.iloc[: self.limit]
        self.LEVELS = [0, 1, 2]
        self.IMAGE_SIZES = [(3600, 3600), (2000, 2000), (5800, 5800), (1000, 1000), (4000, 4000)]

    # Preprocess the slides
    def create_yolo_dataset(
        self,
        train_size: float = 0.8,
        preview: bool = False,
        segmentation: bool = False,
        percentage_full: float = 0.00,
    ):
        """
        Create train-validation set in yolo training format (currently working only on PANDA dataset format)

        :param train_size: train-val ratio for the dataset ex. train_size = 0.8 means 80% for training 20% for validation
        :type train_size: float
        :param preview: if True, save a preview image for each patient that show both wsi and bounding box
        :type preview: bool
        :param segmentation: if True, generate dataset for segmentation task otherwise generate bounding boxes
        :type segmentation: bool
        :param percentage_full: percentage of patients to process in full resolution
        :type percentage_full: float
        """
        # clean_cache(self.output_path)
        train_size = int(len(self.df) * 0.8)
        train_df = self.df.iloc[:train_size]
        val_df = self.df.iloc[train_size:]
        train_fullres_df = train_df.iloc[: int(train_size * percentage_full)]
        val_fullres_df = val_df.iloc[: int(len(val_df) * percentage_full)]
        train_dir = create_cache_directory(self.output_path, "train_images", preview)
        val_dir = create_cache_directory(self.output_path, "val_images", preview)
        print("Processing full resolution training set")
        self.__preprocess_slides(train_fullres_df, train_dir, preview, segmentation, full_res=True)
        print("Processing full resolution validation set")
        self.__preprocess_slides(val_fullres_df, train_dir, preview, segmentation, full_res=True)
        print("Processing resized training set")
        self.__preprocess_slides(train_df, train_dir, preview, segmentation)
        print("Processing resized validation set")
        self.__preprocess_slides(val_df, val_dir, preview, segmentation)

    # Create a pool of processes to process multiple patients at once
    def __preprocess_slides(
        self,
        df: pd.DataFrame,
        output_path: Path,
        preview: bool = False,
        segmentation: bool = False,
        full_res: bool = False,
    ):
        patients = df.head(self.limit).index.tolist()
        # Partial to give arguments to __process_slide
        with ThreadPool(self.num_workers) as pool:
            if full_res:
                process_slide_quarter_args = partial(
                    self.__process_quarter,
                    output_path=output_path,
                    preview=preview,
                    segmentation=True,
                )
                tasks = [(patient_name) for patient_name in patients]
                pool.map(process_slide_quarter_args, tasks)
                pool.close()
                pool.join()

            else:
                process_slide_with_args = partial(
                    self.__process_slide, output_path=output_path, preview=True, segmentation=True
                )
                tasks = [(patient_name) for patient_name in patients]
                pool.map(process_slide_with_args, tasks)
                pool.close()
                pool.join()

    def open_slides(self, patient_name):
        slide_train = open_slide(self.input_path / "train_images" / f"{patient_name}.tiff")
        slide_mask = open_slide(self.input_path / "train_label_masks" / f"{patient_name}_mask.tiff")
        return slide_train, slide_mask

    def get_mask_label(
        self, tile_sizes: tuple[int, int], label: np.ndarray, patient_name: str, img=None
    ):
        contours = cv2.findContours(
            label.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE,
        )[0]
        yolo_label = []
        im = None
        if img is not None:
            im = np.array(img)
        for bbox in contours:
            x_min, y_min = bbox[:, 0, :].min(axis=0)
            x_max, y_max = bbox[:, 0, :].max(axis=0)
            if (x_max - x_min < 2) or (y_max - y_min < 2):
                continue
            class_label = 0
            xc = (x_max + x_min) / 2 / tile_sizes[0]
            yc = (y_max + y_min) / 2 / tile_sizes[1]
            wi = (x_max - x_min) / tile_sizes[0]
            he = (y_max - y_min) / tile_sizes[1]
            if wi * he <= 0.01:
                continue
            yolo_label.append(f"{class_label} {xc} {yc} {wi} {he}")
            if img is not None:
                cv2.rectangle(im, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        if img is not None:
            im = Image.fromarray(im, mode="RGB")
        yolo_label = "\n".join(yolo_label)
        return yolo_label, contours

    def __process_quarter(
        self, patient_name, output_path, preview: bool = False, segmentation: bool = False
    ):
        tile_width, tile_height = 1280, 1280
        level = 0
        if patient_name == "0005f7aaab2800f6170c399693a96917":
            return
        print(f"Processing full shape patient {patient_name}")
        try:
            slide_train, slide_mask = self.open_slides(patient_name)
        except FileNotFoundError:
            print(f"Label not found for patient {patient_name}")
            return
        except Exception:
            print(f"Error on reading slides for patient {patient_name}")
            return

        image_size = slide_mask.level_dimensions[0]
        # Open the whole label slide once
        try:
            wsi_mask = slide_mask.read_region((0, 0), 0, image_size)
            wsi_mask_copy = np.asarray(wsi_mask)[:, :, 0].copy().swapaxes(0, 1)
        except:
            print(f"Error on reading region of mask for patient {patient_name}")
            return
        try:
            (x, y), (width, height) = find_quarter(wsi_mask_copy)
        except:
            print("Error finding quarter")
            return
        if x + width > wsi_mask_copy.shape[0] or y + height > wsi_mask_copy.shape[1]:
            print(
                f"Warning: The coordinates ({x}, {y}) with image size {image_size} are out of bounds."
            )

        wsi_mask_copy = wsi_mask_copy[x:width, y:height]
        wsi_image = np.asarray(slide_train.read_region((x, y), level, image_size))[
            :, :, :3
        ].swapaxes(0, 1)
        wsi_image_copy = wsi_image.copy()
        if wsi_image_copy.shape[1] % tile_height != 0 or wsi_image_copy.shape[0] % tile_width != 0:
            try:
                # print("Warning: Image dimensions are not divisible by tile size, padding will be applied.")
                padded_wsi_image = np.pad(
                    wsi_image_copy,
                    (
                        (0, (tile_width - wsi_image_copy.shape[0] % tile_width)),
                        (0, (tile_height - wsi_image_copy.shape[1] % tile_height)),
                        (0, 0),
                    ),
                    mode="constant",
                    constant_values=255,
                )

                padded_wsi_mask = np.pad(
                    wsi_mask_copy,
                    (
                        (0, (tile_width - wsi_mask_copy.shape[0] % tile_width)),
                        (0, (tile_height - wsi_mask_copy.shape[1] % tile_height)),
                    ),
                    mode="constant",
                )

                wsi_image_copy = padded_wsi_image.reshape(
                    padded_wsi_image.shape[0] // tile_width,
                    tile_width,
                    padded_wsi_image.shape[1] // tile_height,
                    tile_height,
                    3,
                )
                wsi_mask_copy = padded_wsi_mask.reshape(
                    padded_wsi_mask.shape[0] // tile_width,
                    tile_width,
                    padded_wsi_mask.shape[1] // tile_height,
                    tile_height,
                )
            except:
                print("Error with padding and reshape")
                return
        else:
            try:
                wsi_image_copy = wsi_image_copy.reshape(
                    wsi_image_copy.shape[0] // tile_width,
                    tile_width,
                    wsi_image_copy.shape[1] // tile_height,
                    tile_height,
                    3,
                )
                wsi_mask_copy = wsi_mask_copy.reshape(
                    wsi_mask_copy.shape[0] // tile_width,
                    tile_width,
                    wsi_mask_copy.shape[1] // tile_height,
                    tile_height,
                )
            except:
                print("Error wish reshape")
                return
        count = 0
        # TODO: enumarate con itertools.product
        for i in range(wsi_image_copy.shape[0]):
            for j in range(wsi_image_copy.shape[2]):
                count += 1
                try:
                    img = wsi_image_copy[i, :, j]
                except:
                    print("Error reading image with patient ", patient_name, "_", count)
                    return
                try:
                    label = wsi_mask_copy[i, :, j]
                    if segmentation:
                        yolo_label, contours = get_seg_label(label)
                        if preview:
                            fig, ax = plt.subplots(figsize=(20, 20))
                            ax.imshow(label, alpha=0.1)
                            for contour in contours:
                                ax.plot(contour[:, 0], contour[:, 1])
                            fig.savefig(output_path / "seg" / f"{patient_name}_{count}.jpeg")

                    else:
                        yolo_label, im = self.get_mask_label(
                            tile_sizes=(tile_width, tile_height),
                            label=label,
                            patient_name=patient_name,
                            img=img,
                        )
                        if preview:
                            im.save(output_path / "bboxes" / f"{patient_name}_{count}.jpeg")
                    (output_path / "labels" / f"{patient_name}_{count}.txt").write_text(yolo_label)
                    image = Image.fromarray(img, mode="RGB")
                    image.save(output_path / "images" / f"{patient_name}_{count}.png")
                except IndexError:
                    print("Error reading label with patient ", patient_name, "_", count)
                    return
        print("Patient: ", patient_name, " processed!")

    def __process_slide(
        self,
        patient_name: str,
        output_path: Path,
        preview: bool = False,
        output_image_size: tuple[int, int] = (1280, 1280),
        segmentation: bool = False,
    ):
        """
        Process the full slide.

        :param patient_name: Patient id.
        :type patient_name: str
        :param output_path: Path where to save Yolo data (images and labels).
        :type output_path: Path
        :param preview: Optionally save the bounding pox on top of the image.
        :type preview: bool
        :param output_image_size: Size of the image to be saved, in the form of (width, height).
        :type output_image_size: tuple[int, int]
        """
        print(f"Processing patient {patient_name}")
        try:
            slide_train, mask_slide = self.open_slides(patient_name)
        except FileNotFoundError:
            print(f"Label not found for patient {patient_name}")
            return
        except Exception:
            print(f"Error on reading slides for patient {patient_name}")
            return
        image_size = slide_train.level_dimensions[0]
        try:
            wsi_image = get_array_from_slide_region(
                slide_train, (0, 0, *image_size), out_size=output_image_size
            )
        except:
            print(f"Error on reading region of image for patient {patient_name}")
            return
        try:
            wsi_mask = get_mask_array_from_slide_region(
                mask_slide, (0, 0, *image_size), out_size=output_image_size
            )
        except:
            print(f"Error on reading region of mask for patient {patient_name}")
            return

        image = pad(wsi_image, 0xFF)
        label = pad(wsi_mask, 0)

        im = Image.fromarray(image, mode="RGB")
        im.save(output_path / "images" / f"{patient_name}.png")
        if segmentation:
            yolo_label, contours = get_seg_label(label)
            if preview:
                fig, ax = plt.subplots(figsize=(20, 20))
                ax.imshow(label, alpha=0.1)
                for contour in contours:
                    ax.plot(contour[:, 0], contour[:, 1])
                fig.savefig(output_path / "seg" / f"{patient_name}.jpeg")
        else:
            yolo_label, im = self.get_mask_label(output_image_size, label, patient_name, img=im)
            if preview:
                im.save(output_path / "bboxes" / f"{patient_name}.jpeg")
        (output_path / "labels" / f"{patient_name}.txt").write_text(yolo_label)
        with self.processed_patients.get_lock():
            self.processed_patients.value += 1
        print(
            f"Patient {patient_name} processed without problems, patients processed: {self.processed_patients.value-1}"
        )


def get_seg_label(mask: np.ndarray):
    mask = (mask >= 1).astype(np.uint8)
    mask[mask >= 1] = 1
    large_objects = ski.morphology.remove_small_objects(mask, min_size=200)
    multipolygon = get_multipolygon_from_mask_array(large_objects, tile_size=10)
    contours = get_external_contours_from_multipolygon(multipolygon)
    yolo_label = []
    class_label = 0
    for contour in contours:
        line = f"{class_label}"
        for point in contour:
            line += f" {point[0]/mask.shape[0]} {point[1]/mask.shape[1]}"
        yolo_label.append(line)

    return "\n".join(yolo_label), contours
