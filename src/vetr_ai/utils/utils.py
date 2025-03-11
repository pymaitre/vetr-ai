import shutil
import numpy as np
from pathlib import Path
import os
from tqdm import tqdm
from random import shuffle
import cv2
import pandas as pd
from openslide import open_slide
from tqdm import tqdm

## UTILITY FUNCTIONS
def clean_cache(out_dir: Path):
    """
    Clean the all directories and sub-directories from a given Path
    :param out_dir: path to clean the tree
    :type out_dir: pathlib.Path

    """
    shutil.rmtree(out_dir, ignore_errors=True)

def create_cache_directory(output_path: Path, dir_name: str, preview: bool):
    cache_image_dir = output_path / dir_name
    cache_image_dir.mkdir(exist_ok=True, parents=True)
    (cache_image_dir / "images").mkdir(exist_ok=True)
    (cache_image_dir / "labels").mkdir(exist_ok=True)
    if preview:
         (cache_image_dir / "bboxes").mkdir(exist_ok=True)
    return cache_image_dir

def pad(image: np.ndarray, fill_value: int):
    """
    Pad the label with white pixels to make it square, return the padded image as np.ndarray
    :param image: path to clean the tree
    :type image: np.ndarray
    :param fill_value: path to clean the tree
    :type fill_value: int
    """
    shortest_dim = min(image.shape[-2:])
    longest_dim = max(image.shape[-2:])
    pad_size = longest_dim - shortest_dim
    npad = [(0, 0)] * image.ndim
    npad[-2 + np.argmin(image.shape[-2:])] = (0, pad_size)
    return np.pad(image, pad_width=npad, mode='constant', constant_values=fill_value)


def find_tissue(label: np.ndarray, image_size: tuple[int, int], percentage: float = 0.3, neighborhood_size: int = 1):
    """
    Return the coordinates for a tile with enough tissue starting from the label of PANDA dataset.
    This version only checks the tile centered on the non-zero pixel and its neighboring tiles.

    :param label: label image to process
    :type label: np.ndarray
    :param image_size: size of the image (tile size)
    :type image_size: tuple[int,int]
    :param percentage: percentage of tissue pixels to be in the square
    :type percentage: float
    :param neighborhood_size: the size of the neighborhood around the non-zero pixel to check for tiles
    :type neighborhood_size: int
    """
    tile_width, tile_height = image_size
    mask_width,mask_height  = label.shape
    total_pixels = tile_width * tile_height
    required_non_zero_pixels = int(percentage * total_pixels)

    non_zero_coords = np.column_stack(np.nonzero(label))  # (y, x) coordinates of non-zero pixels
    shuffle(non_zero_coords)
    progress_bar = tqdm(total=len(non_zero_coords), desc="Searching for tile", ncols=100, unit=" pixel")

    for y, x in non_zero_coords:
        # Check the tile centered at the current non-zero pixel and its neighboring tiles
        for dy in range(-neighborhood_size, neighborhood_size + 1):
            for dx in range(-neighborhood_size, neighborhood_size + 1):
                # Calculate the coordinates of the current neighboring tile
                ty = y + dy - tile_height // 2
                tx = x + dx - tile_width // 2
                
                # Check if the tile's coordinates are within the bounds of the label image
                if 0 <= ty <= mask_height - tile_height and 0 <= tx <= mask_width - tile_width:
                    # Extract the tile and count the non-zero pixels
                    tile = label[tx:tx + tile_width,ty:ty + tile_height]
                    non_zero_count = np.count_nonzero(tile)

                   
                    if non_zero_count >= required_non_zero_pixels:
                        progress_bar.close()  
                        return (tx, ty)  

        progress_bar.update(1) 

    progress_bar.close() 
    return None  # Return None if no tile meets the threshold

def find_missing_files(folder1: str, folder2: str):
    """
    Compares the files in two directories and prints the files that are missing from each.
    :param folder1: path to the first folder to compare
    :type folder2: str
    :param output_path: path to the second folder to compare
    :type output_path: str

    """
    # Get sets of filenames without extensions
    files1 = {os.path.splitext(f)[0] for f in os.listdir(folder1) if os.path.isfile(os.path.join(folder1, f))}
    files2 = {os.path.splitext(f)[0] for f in os.listdir(folder2) if os.path.isfile(os.path.join(folder2, f))}

    # Find differences
    missing_in_folder1 = files2 - files1
    missing_in_folder2 = files1 - files2

    # Display results
    if missing_in_folder1:
        print("Files missing in folder1:")
        for file in missing_in_folder1:
            print(file)
    else:
        print("No files are missing in folder1.")

    if missing_in_folder2:
        print("Files missing in folder2:")
        for file in missing_in_folder2:
            print(file)
    else:
        print("No files are missing in folder2.")

def find_quarter(label: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    """
    Returns the quarter of the label image with the most tissue.
    
    The image is divided into four quarters, and the function returns the origin
    (top-left corner) and size (width, height) of the quarter.
    
    :param label: 2D numpy array representing the labeled image.
    :type label: np.ndarray
    :return: A tuple containing:
        - The origin (x, y) of the quarter with the most tissue.
        - The size (width, height) of the quarter.
    :rtype: tuple[tuple[int, int], tuple[int, int]]
    """
    
    label_width, label_height = label.shape
    # Handle odd dimensions by rounding the quarter sizes
    quarter_width = (label_width + 1) // 2  # Round up for odd dimensions
    quarter_height = (label_height + 1) // 2  # Round up for odd dimensions

    quarter_coords = [
        (0, 0), 
        (0, quarter_height), 
        (quarter_width, 0),  
        (quarter_width, quarter_height)
    ]
    
    tissue_counts = [
        np.count_nonzero(label[0:quarter_width, 0:quarter_height]),  
        np.count_nonzero(label[0:quarter_width, quarter_height:]),  
        np.count_nonzero(label[quarter_width:, 0:quarter_height]), 
        np.count_nonzero(label[quarter_width:, quarter_height:])
    ]
    
    # Find the index of the quarter with the most tissue
    max_tissue_index = np.argmax(tissue_counts)
    
    # Return the coordinates and size of the quarter with the most tissue
    return quarter_coords[max_tissue_index], (quarter_width, quarter_height)

def check_bbox(image: np.ndarray, threshold=0.90) -> bool:
    """
    Check if the image has enough tissue pixels to consider it as a valid bbox. 
    
    :param image: 2D numpy array representing the labeled image.
    :type image: np.ndarray 
    :param threshold: Percentage of tissue pixel to consider as threshold.
    :type threshold: float 
    :return: A boolean value:
        - True if there are enough pixels (more than threshold percent of the total pixels).
        - False otherwise.
    :rtype: bool
    """
    intensity = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    white_pixels = intensity > 250

    num_white_pixels = np.sum(white_pixels == True)

    total_pixels = image.shape[0] * image.shape[1]

    white_percentage = num_white_pixels / total_pixels

    if white_percentage >= threshold:
        return True
    return False

def check_patients(file_path):
    """
    Generate a new DataFrame where patients who are missing image or mask are removed,
    and update the original train.csv file.

    :param file_path: Path to dataset.
    :type file_path: string 
    :return: None
    """
    # Load CSV containing patient info
    train_path = file_path / "train.csv"
    csv_file = pd.read_csv(train_path)
    patients_id = csv_file["image_id"]
    
    # Initialize lists
    patients_ok = []
    other = []

    for id in tqdm(patients_id):
        ok_train = False
        ok_mask = False

        try:
            # Try to open image and mask
            open_slide(str(file_path) + "/train_images/" + f"{id}.tiff")
            ok_train = True

            open_slide(str(file_path) + "/train_label_masks/" + f"{id}_mask.tiff")
            ok_mask = True
 
            if ok_train and ok_mask:
                patients_ok.append(id)

        except Exception as e:
            data_provider = csv_file[csv_file["image_id"] == id]["data_provider"].iloc[0]
            isup_grade = csv_file[csv_file["image_id"] == id]["isup_grade"].iloc[0]
            gleason_score = csv_file[csv_file["image_id"] == id]["gleason_score"].iloc[0]
            error_info = {'id': id,'data_provider': data_provider, 'isup_grade': isup_grade, 'gleason_score':gleason_score,'error_image': 0, 'error_mask': 0, 'exception': e}
            
            if not ok_train:
                error_info['error_image'] = 1
            if not ok_mask:
                error_info['error_mask'] = 1
            
            other.append(error_info)

    # Convert lists to DataFrames
    patients_df = pd.DataFrame(patients_ok, columns=['image_id']) 
    other_df = pd.DataFrame(other, columns=['id', 'data_provider', 'isup_grade', 'gleason_score' ,'error_image', 'error_mask', 'exception'])
    # Filter the original DataFrame by patients_ok
    updated_csv_file = csv_file[csv_file['image_id'].isin(patients_ok)]
    # Save the updated DataFrame to the same train.csv file
    updated_csv_file.to_csv(train_path, index=False)
    other_df.to_csv((file_path / "patient_errors.csv"))
    # Optionally, return the patients_df and other_df if needed
    return patients_df, other_df
