import numpy as np
import pandas as pd
from openslide import open_slide
from scipy.stats import skew
from pathlib import Path
from PIL import Image

from slide import get_array_from_slide_region

def update_row(mean: np.ndarray, variance: np.ndarray) -> dict:
    """
    Creates a dictionary with the computed features for each channel.
    
    :param image: Image in array format.
    :type image: np.ndarray
    
    :return: Dictionary containing computed features for each channel.
    :rtype: dict
    """
    features = {}
    channel_names = ['R', 'G', 'B']
    for i in range(len(channel_names)):
        features[f"mean_{channel_names[i]}"] = mean[i]
        features[f"variance_{channel_names[i]}"] = variance[i]
        #features[f"skewness_{channel_names[i]}"] = 
    return features


def _compute_mean_var(image: np.array, variance_value: np.array, mean_value: np.array, num_pixels: int):
    """
    Update the value of the variance using Welford algorithm for sliding windows, 
    considering correctly the difference between the means.
    
    :param image: block of the image in array format.
    :type image: np.ndarray
    :param variance_value: Current variance value.
    :type variance_value: np.array
    :param mean_value: Current mean value.
    :type mean_value: np.array
    :param num_pixels: Current number of pixels.
    :type num_pixels: int
    """
    for i in range(variance_value.shape[0]):
        channel_data = image[..., i].astype(np.float64).ravel() 
        
        block_size = len(channel_data)
        total_pixels = num_pixels + block_size 
        
        block_mean = np.mean(channel_data)
        block_variance = np.var(channel_data)
        
        if num_pixels == 0:
            mean_value[i] = block_mean #if there are no pixels, the mean is the block mean
            variance_value[i] = block_variance
        else:
            # update the mean value with the block mean
            new_mean = (mean_value[i] * num_pixels + block_mean * block_size) / total_pixels
            
            # update the variance value with the block variance
            variance_value[i] = (
                (variance_value[i] * num_pixels + block_variance * block_size) / total_pixels
                + num_pixels * block_size * ((mean_value[i] - block_mean) ** 2) / (total_pixels ** 2)
            )

            mean_value[i] = new_mean #update the mean value


def extract_features_from_wsi(wsi_path: Path, level=0, stride=512) -> pd.DataFrame:
    """
    Extracts features from each level of the WSI.
    
    :param wsi_path: Path to the WSI file (multi-level TIFF)
    :type wsi_path: Path
    
    :return: DataFrame containing image dimensions and calculated features for each level.
    :rtype: pd.DataFrame
    """
    slide = open_slide(str(wsi_path))
    dims = slide.level_dimensions[level]
    mean = np.zeros(3, dtype=np.float64)
    variance = np.zeros(3, dtype=np.float64)
    num_pixels = 0

    print(f"Processing {wsi_path}" )

    #use a sliding window to extract features from the slide
    for y in range(0, dims[1]-stride, stride):
        for x in range(0, dims[0]-stride, stride):
            img_array = get_array_from_slide_region(slide, (x, y, stride, stride), level)

            _compute_mean_var(img_array, variance, mean, num_pixels)
            num_pixels += stride * stride

    print(f"Image array shape: {img_array.shape}")
    print(f"Means: {mean} for image {wsi_path}")   

    data = []
    features = update_row(mean, variance)
    #features["level"] = level
    #features["width"] = dims[0]
    #features["height"] = dims[1]
    data.append(features)

    return pd.DataFrame(data)

def extract_features_from_directory(wsi_dir: Path) -> pd.DataFrame:
    """
    Iterates over all .tiff files in the given directory, extracts features
    for each slide and adds a 'slide_id' column based on the filename.
    
    :param wsi_dir: Path to the directory containing WSI files.
    :type wsi_dir: Path
    
    :return: Aggregated DataFrame with features from all slides, including a 'slide_id' column.
    :rtype: pd.DataFrame
    """
    all_dfs = []

    for slide_file in wsi_dir.glob("*.tiff"):
        print(f"Processing {slide_file.name}")
        df = extract_features_from_wsi(slide_file) #extract features from the slide file
        df.insert(0, "slide_id", slide_file.stem) #add slide_id as first column
        all_dfs.append(df)
    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    else:
        return pd.DataFrame()

def save_features_to_csv(wsi_dir: Path, csv_output: Path):
    """
    Extract features from all WSI in the directory and save them to a unique .csv file.
    
    :param wsi_dir: Path to the directory containing the WSI files.
    :type wsi_dir: Path
    :param csv_output: Path to the output CSV file.
    :type csv_output: Path
    """
    df = extract_features_from_directory(wsi_dir)
    # Assicura che la directory di destinazione esista.
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    # Se il file non esiste, lo crea.
    if not csv_output.exists():
        csv_output.touch()
    df.to_csv(csv_output, index=False)
    print(f"Features saved on {csv_output}")


if __name__ == "__main__":
    import sys
    import time
    if len(sys.argv) != 3:
        print("Usage: python featureExtractor.py <path_to_wsi_directory> <output_csv_path>")
        sys.exit(1)
    wsi_dir = Path(sys.argv[1])
    csv_file = Path(sys.argv[2])
    print(f"Extracting features from slides in {wsi_dir}")
    start_time = time.time()
    save_features_to_csv(wsi_dir, csv_file)
    print(f"Extraction completed in {time.time() - start_time:.2f} seconds.")