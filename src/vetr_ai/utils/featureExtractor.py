import numpy as np
import pandas as pd
from openslide import open_slide
from pathlib import Path
from tqdm import tqdm

from slide import get_array_from_slide_region

def update_row(mean: np.ndarray, variance: np.ndarray, skewness: np.ndarray) -> dict:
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
        features[f"skewness_{channel_names[i]}"] = skewness[i]
    return features

def _compute_features(image: np.array, var_value: np.array, mean_value: np.array, 
                           skewness_value: np.array, num_pixels: int):
    """
    Update mean, variance, and skewness using Welford's algorithm for sliding windows.

    :param image: block of the image in array format.
    :type image: np.ndarray
    :param variance_value: Current variance value.
    :type variance_value: np.array
    :param mean_value: Current mean value.
    :type mean_value: np.array
    :param skewness_value: Current skewness value.
    :type skewness_value: np.array
    :param num_pixels: Current number of pixels.
    :type num_pixels: int
    """
    if not (var_value.shape == mean_value.shape == skewness_value.shape):
        raise ValueError("var_value, mean_value, and skewness_value must have the same shape")
    
    for i in range(var_value.shape[0]):
        channel_data = image[..., i].astype(np.float64).ravel() 
        
        block_size = len(channel_data)
        total_pixels = num_pixels + block_size 
        
        block_mean = np.mean(channel_data)
        block_variance = np.var(channel_data)
        block_skewness = np.mean((channel_data - block_mean) ** 3) / (block_variance ** 1.5) if block_variance > 0 else 0
        
        if num_pixels == 0:
            # First block initialization
            mean_value[i] = block_mean
            var_value[i] = block_variance
            skewness_value[i] = block_skewness
        else:            
            # Update mean
            new_mean = (mean_value[i] * num_pixels + block_mean * block_size) / total_pixels
            
            # Update variance
            delta_mean = block_mean - mean_value[i]
            new_variance = (var_value[i] * num_pixels + block_variance * block_size) / total_pixels \
                         + (delta_mean ** 2) * num_pixels * block_size / (total_pixels ** 2)
            
            # Update skewness (combining M3)
            delta_mean_cubed = delta_mean ** 3
            term1 = skewness_value[i] * (var_value[i] ** 1.5) * num_pixels
            term2 = block_skewness * (block_variance ** 1.5) * block_size
            term3 = 3 * delta_mean * (num_pixels * block_variance * block_size + mean_value[i] * block_size * block_variance) / total_pixels
            term4 = delta_mean_cubed * num_pixels * block_size * (num_pixels - block_size) / (total_pixels ** 2)
            
            m3 = (term1 + term2 + term3 + term4) / total_pixels
            new_skewness = m3 / (new_variance ** 1.5) if new_variance > 0 else 0
            
            # Update values
            mean_value[i] = new_mean
            var_value[i] = new_variance
            skewness_value[i] = new_skewness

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
    skewness = np.zeros(3, dtype=np.float64)

    num_pixels = 0

    print(f"Processing {wsi_path}" )

    #use a sliding window to extract features from the slide
    for y in range(0, dims[1]-stride, stride):
        for x in range(0, dims[0]-stride, stride):
            img_array = get_array_from_slide_region(slide, (x, y, stride, stride), level)

            #_compute_mean_var(img_array, variance, mean, num_pixels)
            _compute_features(img_array, variance, mean, skewness, num_pixels)
            num_pixels += stride * stride

    print(f"Means: {mean} for image {wsi_path}")   

    data = []
    features = update_row(mean, variance, skewness)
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

    for slide_file in tqdm(list(wsi_dir.glob("*.tiff"))):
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
    csv_output.parent.mkdir(parents=True, exist_ok=True) #check if dir exists
    if not csv_output.exists():
        csv_output.touch() #create the file if it doesn't exist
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