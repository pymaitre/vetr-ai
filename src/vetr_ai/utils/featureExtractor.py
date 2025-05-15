from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm
from skimage.filters import threshold_otsu
from tiatoolbox.wsicore.wsireader import WSIReader
import os
import concurrent.futures  

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = np
    CUPY_AVAILABLE = False

def generate_tissue_mask(reader, level_mask: int):
    """
    Generates a binary mask for the tissue area in the WSI.

    :param reader: WSIReader object for the WSI file.
    :type reader: WSIReader
    :param level_mask: Level to read the WSI for the mask.
    :type level_mask: int
    
    :return: Tuple of binary mask and dimensions of the mask.
    :rtype: tuple
    """
    # Read the mask at the specified level
    dims = reader.slide_dimensions(level_mask, "level")
    thumb = np.asarray(reader.read_region((0,0), level_mask, dims)[...,:3])
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY) if thumb.ndim==3 else thumb
    if np.all(gray==gray[0,0]):
        return np.zeros_like(gray, bool), dims 
    thr = threshold_otsu(gray)
    return (gray < thr), dims

def _compute_features_cupy(pixels):
    arr = cp.asarray(pixels)
    m = arr.mean(axis=0)
    v = arr.var(axis=0)
    s = []
    for i in range(3):
        if v[i] > 0:
            skew_val = ((arr[:, i] - m[i]) ** 3).mean() / (v[i] ** 1.5)
        else:
            skew_val = 0.0
        skew_val = cp.asnumpy(skew_val)
        s.append(skew_val)
    m = cp.asnumpy(m)
    v = cp.asnumpy(v)
    s = np.array(s, dtype=np.float64)
    return m, v, s

def _compute_features_numpy(pixels):
    arr = np.asarray(pixels)
    m = arr.mean(axis=0)
    v = arr.var(axis=0)
    s = np.array([((arr[:, i] - m[i]) ** 3).mean() / (v[i] ** 1.5) if v[i] > 0 else 0 for i in range(3)], dtype=np.float64)
    return m, v, s


def process_slide(wsi_path: Path, level_read: int = 0, level_mask: int = 2, stride: int = 512) -> dict:
    """
    Extract a single features record for each slide using sliding window and applies stats merging 
    (Welford's method) to compute global mean, variance and skewness.

    :param wsi_path: Path to the WSI file (multi-level TIFF)
    :type wsi_path: Path
    :param level_read: Level to read the WSI, default is 0 (highest resolution)
    :type level_read: int
    :param level_mask: Level to read the WSI for the mask, default is 2 (lower resolution)
    :type level_mask: int
    :param stride: Size of the sliding window, default is 512
    :type stride: int

    :return: Dictionary containing slide ID and calculated features (mean, variance, skewness)
    :rtype: dict
    """
    if CUPY_AVAILABLE:
        _compute_features = _compute_features_cupy
    else:
        _compute_features = _compute_features_numpy

    try:
        reader = WSIReader.open(str(wsi_path))
        tissue_mask, dims_mask = generate_tissue_mask(reader, level_mask)
        dims = reader.slide_dimensions(level_read, "level")
        sx, sy = dims_mask[0] / dims[0], dims_mask[1] / dims[1]

        # initial global stats
        mean = np.zeros(3, dtype=np.float64)
        var = np.zeros(3, dtype=np.float64)
        skew = np.zeros(3, dtype=np.float64)
        n_pixels = 0

        for y in range(0, dims[1], stride):
            for x in range(0, dims[0], stride):
                w = min(stride, dims[0] - x)
                h = min(stride, dims[1] - y)
                if w <= 0 or h <= 0:
                    continue

                tile = np.asarray(reader.read_region((x, y), level_read, (w, h))[...,:3])
                mx, my = int(x*sx), int(y*sy)
                mw = max(1, int(w*sx)); mh = max(1, int(h*sy))
                mask = cv2.resize(
                    tissue_mask[my:my+mh, mx:mx+mw].astype('uint8'),
                    (w, h), interpolation=cv2.INTER_NEAREST
                ).astype(bool)

                pix = tile[mask]
                if pix.size == 0:
                    continue

                # computes block stats
                block = pix.astype(np.float64)
                m2, v2, s2 = _compute_features(block)  # mean/var/skewness
                k = block.shape[0] #pixel values of the block

                if n_pixels == 0:
                    mean, var, skew = m2, v2, s2 #first block
                    n_pixels = k
                else:
                    # merge Welford‐style
                    delta = m2 - mean
                    tot = n_pixels + k

                    new_mean = (mean * n_pixels + m2 * k) / tot

                    new_var = (
                        var * n_pixels + v2 * k
                    ) / tot + (delta**2) * n_pixels * k / (tot**2)

                    old_M3 = skew * (var**1.5) * n_pixels
                    block_M3 = s2 * (v2**1.5) * k
                    term2 = (delta**3) * n_pixels * k * (n_pixels - k) / (tot**2)
                    term3 = 3 * delta * (n_pixels * v2 - k * var) / tot
                    new_M3 = old_M3 + block_M3 + term2 + term3

                    new_skew = new_M3 / (new_var**1.5) / tot

                    mean, var, skew = new_mean, new_var, new_skew #global updates
                    n_pixels = tot
    
    except Exception as e:
        import traceback
        print(f"Error in slide {wsi_path}: {e}")
        traceback.print_exc()
        return {
            "slide_id": wsi_path.stem,
            "mean_R": None, "mean_G": None, "mean_B": None,
            "variance_R": None, "variance_G": None, "variance_B": None,
            "skewness_R": None, "skewness_G": None, "skewness_B": None
        }

    finally:
        if 'reader' in locals():
            del reader #free memory resources

    if n_pixels == 0:
        mean = var = skew = np.zeros(3, dtype=np.float64) #if no valid pixels are found, set to zero

    return {
        "slide_id": wsi_path.stem,
        "mean_R": mean[0], "mean_G": mean[1], "mean_B": mean[2],
        "variance_R": var[0], "variance_G": var[1], "variance_B": var[2],
        "skewness_R": skew[0], "skewness_G": skew[1], "skewness_B": skew[2]
    }

def save_features_to_csv(wsi_dir: Path, csv_output: Path, max_workers: int = None, max_slides: int = None):
    """
    Extract the features from every WSI in parallel and store on a CSV file.

    :param wsi_dir: Directory containing the WSI files
    :type wsi_dir: Path
    :param csv_output: Path to the output CSV file
    :type csv_output: Path
    :param max_workers: Number of parallel workers, default is None (use all available cores)
    :type max_workers: int
    :param max_slides: Maximum number of slides to process, default is None (process all)
    :type max_slides: int
    
    :return: None
    """

    csv_output.parent.mkdir(exist_ok=True, parents=True)

    valid_slides = []
    for extension in ["*.tiff", "*.mrxs"]:
        for slide_path in wsi_dir.glob(extension):
            if slide_path.exists():
                if extension == "*.mrxs":
                    support_dir = slide_path.with_suffix('') #check if the support directory exists
                    if not support_dir.exists() or not support_dir.is_dir():
                        print(f"Warning: Support directory missing for {slide_path}. Skipping.")
                        continue
                valid_slides.append(slide_path)
    
    slides = sorted(valid_slides)
    
    if len(slides) == 0:
        print(f"No valid slide files found in {wsi_dir}")
        return
      
    print(f"Found {len(slides)} valid slides")
    if max_slides is not None:
        slides = slides[:max_slides]

    if max_slides is not None:
        slides = slides[:max_slides]
    cols = ["slide_id","mean_R","mean_G","mean_B",
            "variance_R","variance_G","variance_B",
            "skewness_R","skewness_G","skewness_B"]
    header = True

    with open(csv_output, "w", encoding="utf-8", newline="") as f:
        header_needed = header #write header once

        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            # submit each task
            future_to_slide = {executor.submit(process_slide, slide): slide
                               for slide in slides}

            # write the results while they are processed
            for future in tqdm(concurrent.futures.as_completed(future_to_slide),
                               total=len(future_to_slide), desc="Processing Slides"):
                feat = future.result()
                if feat is None:
                    continue
                df = pd.DataFrame([feat], columns=cols)
                df.to_csv(f, header=header_needed, index=False, lineterminator="\n")
                f.flush()
                os.fsync(f.fileno())
                header_needed = False

if __name__ == "__main__":
    import argparse

    #usage example: python featureExtractor.py /path/to/wsi_dir /path/to/output.csv --max_slides 10 --max_workers 4
    parser = argparse.ArgumentParser(description="Extract features from WSI files and save to CSV.")
    parser.add_argument("wsi_dir", type=str, help="Path to directory with WSI files(.tiff or .mrxs)")
    parser.add_argument("output_csv", type=str, help="Path to output CSV file")
    parser.add_argument("--max_slides", type=int, default=None, help="Optional: max number of slides to process")
    parser.add_argument("--max_workers", type=int, default=None, help="Optional: number of parallel workers")

    args = parser.parse_args()

    save_features_to_csv(
        Path(args.wsi_dir),
        Path(args.output_csv),
        max_workers=args.max_workers,
        max_slides=args.max_slides
    )
