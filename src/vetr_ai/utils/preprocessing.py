"""Functions used during dataset preprocessing."""

from openslide import OpenSlide, open_slide
from PIL import Image
from typing import Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch


def pad(image: np.ndarray, fill_value: int) -> np.ndarray:
    """
    Pad the image/label with white/empty pixels to make it square.

    The array is expanded along the shortest axis.
    Images are three dimensional and are filled with white pixels.
    Labels are two dimensional and are filled with zero pixels.
    :param image: Image to be padded, with two possible shapes:
        - (height, width, color_channels)
        - (height, width)
    :type image: np.ndarray
    :param fill_value: Fill value for the padding.
    :type fill_value: int
    :returns: Padded array, with two possible shapes (with height==width):
        - (height, width, color_channels)
        - (height, width)
    :rtype: np.ndarray
    """
    shortest_dim = min(image.shape[:2])
    longest_dim = max(image.shape[:2])
    pad_size = longest_dim - shortest_dim
    npad = [(0, 0)] * image.ndim
    npad[np.argmin(image.shape[:2])] = (0, pad_size)
    return np.pad(image, pad_width=npad, mode="constant", constant_values=fill_value)

def flip_tile(slide: OpenSlide, coords: Tuple[int, int, int, int], level: int) -> Image.Image:
    """
    Apply horizontal flip to a tile from a slide.

    :param slide: Slide from which to extract the tile.
    :type slide: OpenSlide
    :param coords: Tuple (x, y, width, height) that defines the tile to extract.
    :type coords: Tuple[int, int, int, int]
    :param level: Level of the slide from which to extract the tile.
    :type level: int
    :return: Modified tile as a PIL Image.
    """

    tile_image = slide.read_region((coords[0], coords[1]), level, (coords[2], coords[3])).convert("RGB")
    tile_image = tile_image.transpose(Image.FLIP_LEFT_RIGHT)
    return tile_image

def flip_slide(slide: OpenSlide, level: int = 0, tile_size: Tuple[int,int]=(256,256)) -> Image.Image:
    """
    Apply horizontal flip to a slide by processing it tile by tile.
    Tiles are loaded in parallel to reduce execution time and an output PIL Image is created.
    
    :param slide: slide to process.
    :type slide: OpenSlide
    :param level: level of the slide to process.
    :type level: int
    :param tile_size: height and width of the tiles to process.
    :type tile_size: Tuple[int,int]
    :return: slide with flipped tiles
    """
    dims = slide.level_dimensions[level]  # dimensions (width, height)
    output_img = Image.new("RGB", dims)
    
    tile_coords = [] #list all the tiles coordinates
    for y in range(0, dims[1], tile_size[1]):
        for x in range(0, dims[0], tile_size[0]):
            w = min(tile_size[0], dims[0] - x)
            h = min(tile_size[1], dims[1] - y)
            tile_coords.append((x, y, w, h))
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_coords = {
            #compute the flip of the tile in concurrency
            executor.submit(flip_tile, slide, coords, level): coords
            for coords in tile_coords
        }
        for future in as_completed(future_to_coords):
            coords = future_to_coords[future] 
            flipped_tile = future.result() 
            x, y, w, h = coords #compute the new coordinates of the tile
            new_x = dims[0] - x - w  #flip the tile horizontally
            output_img.paste(flipped_tile, (new_x, y)) #paste the flipped tile in the correct position
    
    return output_img

def normalize_tile(slide: OpenSlide, coords: Tuple[int, int, int, int], level: int = 0) -> Image.Image:
    """
    Reads a tile from the slide and normalizes it using CUDA for processing if available
    
    :param slide: the slide object (OpenSlide) to read from.
    :type slide: OpenSlide
    :param coords: the coordinates (x, y, width, height) of the tile to read.
    :type coords: Tuple[int, int, int, int]
    :param level: level of the slide whre to read the tile.
    :type level: int
    :return: Normalized tile as a PIL Image.
    :rtype: Image.Image
    """
    if torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
    
    tile_image = slide.read_region((coords[0], coords[1]), level, (coords[2], coords[3])).convert("RGB")
    
    # convert in array and convert to float
    arr = torch.FloatTensor(np.array(tile_image)).to(device) / 255.0 #convert to float and normalize
    
    mean = torch.mean(arr, dim=(0, 1), keepdim=True) #compute mean
    std = torch.std(arr, dim=(0, 1), keepdim=True) 
    
    norm = (arr - mean) / (std + 1e-8) #normalize 
    norm = torch.clamp(norm, -3, 3)
    norm = ((norm + 3) / 6) * 255
    
    norm_cpu = norm.cpu().numpy().astype(np.uint8) #transfer the result in cpu and convert to uint8
    return Image.fromarray(norm_cpu, mode="RGB")

def normalize_slide(slide: OpenSlide, level: int = 0, tile_size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """
    Normalize a slide
    
    :param slide: slide to process.
    :type slide: OpenSlide
    :param level: level of the slide to process.
    :type level: int
    :param tile_size: (width, height) of the tiles to process.
    :type tile_size: Tuple[int, int]

    :return: normalized image
    :rtype: Image.Image
    """

    dims = slide.level_dimensions[level]
    output_img = Image.new("RGB", dims)
    
    tile_coords = [] #list all the tiles coordinates 
    for y in range(0, dims[1], tile_size[1]):
        for x in range(0, dims[0], tile_size[0]):
            w = min(tile_size[0], dims[0] - x)
            h = min(tile_size[1], dims[1] - y)
            tile_coords.append((x, y, w, h))
    

    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_coords = {
            executor.submit(normalize_tile, slide, coords, level): coords 
            for coords in tile_coords
        }
        for future in as_completed(future_to_coords):
            coords = future_to_coords[future]
            normalized_tile = future.result()
            output_img.paste(normalized_tile, (coords[0], coords[1]))
    
    return output_img

def add_noise_to_tile(slide: OpenSlide, coords: Tuple[int, int, int, int], level: int = 0, 
                       noise_type: str = 'gaussian', noise_amount: float = 0.05) -> Image.Image:
    """
    Add noise to a tile extracted from a slide.
    
    :param slide: slide object (OpenSlide) to read from.
    :type slide: OpenSlide
    :param coords: (x, y, width, height) coordinates of the tile to read.
    :type coords : Tuple[int, int, int, int]
    :param level: level of the slide to read the tile from.
    :type level: int
    :param noise_type: type of noise to add ('gaussian', 'salt_pepper', 'poisson').
    :type noise_type: str
    :param noise_amount: intensity of the noise to add.
    :type noise_amount: float
    :return: tile with added noise as a PIL Image.
    """
    if torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
    
    tile_image = slide.read_region((coords[0], coords[1]), level, (coords[2], coords[3])).convert("RGB")
    arr = torch.FloatTensor(np.array(tile_image)).to(device) / 255.0  # normalize to [0, 1]
    
    # select the noise type
    if noise_type == 'gaussian':
        noise = torch.randn_like(arr) * noise_amount
        noisy = arr + noise
        noisy = torch.clamp(noisy, 0.0, 1.0)  # values in interval [0, 1]
    
    elif noise_type == 'salt_pepper':
        noisy = arr.clone() 

        mask = torch.rand_like(arr[:, :, 0]) #creates a mask of random values
        salt = (mask < noise_amount/2).unsqueeze(-1).expand_as(arr) #put white pixels if the value is less than noise_amount/2
        pepper = ((mask >= noise_amount/2) & (mask < noise_amount)).unsqueeze(-1).expand_as(arr)
        
        noisy[salt] = 1.0  # white
        noisy[pepper] = 0.0  # black
    
    elif noise_type == 'poisson':
        scaling = 10.0  # scaling factor to control the intensity of the Poisson noise
        noise_poisson = torch.poisson(arr * scaling) / scaling
        noisy = arr + (noise_poisson - arr) * noise_amount
        noisy = torch.clamp(noisy, 0.0, 1.0)
    
    else:
        raise ValueError(f"Noise type '{noise_type}' unsupported.")

    noisy_image = (noisy * 255).cpu().numpy().astype(np.uint8)
    return Image.fromarray(noisy_image, mode="RGB")


def add_noise_to_slide(slide: OpenSlide, level: int = 0, tile_size: Tuple[int, int] = (512, 512), 
                       noise_type: str = 'gaussian', noise_amount: float = 0.05) -> Image.Image:
    """
    Add noise to a whole slide by processing it tile by tile.
    
    :param slide: slide ojbect to read from.
    :type slide: OpenSlide
    :param level: level of the slide to read from
    :type level: int
    :param tile_size: (width, height) of the tile to read.
    :param noise_type: ('gaussian', 'salt_pepper', 'poisson')
    :type noise_type: str
    :param noise_amount: noise intensity 
    :type noise_amount: float
    :return: new PIL Image with noise added.
    """
    dims = slide.level_dimensions[level]
    output_img = Image.new("RGB", dims)
    
    tile_coords = []
    for y in range(0, dims[1], tile_size[1]):
        for x in range(0, dims[0], tile_size[0]):
            w = min(tile_size[0], dims[0] - x)
            h = min(tile_size[1], dims[1] - y)
            tile_coords.append((x, y, w, h))
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_coords = {
            executor.submit(add_noise_to_tile, slide, coords, level, noise_type, noise_amount): coords 
            for coords in tile_coords
        }
        
        for future in as_completed(future_to_coords):
            coords = future_to_coords[future] 
            noisy_tile = future.result()
            output_img.paste(noisy_tile, (coords[0], coords[1])) # paste the noisy tile in the output image
    
    return output_img