import numpy as np
import tifffile as tiff
import os
import cv2
import numpy as np
from skimage import util
from matplotlib import pyplot as plt
import tifffile as tiff
import glob
from PIL import Image
import openslide
from openslide.deepzoom import DeepZoomGenerator
from skimage import io

#################################################
from save_interest_tiles import save_interest_tiles
from normalize_HnE import norm_HnE
from remove_background import remove_background
from tile_normalizer import tile_normalizer
from tile_generator import tile_generator
#################################################

#Directory of starting images, must be Openslide-compatible format, no sub-folders
image_dir = "/mnt/c/Users/scarf/Desktop/Panda_images"

#Directories for the output of each of the functions, must be empty
#The tile_generator function organizes the tiles in sub-folders within the output directory.
output_dir = '/mnt/c/Users/scarf/Desktop/Panda_tiles'
norm_dir = '/mnt/d/Images/Norm_tiles'
no_background_dir = '/mnt/d/Images/No_bg_tiles'

#Split each image in tiles of the desired size, and save them into an output directory
#divided in sub-folders for each starting image. The keyword arguments are all default
#except slide_format, which is =".mrxs".

tile_generator(256, image_dir, output_dir, slide_format = ".tiff", overlap = 0,
                   limit_bounds=False, max_mean=245, 
                   min_mean=215, min_std=10, max_slide = 999999)

#If you want to use normalized and background-less images, I suggest to do normalization 
#before background removal. In tissue with a lot of holes, such as adipose tissue, 
#background removal is not perfect and might be worth to skip it.
#The keyword arguments are all default

tile_normalizer(output_dir, norm_dir, sub_dir=True, max_mean=235, 
                    min_std=15)

remove_background (norm_dir, no_background_dir, sub_dir=True)