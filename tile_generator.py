import openslide
import numpy as np
from matplotlib import pyplot as plt
from openslide.deepzoom import DeepZoomGenerator
import tifffile as tiff
import glob
from PIL import Image
from skimage import io
import os 

##########################################
#import the functions from the other files

from save_interest_tiles import save_interest_tiles
##########################################
def tile_generator(tile_size, source_dir, output_dir, slide_format = ".mrxs", overlap = 0,
                   limit_bounds=False, max_mean=235, 
                   min_mean=215, min_std=10, max_slide = 99999):
    file_list = glob.glob(source_dir + "/*" 
                          + slide_format
                          )
    for filename in file_list:
        temp_slide = openslide.open_slide(filename)
        os.mkdir(output_dir + "/Tiles n°" + str(file_list.index(filename)))
        current_path = output_dir + "/Tiles n°" + str(file_list.index(filename)) + "/"
        temp_tiles = DeepZoomGenerator(temp_slide, tile_size=tile_size, 
                                       overlap = overlap, limit_bounds=limit_bounds)
        save_interest_tiles(current_path, temp_tiles, level=len(temp_tiles.level_tiles)-1,
                            max_mean=max_mean, min_mean=min_mean, min_std=min_std, 
                            max_slide=max_slide)
    
        print("Tiles from " + filename + " processed!")