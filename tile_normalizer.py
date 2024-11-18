import numpy as np
import cv2
from matplotlib import pyplot as plt
import os 
import tifffile as tiff
import glob
from PIL import Image

#################################
from normalize_HnE import norm_HnE

#################################

def tile_normalizer(source_dir, output_dir, sub_dir=True, max_mean=235, 
                    min_std=15): 
    
    if sub_dir==False: 
        file_list = glob.glob(source_dir + "/*")
        for filename in file_list:
            tile_name=Image.open(filename)
            tile_name_np = np.array(tile_name)
            filename = filename[len(output_dir)-1:-4]
                #Save original tile
        #    tiff.imsave(orig_tile_dir_name+tile_name + "_original.tif", temp_tile_np)
                
            if tile_name_np.mean() < 230 and tile_name_np.std() > 10:
                    print("Processing tile number:", filename)
                    norm_img, H_img, E_img = norm_HnE(tile_name_np, Io=240, alpha=0.75, beta=0.1)
                #Save the norm tile, H and E tiles      
                    
                    tiff.imsave(output_dir + "/" + filename +"_norm.tif", norm_img)
         #           tiff.imsave(H_tile_dir_name+ filename + "_H.tif", H_img)
         #           tiff.imsave(E_tile_dir_name+ filename + "_E.tif", E_img)
                    
            else:
                print("NOT PROCESSING TILE:", filename)
    if sub_dir==True: 
        
        folder_list = []
        file_list = []     
        for folders, subfolders, files in os.walk(source_dir + "/"):
#    print(folders)
            folder_list.append(subfolders)
            file_list.append(files)

        file_list = file_list[1:]
        folder_list = folder_list[0]   

        for folder in folder_list: 
            os.mkdir(output_dir + "/" + folder_list[folder_list.index(folder)])
            current_path = output_dir + "/" + folder_list[folder_list.index(folder)] + "/"
            for file in file_list[folder_list.index(folder)]: 
                tile_name = Image.open(source_dir + "/" + folder +"/"+file)
#        print(tile_dir+folder+"/"+file)
                tile_name_np = np.array(tile_name)
                filename = file[1:-4]+"_norm.tif"
                if tile_name_np.mean() < max_mean and tile_name_np.std() > min_std:
                    print("Processing tile number:", filename)
                    norm_img = norm_HnE(tile_name_np, Io=240, alpha=1, beta=0.15)
        #Save the norm tile, H and E tiles      
            
                    if np.mean(norm_img) < 230 and np.std(norm_img) > 10:
                        print("Processing tile number:", filename)
                        tiff.imsave(current_path + filename, norm_img)
 #           tiff.imsave(H_tile_dir_name+ filename + "_H.tif", H_img)
 #           tiff.imsave(E_tile_dir_name+ filename + "_E.tif", E_img)
                    else:
                       print("NOT PROCESSING TILE:", filename)
                else:
                    print("NOT PROCESSING TILE:", filename)