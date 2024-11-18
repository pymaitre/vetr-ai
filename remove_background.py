import os
import cv2
import numpy as np
from skimage import util

def remove_background (source_dir, output_dir, sub_dir=True):
    if sub_dir == False:
        for filename in os.listdir(source_dir + "/"):
            if filename.endswith(".tif"):
                img_original = cv2.imread(source_dir+"/"+filename)
                img = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
                thresh = 200
                img = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)[1]
                img = util.invert(img)
            #make as binary
                img[img!=0] = 255
            # dilate images
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
                img = cv2.dilate(img, kernel)
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                img_final = cv2.bitwise_and(img_original, img)
                img_final[np.where((img_final==[0,0,0]).all(axis=2))] = [255,255,255]
                output_file_name = output_dir+filename+"_modified.jpg"
                cv2.imwrite(output_file_name, img_final)
                print("Saving "+output_file_name)
            else:
                break

    if sub_dir == True: 

#if files are organized in subfolders, as the outcome of Open_slide.py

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
        
#        print(tile_dir+folder+"/"+file)

            img_original = cv2.imread(source_dir + "/" + folder + "/" + file)
            img = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
            thresh = 200
            img = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)[1]
            img = util.invert(img)
        #make as binary
            img[img!=0] = 255
        # dilate images
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
            img = cv2.dilate(img, kernel)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            img_final = cv2.bitwise_and(img_original, img)
            img_final[np.where((img_final==[0,0,0]).all(axis=2))] = [255,255,255]
#        os.mkdir(output_dir + folder_list[folder_list.index(folder)])
#        current_path = output_dir + folder_list[folder_list.index(folder)] + "/"
            output_file_name = current_path + str(file_list[folder_list.index(folder)][file_list[folder_list.index(folder)].index(file)])[0:-4] + ".jpg"
            cv2.imwrite(output_file_name, img_final)
            print("Saving "+output_file_name)

#    else:
#        break