from pathlib import Path
import numpy as np
import pandas as pd
from openslide import open_slide
from PIL import Image
import cv2
from multiprocessing.pool import ThreadPool
from multiprocessing import Value
from utils import clean_cache, pad, find_tissue, create_cache_directory, find_quarter, check_bbox
# Use functools.partial to bind output_path and preview to __process_slide
from functools import partial
import random



class YoloDataHandler():    
    def __init__(self, input_path: Path, output_path: Path, limit: int = 8000, num_workers: int = 1, change_ratio: int = 4):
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
        :param change_ratio: number of patients to wait before changing slide level and tile size
        :type change_ratio: int
        
        """
        self.input_path = input_path
        self.output_path = output_path
        self.limit = limit        
        self.processed_patients = Value('i', 1)
        self.num_workers = num_workers
        self.df = pd.read_csv(self.input_path / "train.csv", index_col=0)
        # Resize the dataset
        self.df = self.df.iloc[:self.limit]
        self.LEVELS = [0,1,2]
        self.IMAGE_SIZES = [(3600,3600),(2000,2000),(5800,5800),(1000,1000),(4000,4000)]
        self.change_ratio = change_ratio


    # Preprocess the slides
    def create_yolo_dataset(self, train_size: float = 0.8, preview: bool = False, percentage_full: float = 0.05):
        """
        Create train-validation set in yolo training format (currently working only on PANDA dataset format)
    
        :param train_size: train-val ratio for the dataset ex. train_size = 0.8 means 80% for training 20% for validation
        :type train_size: float
        :param preview: if True, save a preview image for each patient that show both wsi and bounding box
        :type preview: bool

        """
        clean_cache(self.output_path)
        train_size = int(len(self.df) * 0.8)
        train_df = self.df.iloc[:train_size]
        val_df = self.df.iloc[train_size:]
        train_fullres_df = train_df.iloc[:int(train_size*percentage_full)]
        val_fullres_df = val_df.iloc[:int(len(val_df)*percentage_full)]
        train_dir = create_cache_directory(self.output_path,"train_images", preview)
        val_dir = create_cache_directory(self.output_path,"val_images", preview)
        #Train full resolution
        print("Processing full resolution training set")
        self.__preprocess_slides(train_fullres_df, train_dir, preview, full_res=True)
        #Validation full resolution tiles
        print("Processing full resolution validation set")
        self.__preprocess_slides(val_fullres_df, train_dir, preview, full_res=True)
        #start training
        print("Processing resized training set")
        self.__preprocess_slides(train_df, train_dir, preview)
        #start validation
        print("Processing resized validation set")
        self.__preprocess_slides(val_df, val_dir, preview)

    #Create a pool of processes to process multiple patients at once 
    def __preprocess_slides(
        self,
        df: pd.DataFrame,
        output_path: Path,
        preview: bool = False,
        full_res: bool = False
    ):
        # Limit the number of rows to process
        patients = df.head(self.limit).index.tolist()
        # Create a ThreadPool for parallel processing
        #Partial to give arguments to __process_slide
        pool = ThreadPool(processes= self.num_workers)
        if full_res:
            process_slide_quarter_args = partial(self.__process_quarter, output_path=output_path, preview=preview)
            tasks = [(patient_name) for patient_name in patients]
            # Apply the function across all tasks asynchronously
            pool.map(process_slide_quarter_args, tasks)
            # After processing, merge the error lists
            # Close the pool and wait for the threads to finish
            pool.close()
            pool.join()

            
        else:
            process_slide_with_args = partial(self.__process_slide, output_path=output_path, preview=preview)
            tasks = [(patient_name) for patient_name in patients]
            # Apply the function across all tasks asynchronously
            pool.map(process_slide_with_args, tasks)
            # Close the pool and wait for the threads to finish
            pool.close()
            pool.join()

    
    def open_slides(self, patient_name):
        slide_train = open_slide(self.input_path / "train_images" / f"{patient_name}.tiff")
        slide_mask = open_slide(self.input_path / "train_label_masks" / f"{patient_name}_mask.tiff")
        return slide_train,slide_mask
    
    def get_mask_label(self, tile_sizes: tuple[int,int], label: np.ndarray, patient_name: str, img = None ):
        contours = cv2.findContours(label.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, )[0]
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
            if (wi * he <= 0.01):
                continue
            yolo_label.append(f"{class_label} {xc} {yc} {wi} {he}")
            if img is not None:
                cv2.rectangle(im, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        if img is not None:
            im = Image.fromarray(im, mode="RGB")
        yolo_label = "\n".join(yolo_label)
        return yolo_label, im

    def __process_quarter(self, patient_name, output_path, preview: bool = False):
        tile_width, tile_height = 1280,1280
        level = 0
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
        #print("Original image size: ", image_size)
        #Open the whole label slide once
        try:
            wsi_mask = slide_mask.read_region((0, 0), 0, image_size)
            wsi_mask_copy = np.asarray(wsi_mask)[:,:,0].copy().swapaxes(0,1)
            #print("wsi_mask_copy shape: ", wsi_mask_copy.shape)
        except:
            print(f"Error on reading region of mask for patient {patient_name}")
            return
        try:
            (x,y), (width,height) = find_quarter(wsi_mask_copy)
            print(x,y, width, height)
        except:
            print("Error finding quarter")
            return
        #print(f"x={x}, y={y}, image_size={image_size}")
        if x + width > wsi_mask_copy.shape[0] or y + height > wsi_mask_copy.shape[1]:
            print(f"Warning: The coordinates ({x}, {y}) with image size {image_size} are out of bounds.")
            

        #print("Quarter x,y: ", (x,y), "image size: ", image_size)
        wsi_mask_copy = wsi_mask_copy[x:x+width, y:y+height]
        wsi_image = np.asarray(slide_train.read_region((x,y), level, (width, height))[:,:,:3].swapaxes(0,1)
        wsi_image_copy = wsi_image.copy()
        if wsi_image_copy.shape[1] % tile_height != 0 or wsi_image_copy.shape[0] % tile_width != 0:
            try:
                #print("Warning: Image dimensions are not divisible by tile size, padding will be applied.")
                padded_wsi_image = np.pad(wsi_image_copy, ((0, (tile_width - wsi_image_copy.shape[0] % tile_width)),
                                                            (0, (tile_height - wsi_image_copy.shape[1] % tile_height)),
                                                            (0, 0)), mode='constant', constant_values=255)

                padded_wsi_mask = np.pad(wsi_mask_copy, ((0, (tile_width - wsi_mask_copy.shape[0] % tile_width)),
                                                        (0, (tile_height - wsi_mask_copy.shape[1] % tile_height))), mode='constant')
                
                #reshape the padded arrays to get tiles
                wsi_image_copy = padded_wsi_image.reshape(
                    padded_wsi_image.shape[0] // tile_width, tile_width,
                    padded_wsi_image.shape[1] // tile_height, tile_height,
                    3,
                )
                wsi_mask_copy = padded_wsi_mask.reshape(
                    padded_wsi_mask.shape[0] // tile_width, tile_width,
                    padded_wsi_mask.shape[1] // tile_height, tile_height,
                )
            except:
                print("Error with padding and reshape")
                return
        else:
            try:
                wsi_image_copy = wsi_image_copy.reshape(
                    wsi_image_copy.shape[0] // tile_width, tile_width,
                    wsi_image_copy.shape[1] // tile_height, tile_height,
                    3,
                )
                wsi_mask_copy = wsi_mask_copy.reshape(
                    wsi_mask_copy.shape[0] // tile_width, tile_width,
                    wsi_mask_copy.shape[1] // tile_height, tile_height,
                )
            except:
                print("Error wish reshape")
                return
        count = 0
        #TO DO: enumarate con itertools.product
        for i in range(wsi_image_copy.shape[0]):
            for j in range(wsi_image_copy.shape[2]):
                count += 1
                try:
                    img = wsi_image_copy[i,:,j]
                except:
                    print("Error reading image with patient ", patient_name, "_",count)
                    return
                #Take label
                try:
                    label = wsi_mask_copy[i,:,j]
                    yolo_label, im = self.get_mask_label(tile_sizes=(tile_width,tile_height),label=label,patient_name=patient_name, img=img)
                    (output_path / "labels" / f"{patient_name}_{count}.txt").write_text(yolo_label)
                    if preview:
                        im.save(output_path / "bboxes" / f"{patient_name}_{count}.jpeg")
                    image = Image.fromarray(img, mode="RGB")
                    image.save(output_path / "images" / f"{patient_name}_{count}.png")
                except IndexError:
                    print("Error reading label with patient ", patient_name, "_", count)
                    return
        print("Patient: ", patient_name, " processed!")

    # Helper function to process each slide
    def __process_slide(self, patient_name, output_path, preview: bool = False):
        level, x, y = 0, 0, 0
        tissues = []
        images_sizes = []
        print(f"Processing patient {patient_name}")
        try:
            slide_train, slide_mask = self.open_slides(patient_name)
        except FileNotFoundError:
            print(f"Label not found for patient {patient_name}")
            return
        except Exception:
            print(f"Error on reading slides for patient {patient_name}")
            return
        image_size = slide_train.level_dimensions[0]
        #Open the whole label slide once -> if patient should be resized then re-open the label later otherwise keep the full wsi as region
        try:
            wsi_mask = slide_mask.read_region((x, y), 0, image_size)
            wsi_mask_copy = np.asarray(wsi_mask)[:,:,0].copy()
        except:
            print(f"Error on reading region of mask for patient {patient_name}")
            return
        
        if self.processed_patients.value % self.change_ratio == 0:
                n_tissue = 3
                for i in range(n_tissue):
                    image_size = random.choice(self.IMAGE_SIZES)
                    images_sizes.append(image_size)
                    try:
                        tissue_coords = find_tissue(wsi_mask_copy,image_size,percentage=0.20)
                        if (tissue_coords is None):
                           print("Couldn't find tissue")
                           continue 
                        x,y = tissue_coords
                        #print(f"x,y of patient{patient_name}: ", (x,y))
                        #print(x,y,image_size[0],image_size[1])
                        #remove selected tissue from the copy for next iteration to avoid selecting same tissue
                        if x + image_size[0] <= wsi_mask_copy.shape[0] and y + image_size[1] <= wsi_mask_copy.shape[1]:
                            wsi_mask_copy[x:(x+image_size[0]), y:(y+image_size[1])] = 0
                        else: 
                            print("Out of bounds!")
                            continue
                        tissues.append(tissue_coords)
                    except:
                        print(f"Error on extracting tissue {patient_name}")
                        return
                #TO DO: work on different levels, starting from points of level 0 use magnitude and properties of the random level to transform the image. Skipping for the moment 
                #level = random.choice(self.LEVELS)
        else:
            #normally tissues contains only 0,0 to process the whole slide
            tissues.append((x,y))
            images_sizes.append(image_size)
        if (len(images_sizes)>1):     
            total_width = sum(width for width, height in images_sizes)
            max_height = max(height for width, height in images_sizes)
            combined_image = np.ones((max_height, total_width, 3), dtype=np.uint8) * 255
            combined_mask = np.zeros((max_height, total_width, 3), dtype=np.uint8)
            x_offset_train = 0
            x_offset_mask = 0
        for i in range(len(tissues)):
            #images processing
            try:
                wsi_image = slide_train.read_region(tissues[i], level, images_sizes[i])
                wsi_image = wsi_image.convert("RGB")
                if(len(tissues)>1):
                    wsi_image = np.array(wsi_image)
                    combined_image[:images_sizes[i][1], x_offset_train:x_offset_train + images_sizes[i][0], :] = wsi_image[:, :, :3]
                    x_offset_train += images_sizes[i][0]  # place the next tile next to the current one
            except:
                print(f"Error on reading region of image for patient {patient_name}")
                return
            
        new_w, new_h = 1280, 1280
        if (len(tissues)>1):
            combined_image_pil = Image.fromarray(combined_image)
            rescale_img = combined_image_pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
        else:
            rescale_img = wsi_image.resize((new_w, new_h), Image.Resampling.BILINEAR)

        image_array = np.array(rescale_img)
        image = pad(image_array.T, 0xFF).T
        

        #label processing
        if self.processed_patients.value % self.change_ratio == 0:
            for i in range(len(tissues)):
                try:
                    wsi_mask = slide_mask.read_region(tissues[i], level, images_sizes[i])
                    if(len(tissues)>1):
                        wsi_mask = np.array(wsi_mask)
                        combined_mask[:images_sizes[i][1], x_offset_mask:x_offset_mask + images_sizes[i][0], 0] = wsi_mask[:, :, 0]
                        x_offset_mask += images_sizes[i][0]  # place the next tile next to the current one
                except:
                    print(f"Error on reading region of mask for patient {patient_name}")
                    return
        if (len(tissues)>1):
            combined_mask_pil = Image.fromarray(combined_mask)
            rescale_img_mask = combined_mask_pil.resize((new_w, new_h), Image.Resampling.NEAREST)
        else:
            rescale_img_mask = wsi_mask.resize((new_w, new_h), Image.Resampling.NEAREST)
        image_array_mask = np.array(rescale_img_mask)[:, :, 0]  # Only use the first channel
        label = pad(image_array_mask, 0)
        im = Image.fromarray(image, mode="RGB")
        im.save(output_path / "images" / f"{patient_name}.png")
        yolo_label, im = self.get_mask_label((new_w,new_h), label, patient_name, img = im )
        (output_path / "labels" / f"{patient_name}.txt").write_text(yolo_label)
        if preview:
            im.save(output_path / "bboxes" / f"{patient_name}.jpeg")
        with self.processed_patients.get_lock():
            self.processed_patients.value += 1
        print(f"Patient {patient_name} processed without problems, patients processed: {self.processed_patients.value-1}")
