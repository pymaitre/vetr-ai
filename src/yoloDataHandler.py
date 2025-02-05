from pathlib import Path
import numpy as np
import pandas as pd
import openslide
from openslide import open_slide
from PIL import Image
import cv2
from multiprocessing.pool import ThreadPool
from multiprocessing import Value
from utils import clean_cache, pad, find_tissue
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
        self.errors_id = []
        self.processed_patients = Value('i', 1)
        self.num_workers = num_workers
        # Getting the training and validation dataframes
        self.df = pd.read_csv(self.input_path / "train.csv", index_col=0)
        # Resize the dataset
        self.df = self.df.iloc[:self.limit]
        self.LEVELS = [0,1,2]
        self.IMAGE_SIZES = [(3600,3600),(2000,2000),(5800,5800),(1000,1000),(4000,4000)]
        self.change_ratio = change_ratio

    # Preprocess the slides
    def create_yoloDataset(self, train_size: float = 0.8, preview: bool = False):
        """
        Create train-validation set in yolo training format (currently working only on PANDA dataset format)
    
        :param train_size: train-val ratio for the dataset ex. train_size = 0.8 means 80% for training 20% for validation
        :type train_size: float
        :param preview: if True, save a preview image for each patient that show both wsi and bounding box
        :type preview: bool

        """
        # Cleaning the cache
        clean_cache(self.output_path)
        # Resize dataset to limit size 
        train_size = int(len(self.df) * 0.8)
        train_df = self.df.iloc[:train_size]
        val_df = self.df.iloc[train_size:]
        #Creating output directories for training and start training
        train_cache_image_dir = self.output_path / "train_images"
        val_cache_image_dir = self.output_path / "val_images"
        train_cache_image_dir.mkdir(exist_ok=True, parents=True)
        (train_cache_image_dir / "images").mkdir(exist_ok=True)
        (train_cache_image_dir / "labels").mkdir(exist_ok=True)
        if preview:
            (train_cache_image_dir / "bboxes").mkdir(exist_ok=True)
        #start training
        self.__preprocess_slides(train_df, train_cache_image_dir, preview)
        #Creating output directories for validation 
        val_cache_image_dir.mkdir(exist_ok=True, parents=True)
        (val_cache_image_dir / "images").mkdir(exist_ok=True)
        (val_cache_image_dir / "labels").mkdir(exist_ok=True)
        if preview:
            (val_cache_image_dir / "bboxes").mkdir(exist_ok=True)
        #start validation
        self.__preprocess_slides(val_df, val_cache_image_dir, preview)

    #Create a pool of processes to process multiple patients at once 
    def __preprocess_slides(
        self,
        df = pd.DataFrame,
        output_path = Path,
        preview: bool = False
    ):
        # Limit the number of rows to process
        patients = df.head(self.limit).index.tolist()
        # Create a ThreadPool for parallel processing
        pool = ThreadPool(processes= self.num_workers)
        tasks = [(patient_name, output_path, preview) for patient_name in patients]
        #Partial to give arguments to __process_slide
        process_slide_with_args = partial(self.__process_slide, output_path=output_path, preview=preview)
        tasks = [(patient_name) for patient_name in patients]
        # Apply the function across all tasks asynchronously using map
        results = pool.map(process_slide_with_args, tasks)
        # After processing, merge the error lists
        for result in results:
            self.errors_id.extend(result)
        # Close the pool and wait for the threads to finish
        pool.close()
        pool.join()

        print("Errors with the following patients:")
        print(self.errors_id)
    
    # Helper function to process each slide
    def __process_slide(self, patient_name, output_path, preview: bool = False,):
        self.processes = self.num_workers
        level, x, y = 0, 0, 0
        tissues = []
        images_sizes = []
        print(f"Processing patient {patient_name}")
        # Opening files
        try:
            slide_train = open_slide(self.input_path / "train_images" / f"{patient_name}.tiff")
            slide_mask = open_slide(self.input_path / "train_label_masks" / f"{patient_name}_mask.tiff")
        except Exception as e:
            if isinstance(e, FileNotFoundError):
                print(f"Label not found for patient {patient_name}")
            else:
                print(f"Error on reading slides for patient {patient_name}")
            return self.errors_id
        
        image_size = slide_train.level_dimensions[0]
        #Open the whole label slide once -> if patient should be resized then re-open the label later otherwise keep the full wsi as region
        try:
            wsi_mask = slide_mask.read_region((x, y), 0, image_size)
            wsi_mask_copy = wsi_mask.copy()
        except:
            print(f"Error on reading region of mask for patient {patient_name}")
            self.errors_id.append(patient_name)
            return self.errors_id
        
        if self.processed_patients.value % self.change_ratio == 0:
                n_tissue = random.randint(1,3)
                for i in range(n_tissue):
                    image_size = random.choice(self.IMAGE_SIZES)
                    images_sizes.append(image_size)
                    try:
                        (x,y) = find_tissue(np.asarray(wsi_mask_copy)[:,:,0],image_size,percentage=0.30)
                        #print(f"x,y of patient{patient_name}: ", (x,y))
                        tissues.append((x,y))
                        #remove selected tissue from the copy for next iteration to avoid selecting same tissue and increase speed
                        wsi_mask_copy = np.array(wsi_mask_copy)
                        wsi_mask_copy[x:(x+image_size[0]), y:image_size[1]] = 0
                    except:
                        print(f"Error on extracting tissue {patient_name}")
                        self.errors_id.append(patient_name)
                        return self.errors_id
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
                self.errors_id.append(patient_name)
                return self.errors_id
            
        new_w, new_h = 1280, 1280
        if (len(tissues)>1):
            combined_image_pil = Image.fromarray(combined_image)
            rescale_img = combined_image_pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
        else:
            rescale_img = wsi_image.resize((new_w, new_h), Image.Resampling.BILINEAR)

        image_array = np.array(rescale_img)
        image = pad(image_array.T, 0xFF).T
        im = Image.fromarray(image, mode="RGB")
        im.save(output_path / "images" / f"{patient_name}.png")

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
                    self.errors_id.append(patient_name)
                    return self.errors_id
        if (len(tissues)>1):
            combined_mask_pil = Image.fromarray(combined_mask)
            rescale_img_mask = combined_mask_pil.resize((new_w, new_h), Image.Resampling.NEAREST)
        else:
            rescale_img_mask = wsi_mask.resize((new_w, new_h), Image.Resampling.NEAREST)

        image_array_mask = np.array(rescale_img_mask)[:, :, 0]  # Only use the first channel
        label = pad(image_array_mask, 0)
        contours = cv2.findContours(label.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        classes = []
        yolo_label = []
        im = np.array(im)
        for bbox in contours:
            x_min, y_min = bbox[:, 0, :].min(axis=0)
            x_max, y_max = bbox[:, 0, :].max(axis=0)
            if (x_max - x_min < 2) or (y_max - y_min < 2):
                continue
            class_label = 0
            xc = (x_max + x_min) / 2 / new_w
            yc = (y_max + y_min) / 2 / new_h
            wi = (x_max - x_min) / new_w
            he = (y_max - y_min) / new_h
            if (wi * he <= 0.00012):
                print(f"Bounding box too small for patient {patient_name}, skipping it!")
                continue
            classes.append(class_label)
            yolo_label.append(f"{class_label} {xc} {yc} {wi} {he}")
            if preview:
                cv2.rectangle(im, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        yolo_label = "\n".join(yolo_label)
        (output_path / "labels" / f"{patient_name}.txt").write_text(yolo_label)
        if preview:
            im = Image.fromarray(im, mode="RGB")
            im.save(output_path / "bboxes" / f"{patient_name}.jpeg")
        with self.processed_patients.get_lock():
            self.processed_patients.value += 1
        print(f"Patient {patient_name} processed without problems, patients processed: {self.processed_patients.value-1}")
        return self.errors_id
