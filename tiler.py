from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from openslide import open_slide
from PIL import Image
import torch
from tqdm import tqdm

DATASET_PATH = Path("/media") / "Ric.FisicaSanitaria" / "Palazzo" / "Database" / "ptmc_panda"
# DATASET_PATH = Path("/media") / "Ric.FisicaSanitaria" / "Palazzo" / "Database" / "Pat_DB"

list(DATASET_PATH.iterdir())

# first_image = list((DATASET_PATH / "train_images").iterdir())[0]
first_image = DATASET_PATH / "train_images" / "0a0f8e20b1222b69416301444b117678.tiff"

# first_image = DATASET_PATH / "-_17-8-2023_09-17-47.mrxs"

print(first_image)

best_model_path = Path("/") / "media" / "Ric.FisicaSanitaria" / "AAAshared" / "code" / "tiling_wsi_models" / "best_100epochs_yolo5.pt"
model = torch.hub.load("ultralytics/yolov5", "custom",path=best_model_path)  # local model

slide = open_slide(
    first_image
)
image_size = slide.level_dimensions[0]
print(image_size)
tile_size = (256, 256)
save_dir = Path("/media") / "Ric.FisicaSanitaria" / "Palazzo" / "Database" / "ptmc_panda" / "tile_predictions"
tissue_path = save_dir / "tissue"
background_path = save_dir / "background"
tissue_path.mkdir(exist_ok=True, parents=True)
background_path.mkdir(exist_ok=True, parents=True)


new_im = Image.new('RGB', image_size)
new_im.paste((0,255,0), (0, 0, *image_size))

for x_i in tqdm(range(image_size[0] // tile_size[0])):
    for y_i in range(image_size[1] // tile_size[1]):
        region = slide.read_region((x_i * tile_size[0], y_i * tile_size[1]), 0, tile_size).convert("RGB")
        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=FutureWarning)
            results = model(region)
        if len(results.pred[0]) == 0:
            save_path = background_path
        else:
            save_path = tissue_path
            tissue_img = Image.fromarray(results.ims[0])
            new_im.paste(tissue_img, (x_i * tile_size[0], y_i * tile_size[1]))
        plt.imshow(results.ims[0])
        plt.savefig(save_path / f"{x_i}_{y_i}.png")

new_im.save(Path.home() / "Desktop" / "tissue.tiff")
