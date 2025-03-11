# Vetr-AI
Vetr-AI is a Python library for processing Whole Slide Images (WSI) in prostate cancer research. <br/>
The name is a play on words, inspired by the Italian term vetrai, meaning glassmakers.
## Structure
- *contours/* – scripts to transform segmentation into a mask.
- *dataHandler/* – functions to process the PANDA dataset into a format compatible with YOLO.
- *prediction/* – functions for applying YOLO-based inference to extract tiles.
- *tiff_writer/* – utility functions to create pyramidal TIFF images.

## Requirements 
- python 3.10
- matplotlib
- numpy
- openslide-python
- pillow
- scikit-image
- tifffile
- pandas
- torch
- tqdm
- opencv-python
- pyyaml
- imagecodecs
- shapely
## How to install
```bash
# Clone the repository or download it
git clone git@github.com:pymaitre/vetr-ai.git
# Open the repository
cd vetr-ai
# Create and/or activate the venv
# Install the library
pip install -e .
```
## Usage
