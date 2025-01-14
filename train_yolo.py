from ultralytics import YOLO
import numpy
import torch
import pandas
from ultralytics.utils.plotting import plot_results

plot_results("path/to/results.csv")  # plot 'results.csv' as 'results.png'

# Load a COCO-pretrained YOLOv8n model
model = YOLO("yolov5m6.pt")

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data="panda.yaml", epochs=100, imgsz=1280)
plot_results("path/to/results.csv")