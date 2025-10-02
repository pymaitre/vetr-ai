import os
from vetr_ai.evaluator import Evaluator
from pathlib import Path

path_mask = Path("tests/panda/train_label_masks/0001a_mask.tiff")
path_im = Path("tests/panda/train_images/0001a_mask.tiff")
path_pred = Path("tests/panda/predictions/0001a_prediction.geojson")
output_path = "tests/panda/"
evaluator = Evaluator(path_mask,path_pred)

def test_iou():
    iou = evaluator.calculate_IoU()
    assert iou > 0 and iou < 1

def test_dice():
    dice = evaluator.calculate_DICE()
    assert dice > 0
