import os
from vetr_ai.evaluator import Evaluator
from pathlib import Path

path_mask_gt =Path()
path_mask_pred = Path()
evaluator = Evaluator(path_mask_gt,path_mask_pred)