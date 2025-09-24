from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import shapely
import seaborn as sns

def extract_counts(mask_gt: np.ndarray, mask_pred: np.ndarray) -> tuple[int,int,int,int]:
    mask_gt = mask_gt.astype(bool)
    mask_pred = mask_pred.astype(bool)
    tp = np.logical_and(mask_gt, mask_pred).sum()
    fp = np.logical_and(~mask_gt,mask_pred).sum()
    fn = np.logical_and(mask_gt,~mask_pred).sum()
    tn = np.logical_and(~mask_gt,~mask_pred).sum()
    return tp,tn,fp,fn

class Evaluator():
    def __init__(self, mask_gt: shapely.Polygon, mask_pred: shapely.Polygon, CSV_path: Path = None):
        """
        Class used to evaluate results from Segmentation model.
        :param mask_gt: binary mask of the ground truth data
        :param mask_pred: binary mask of predicted data
        """
        self.mask_gt = mask_gt
        self.mask_pred = mask_pred
        self.path = CSV_path
        self.summary = pd.DataFrame()

    def __repr__(self):
        return self.summary
    
    def calculate_IoU_crop(self) -> float:
        intersection = self.mask_gt.intersection(self.mask_pred).area
        union = self.mask_gt.union(self.mask_pred).area
        iou = intersection/union
        self.summary["IOU"] = iou
        return iou
    
    def calculate_DICE(self, full_slice: bool = True) -> float:
        iou = self.calculate_IoU()
        dice = (2*iou)/(1+iou)
        self.summary["DICE"] = dice
        return dice
    
    """
    def calculate_recall_precision_F1_crop(self) -> float:
        tp,tn,fp,fn = extract_counts (self.mask_gt, self.mask_pred)
        precision = tp/(tp+fp)
        recall = tp/(tp+fn)
        f1_score = 2 * precision * recall / (precision+recall)
        self.summary["precision"] = precision
        self.summary["recall"] = recall
        self.summary["f1_score"] = f1_score

        return precision, recall, f1_score

    def plot_confusionMatrix_crop(self, save: bool = False):
        tp,tn,fp,fn = extract_counts (self.mask_gt, self.mask_pred)
        matrix = [[tn,fp],
                  [fn,tp]]
        labels = np.arrayù([["TN, FP"],["FN", "TP"]])
        counts = np.array(([tn,fp],[fn,tp]))
        text = (labels + "\n" + counts.astype(str))
        plt.figure
        sns.heatmap(matrix, annot = text, fmt="", cbar= False, xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        plt.title("Confusion Matrix")
        plt.xlabel("Prediction")
        plt.ylabel("Ground Truth")
        if save:
            save_path = self.path.parent + "/confusion_matrix.png"
            plt.savefig(save_path,bbox_inches = "tight", dpi = 300)
            plt.close()
        else:
            plt.show()
    """