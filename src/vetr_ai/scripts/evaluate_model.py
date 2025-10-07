import yaml

from vetr_ai.evaluator import Evaluator
from vetr_ai.utils import parse_args


def evaluate():
    """
    Run evaluator to calculate DICE, IOU between the segmentation prediction and ground truth mask.
    It also save the plot of the overlay, a .yml config definition is located in "conf/conf_evaluator.yml"
    """
    arguments = parse_args("-y", "--yaml", "Path containing the config for evaluation")
    yaml_path = arguments.yaml
    conf = yaml.safe_load(yaml_path.read_text())
    path_mask_gt = conf["path_gt"]
    path_mask_pred = conf["path_predicted"]
    path_original = conf["path_original"]
    output_path = conf["path_output"]
    eval = Evaluator(path_mask_gt, path_mask_pred)
    iou = eval.calculate_IoU()
    dice = eval.calculate_DICE()
    print(eval)
    eval.plot_overlay(path_original, out_path=output_path)


if __name__ == "__main__":
    evaluate()
