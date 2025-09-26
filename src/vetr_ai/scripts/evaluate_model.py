from vetr_ai.evaluator import Evaluator

path_mask_gt = "/home/ricciardi.giuseppe@ihsr.dom/Desktop/vetr-ai_results/labels/83388ee25283c6bdc0cd5ed50b5fb50d_mask.tiff"
path_mask_pred = "/home/ricciardi.giuseppe@ihsr.dom/Desktop/vetr-ai_results/predictions/83388ee25283c6bdc0cd5ed50b5fb50d.geojson"
path_original = "/media/data_disk/tiling_panda/train_images/83388ee25283c6bdc0cd5ed50b5fb50d.tiff"
eval = Evaluator(path_mask_gt, path_mask_pred)
iou = eval.calculate_IoU()
dice = eval.calculate_DICE()
print(eval)
eval.plot_overlay(path_original, out_path= "/home/ricciardi.giuseppe@ihsr.dom/Desktop/code/vetr-ai/tests/try1")