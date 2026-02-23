"""Customized version of SAM for inference on WSI tiles.

Generated results are compatible with ultralytics.
"""

from pathlib import Path

import numpy as np
import segment_anything
import torch
from segment_anything.modeling import Sam
from ultralytics.engine.results import Results

from .base import BasePredictor

__all__ = ["SamPredictor"]


class SamPredictor(BasePredictor):
    """Class for running SAM inference."""

    def __init__(self, model: str | Path | Sam):
        """Instantiate the Sam predictor.

        Args:
            model (str | Path | Sam): Either the actual model or its path
                to model file, i.e. "yolo11n.pt", "yolo11n.yaml".
        """
        if isinstance(model, (str, Path)):
            model_path = self._resolve_model_path(model)
            model = segment_anything.sam_model_registry["vit_b"](checkpoint=model_path)
        self._model = segment_anything.SamPredictor(model)

    def __call__(self, image: np.ndarray, prompt: np.ndarray = None):
        return self.predict(image=image, prompt=prompt)

    def predict(self, image: np.ndarray, prompt: np.ndarray | None = None) -> Results:
        height, width = image.shape[:2]
        self._model.set_image(image)
        if prompt is None:
            prompt = np.array([0, 0, width, height])
        masks, scores, _ = self._model.predict(box=prompt)
        result = masks[scores.argmax()].astype(float)
        if np.all(result == 0):
            return Results(orig_img=image, path=None, names={0: "0"}, boxes=None, masks=None)
        segmentation_bounds = (
            (np.where(result == 1)[0].min(), np.where(result == 1)[1].min()),
            (np.where(result == 1)[0].max(), np.where(result == 1)[1].max()),
        )
        return Results(
            orig_img=image,
            path=None,
            names={0: "0"},
            boxes=torch.tensor(
                [
                    [
                        segmentation_bounds[0][0],
                        segmentation_bounds[0][1],
                        segmentation_bounds[1][0],
                        segmentation_bounds[1][1],
                        1,
                        0,
                    ]
                ],
                dtype=float,
            ),
            masks=torch.from_numpy(result),
        )
