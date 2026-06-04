"""Customized version of SAM2 for inference on WSI tiles.

Generated results are compatible with ultralytics.
"""

from pathlib import Path

import hydra
import hydra.core.global_hydra
import numpy as np
import sam2.sam2_image_predictor as original_sam2_predictor
import torch
from sam2.build_sam import build_sam2
from sam2.modeling.sam2_base import SAM2Base
from ultralytics.engine.results import Results

from .base import BasePredictor

__all__ = ["Sam2Predictor"]


class Sam2Predictor(BasePredictor):
    """Class for running SAM2 inference."""

    def __init__(self, model: str | Path | SAM2Base, config_file: str | Path | None = None):
        """Instantiate the Sam2 predictor.

        Args:
            model (str | Path | SAM2Base): Either the actual model or its path
                to model file, i.e. "yolo11n.pt", "yolo11n.yaml".
        """
        if isinstance(model, (str, Path)):
            if config_file is None:
                raise ValueError(
                    "When providing the model path, a configuration file must be provided."
                )
            model_path = self._resolve_model_path(model)

            hydra.core.global_hydra.GlobalHydra.instance().clear()
            # reinit hydra with a new search path for configs
            hydra.initialize_config_module(
                str(config_file.parent.relative_to(Path.cwd())), version_base="1.2"
            )
            model = build_sam2(config_file=str(config_file.name), ckpt_path=model_path)
        self._model = original_sam2_predictor.SAM2ImagePredictor(model)

    def __call__(self, image: np.ndarray, prompt: np.ndarray = None):
        return self.predict(image=image, prompt=prompt)

    def predict(self, image: np.ndarray, prompt: np.ndarray | None = None) -> Results:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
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
