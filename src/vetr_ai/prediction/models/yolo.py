"""Customized version of YOLO from ultralytics for inference."""

import warnings

from ultralytics import YOLO
from ultralytics.engine.results import Results

from .base import BasePredictor

__all__ = ["YOLOPredictor"]


class YOLOPredictor(BasePredictor):
    """Class for running YOLO inference."""

    def __init__(self, model: YOLO):
        self._model = model

    def __call__(self, source) -> Results:
        return self.predict(source=source)

    def predict(self, source) -> Results:
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=FutureWarning)
            result = self._model.predict(source)[0]
        return result
