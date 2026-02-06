"""Generic predictor model."""

from abc import ABC, abstractmethod

from ultralytics.engine.results import Results

__all__ = ["BasePredictor"]


class BasePredictor(ABC):

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Results:
        """Infer on the given object(s).

        Shortcut for ``predict()``.
        """

    @abstractmethod
    def predict(self, *args, **kwargs) -> Results:
        """Infer on the given object(s)."""
