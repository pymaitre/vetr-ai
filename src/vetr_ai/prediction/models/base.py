"""Generic predictor model."""

from abc import ABC, abstractmethod
from pathlib import Path

from huggingface_hub import hf_hub_download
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

    @staticmethod
    def _resolve_model_path(model_path: str | Path) -> Path:
        """Parse model path.

        Args:
            model_path (str | Path): Model paths can either refer to model stored
                locally or on Huggingface. Local paths are returned as they are.
                Path pointing to Huggingface repository must be in the following format:
                "hf:<username>/<repo_name>#<path/to/model.pt>"
                Huggingface models are cached locally and their local path is returned.

        Returns:
            Path: Path to the model.
        """
        model_path = str(model_path)
        if model_path.startswith("hf:"):
            spec = model_path[3:]
            repo_and_rev, filename = spec.split("#", 1)
            if "@" in repo_and_rev:
                repo_id, revision = repo_and_rev.split("@", 1)
            else:
                repo_id, revision = repo_and_rev, None
            return Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    revision=revision,
                )
            )
        return Path(model_path)
