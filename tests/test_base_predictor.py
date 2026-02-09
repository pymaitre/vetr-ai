"""Test module for the abstract Predictor class."""

import os

import pytest

from vetr_ai.prediction.models import BasePredictor, YOLOPredictor


@pytest.mark.parametrize(
    "hf_path",
    ["hf:GabrielePalazzo/yolo11-seg-vetr-ai#yolo11-seg-panda.pt"],
)
def test_huggingfacemodel(hf_path):
    if os.getenv("CI") == "true":
        pytest.skip("Skipping on CI: requires private weights.")
    if not os.getenv("HF_TOKEN"):
        pytest.skip("HF_TOKEN not set.")
    local_path = BasePredictor._resolve_model_path(hf_path)
    try:
        from ultralytics import YOLO  # noqa: F401
    except ImportError:
        pytest.skip("ultralytics not installed.")

    model = YOLOPredictor(str(local_path))._model

    # Basic sanity checks that something real loaded
    assert model is not None
    assert (
        getattr(model, "model", None) is not None
    ), "Ultralytics YOLO wrapper created, but inner model is None."

    # Extra: ensure it has parameters (helps catch 'loaded wrong file' cases)
    n_params = sum(p.numel() for p in model.model.parameters())
    assert n_params > 0, "Model has zero parameters; likely failed to load properly."
